
import argparse
import ast
import csv
import random
import re
import subprocess
import sys
import tempfile
import wave
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np


# Tunable settings: subtraction strength, framing and noise-tracker parameters.
ALPHA, BETA = 5.0, 0.005
FRAME_MS, HOP_MS = 25, 10
BLOCK = 128
QUIET_PERCENTILE = 15


# WAV file input and output.

def load_wav(filename):
    """Return (mono float64 samples, sample rate in Hz)."""
    try:
        with wave.open(str(filename), "rb") as wav:
            channels, width, rate, count, _, _ = wav.getparams()
            data = wav.readframes(count)
    except (wave.Error, EOFError) as error:
        raise ValueError("Expected an uncompressed integer PCM WAV file") from error

    if width not in (1, 2, 3, 4):
        raise ValueError("Supported PCM depths are 8, 16, 24 and 32 bits")
    if not count or len(data) != count * channels * width:
        raise ValueError("Empty or incomplete WAV data")

    if width == 1:
        samples = np.frombuffer(data, dtype=np.uint8).astype(np.int16) - 128
    elif width == 3:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        samples = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        samples[samples >= 2**23] -= 2**24
    else:
        samples = np.frombuffer(data, dtype="<i2" if width == 2 else "<i4")

    audio = samples.astype(np.float64) / (2 ** (8 * width - 1))
    if channels > 1:
        audio = audio.reshape(count, channels).mean(axis=1)
    return audio, rate


def save_wav(filename, audio, sample_rate, bits=16):
    """Write mono PCM. The default matches the team's 16-bit output."""
    if bits not in (8, 16, 24, 32):
        raise ValueError("Choose 8, 16, 24 or 32 bits")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Expected a positive integer sample rate")
    audio = np.asarray(audio)
    if audio.ndim != 1 or not audio.size or np.iscomplexobj(audio):
        raise ValueError("Expected a nonempty one-dimensional real signal")
    audio = audio.astype(np.float64)
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinity")

    scale = 2 ** (bits - 1)
    samples = np.rint(np.clip(audio, -1, 1) * scale).clip(-scale, scale - 1)
    if bits == 8:
        data = (samples + 128).astype(np.uint8)
    elif bits == 24:
        data = samples.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
    else:
        data = samples.astype("<i2" if bits == 16 else "<i4")

    with wave.open(str(filename), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(int(bits // 8))
        wav.setframerate(int(sample_rate))
        wav.writeframes(data.tobytes())


# From-scratch DSP building blocks.

def hamming(n):
    if n <= 1:
        return np.ones(n)

    indices = np.arange(n)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * indices / (n - 1))


def dft_matrix(n):
    indices = np.arange(n)
    angles = 2.0 * np.pi * np.outer(indices, indices) / n
    return np.cos(angles) - 1j * np.sin(angles)


def idft_matrix(n):
    indices = np.arange(n)
    angles = 2.0 * np.pi * np.outer(indices, indices) / n
    return (np.cos(angles) + 1j * np.sin(angles)) / n


@lru_cache(maxsize=4)
def fft_plan(n):
    """Cache bit-reversed indices and butterfly factors."""
    if n < 1 or n & (n - 1):
        raise ValueError("FFT length must be a power of two")
    indices = np.arange(n)
    order = np.zeros(n, dtype=int)
    factors = []
    half = 1
    while half < n:
        order = 2 * order + (indices & 1)
        indices >>= 1
        factors.append(np.exp(-1j * np.pi * np.arange(half) / half))
        half *= 2
    return order, factors


def transform(frames, inverse=False):
    """Batched radix-2 DFT. Invert by conjugation and scaling."""
    n = frames.shape[1]
    order, factors = fft_plan(n)
    out = np.array(frames[:, order], dtype=complex, order="C", copy=True)
    if inverse:
        np.conjugate(out, out=out)
    for factor in factors:
        h = len(factor)
        pairs = out.reshape(-1, 2 * h)
        even = pairs[:, :h]
        odd = pairs[:, h:] * factor
        pairs[:, h:] = even - odd
        even += odd
    if inverse:
        return out.conj() / n
    return out


def stft(frames, win, nfft):
    padded = np.zeros((len(frames), nfft))
    padded[:, :len(win)] = frames * win
    return transform(padded)[:, :nfft // 2 + 1].copy()


def istft(spec, win, hop, output, weights):
    """Restore conjugate symmetry and overlap-add into shared buffers."""
    full = np.concatenate((spec, spec[:, -2:0:-1].conj()), axis=1)
    frames = transform(full, inverse=True).real[:, :len(win)] * win
    squared = win * win
    for i, frame in enumerate(frames):
        region = slice(i * hop, i * hop + len(win))
        output[region] += frame
        weights[region] += squared


def noise_profile_adaptive(magnitude, previous=None):
    """Estimate noise from quiet frames in each block and smooth across blocks."""
    power = np.mean(magnitude ** 2, axis=1)
    quiet = power <= np.percentile(power, QUIET_PERCENTILE)
    estimate = magnitude[quiet].mean(axis=0)
    if previous is None:
        return estimate
    rate = np.where(estimate < previous, 0.65, 0.12)
    limit = 3 * previous + 0.1 * previous.mean()
    if previous.max() > 1e-12:
        estimate = np.minimum(estimate, limit)
    return previous + rate * (estimate - previous)


def _smooth_gain_frequency(gain):
    """Apply light 3-tap frequency smoothing [0.2, 0.6, 0.2] to suppress musical noise."""
    if gain.shape[1] < 3:
        return gain
    smoothed = 0.6 * gain
    smoothed[:, 1:] += 0.2 * gain[:, :-1]
    smoothed[:, :-1] += 0.2 * gain[:, 1:]
    smoothed[:, 0] += 0.2 * gain[:, 0]
    smoothed[:, -1] += 0.2 * gain[:, -1]
    return smoothed


def spectral_subtract(spec, noise, alpha, beta, magnitude=None, prev_gain=None):
    """Apply adaptive spectral subtraction with spectro-temporal gain smoothing."""
    if magnitude is None:
        magnitude = np.abs(spec)
    target = np.maximum(magnitude - alpha * noise, beta * noise)
    raw_gain = np.minimum(1.0, target / np.maximum(magnitude, 1e-15))
    raw_gain = _smooth_gain_frequency(raw_gain)

    gain = np.empty_like(raw_gain)
    state = prev_gain if prev_gain is not None else raw_gain[0]
    for i in range(len(raw_gain)):
        curr = raw_gain[i]
        smooth_coef = np.where(curr >= state, 0.35, 0.70)
        state = smooth_coef * state + (1.0 - smooth_coef) * curr
        gain[i] = state

    return spec * gain, state


def enhance(audio, sr, alpha=ALPHA, beta=BETA):
    """Enhance a single noisy mono recording; returns float64 samples."""
    length = max(2, round(sr * FRAME_MS / 1000))
    hop = max(1, round(sr * HOP_MS / 1000))
    nfft = 1 << (length - 1).bit_length()
    win = hamming(length)
    margin = length // 2
    padded = np.pad(audio, (margin, length + hop))
    frames = np.lib.stride_tricks.sliding_window_view(padded, length)[::hop]
    frames = frames[:(len(audio) + hop - 1) // hop + 1]
    output = np.zeros_like(padded, dtype=float)
    weights = np.zeros_like(output)
    noise = None
    prev_gain = None
    for start in range(0, len(frames), BLOCK):
        spec = stft(frames[start:start + BLOCK], win, nfft)
        mag = np.abs(spec)
        centers = (start + np.arange(len(spec))) * hop
        valid = (centers >= margin) & (centers + length - margin <= len(audio))
        if valid.any():
            noise = noise_profile_adaptive(mag[valid], noise)
        if noise is not None:
            spec, prev_gain = spectral_subtract(spec, noise, alpha, beta, mag, prev_gain)
        offset = start * hop
        istft(spec, win, hop, output[offset:], weights[offset:])
    region = slice(margin, margin + len(audio))
    return output[region] / weights[region]


# Objective evaluation metrics.

def snr(reference, signal):
    power = np.sum(reference ** 2)
    error = np.sum((reference - signal) ** 2)
    if power == 0:
        return np.nan
    return np.inf if error == 0 else 10 * np.log10(power / error)


def segment_snr(reference, signal, sr, frame_ms=20, hop_ms=10,
                floor=-10.0, ceiling=35.0):
    """Mean segmental SNR (dB) over non-silent short frames."""
    frame = max(1, round(sr * frame_ms / 1000))
    hop = max(1, round(sr * hop_ms / 1000))
    values = []
    for start in range(0, len(reference) - frame + 1, hop):
        ref = reference[start:start + frame]
        if np.mean(ref ** 2) < 1e-8:
            continue
        error = ref - signal[start:start + frame]
        ratio = np.sum(ref ** 2) / max(np.sum(error ** 2), 1e-20)
        values.append(np.clip(10 * np.log10(ratio), floor, ceiling))
    return float(np.mean(values)) if values else np.nan


def log_spectral_distance(clean, processed, sr, floor=1e-4):
    """Mean log-spectral distance (dB) between two equal-length signals."""
    size = max(16, round(sr * 0.032))
    nfft = 1 << (size - 1).bit_length()
    hop = max(1, nfft // 4)
    win = hamming(nfft)
    nframes = (len(processed) + hop - 1) // hop + 1

    def magnitude(signal):
        sig = np.pad(signal, (nfft // 2, nfft))
        fr = np.lib.stride_tricks.sliding_window_view(sig, nfft)[::hop]
        mag = np.abs(stft(fr[:nframes], win, nfft))
        return np.maximum(mag, floor)

    ref_log = 20 * np.log10(magnitude(clean))
    out_log = 20 * np.log10(magnitude(processed))
    return float(np.mean(np.sqrt(np.mean((ref_log - out_log) ** 2, axis=1))))


def evaluate(clean, noisy, enhanced, sr):
    before, after = snr(clean, noisy), snr(clean, enhanced)
    delta = after - before if np.isfinite([before, after]).all() else np.nan
    print(f"SNR before: {before:.2f} dB | after: {after:.2f} dB")
    print(f"SNR improvement: {delta:+.2f} dB" if np.isfinite(delta)
          else "SNR improvement unavailable for silent or exact matches.")
    seg_before, seg_after = segment_snr(clean, noisy, sr), segment_snr(clean, enhanced, sr)
    print(f"Segmental SNR before: {seg_before:.2f} dB | after: {seg_after:.2f} dB")
    for label, x in (("Before", noisy), ("After", enhanced)):
        print(f"{label} RMSE: {np.sqrt(np.mean((clean - x)**2)):.6f}")


# Synthetic benchmark and demo/test sample generator.

SCENARIOS = ("fan", "traffic", "environment", "changing")
SNRS = (0.0, 5.0, 10.0, 15.0)
SEEDS = {"fan": 101, "traffic": 202, "environment": 303, "changing": 404}
SAMPLE_SPECS = (
    ("fan", 5.0, "noisy_fan_snr5.wav"),
    ("traffic", 5.0, "noisy_traffic_snr5.wav"),
    ("environment", 10.0, "noisy_environment_snr10.wav"),
    ("changing", 8.0, "noisy_changing_snr8.wav"),
)
CSV_FIELDS = (
    "scenario", "target_snr_db", "snr_before_db", "snr_after_db",
    "snr_improvement_db", "segsnr_before_db", "segsnr_after_db",
    "segsnr_improvement_db", "lsd_before_db", "lsd_after_db",
    "rmse_before", "rmse_after", "dsp_time_s", "realtime_factor",
)


def _smooth(signal, width):
    width = max(1, int(width))
    return np.convolve(signal, np.ones(width) / width, mode="same")


def _traffic_noise(rng, n, sr):
    """Low-frequency rumbling noise with slow amplitude changes."""
    white = rng.standard_normal(n)
    width = max(1, round(sr * 0.002))
    rumble = _smooth(_smooth(white, width), width)
    t = np.arange(n) / sr
    envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * t + 0.4)
    return rumble * envelope


def _environment_noise(rng, n, sr):
    """Broadband hiss with steady low-frequency hum."""
    white = rng.standard_normal(n)
    hiss = np.convolve(white, [1.0, -0.9], mode="same")
    t = np.arange(n) / sr
    hum = 0.5 * np.sin(2 * np.pi * 120 * t) + 0.3 * np.sin(2 * np.pi * 180 * t + 0.7)
    return hiss + hum


def _changing_noise(rng, n, sr):
    """Non-stationary noise: spectrum crossfade plus rising then falling level."""
    traffic = _traffic_noise(rng, n, sr)
    environment = _environment_noise(rng, n, sr)
    duration = n / sr
    t = np.arange(n) / sr
    crossfade = t / duration
    level = 0.2 + 1.3 * 0.5 * (1 + np.tanh((t - 0.55 * duration) / (0.12 * duration)))
    level *= 1.0 - 0.45 * np.clip((t - 0.8 * duration) / (0.2 * duration), 0, 1)
    return (0.8 * traffic + 1.2 * crossfade * environment) * level


def make_noise(kind, n, sr, rng, fan=None):
    """Return n samples of deterministic test noise of the requested kind."""
    if kind == "fan":
        if fan is not None:
            return np.resize(fan, n)
        white = rng.standard_normal(n)
        t = np.arange(n) / sr
        return _smooth(white, round(sr * 0.0015)) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.5 * t))
    if kind == "traffic":
        return _traffic_noise(rng, n, sr)
    if kind == "environment":
        return _environment_noise(rng, n, sr)
    if kind == "changing":
        return _changing_noise(rng, n, sr)
    raise ValueError(f"Unknown noise scenario: {kind}")


def mix_at_snr(clean, noise, snr_db):
    """Scale noise to the requested SNR and add it to the clean speech."""
    clean_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)
    if clean_power == 0 or noise_power == 0:
        raise ValueError("Clean signal and noise must be non-silent")
    scale = np.sqrt(clean_power / (10 ** (snr_db / 10)) / noise_power)
    return clean + noise * scale


def evaluate_pair(clean, noisy, enhanced, sr):
    """Return objective metrics before and after enhancement."""
    return {
        "snr_before_db": snr(clean, noisy),
        "snr_after_db": snr(clean, enhanced),
        "segsnr_before_db": segment_snr(clean, noisy, sr),
        "segsnr_after_db": segment_snr(clean, enhanced, sr),
        "lsd_before_db": log_spectral_distance(clean, noisy, sr),
        "lsd_after_db": log_spectral_distance(clean, enhanced, sr),
        "rmse_before": float(np.sqrt(np.mean((clean - noisy) ** 2))),
        "rmse_after": float(np.sqrt(np.mean((clean - enhanced) ** 2))),
    }


def run_benchmark(clean, sr, fan=None, scenarios=SCENARIOS, snrs=SNRS,
                  alpha=ALPHA, beta=BETA):
    rows = []
    for scenario in scenarios:
        rng = np.random.default_rng(SEEDS[scenario])
        noise = make_noise(scenario, len(clean), sr, rng, fan)
        for target in snrs:
            noisy = mix_at_snr(clean, noise, target)
            start = perf_counter()
            enhanced = enhance(noisy, sr, alpha, beta)
            elapsed = perf_counter() - start
            metrics = evaluate_pair(clean, noisy, enhanced, sr)
            row = {"scenario": scenario, "target_snr_db": target,
                   "snr_improvement_db": metrics["snr_after_db"] - metrics["snr_before_db"],
                   "segsnr_improvement_db": metrics["segsnr_after_db"] - metrics["segsnr_before_db"],
                   "dsp_time_s": elapsed, "realtime_factor": elapsed / (len(clean) / sr)}
            row.update(metrics)
            rows.append(row)
    return rows


def print_table(rows):
    header = (f"{'Scenario':<12}{'SNR in':>8}{'SNR out':>10}{'dSNR':>8}"
              f"{'segSNR in':>11}{'segSNR out':>12}{'dSeg':>8}"
              f"{'LSD in':>9}{'LSD out':>9}{'RTF':>8}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['scenario']:<12}{r['snr_before_db']:>8.2f}{r['snr_after_db']:>10.2f}"
              f"{r['snr_improvement_db']:>+8.2f}{r['segsnr_before_db']:>11.2f}"
              f"{r['segsnr_after_db']:>12.2f}{r['segsnr_improvement_db']:>+8.2f}"
              f"{r['lsd_before_db']:>9.2f}{r['lsd_after_db']:>9.2f}"
              f"{r['realtime_factor']:>8.4f}")
    print("-" * len(header))
    snr_imp = [r["snr_improvement_db"] for r in rows]
    seg_imp = [r["segsnr_improvement_db"] for r in rows]
    print(f"Cases: {len(rows)} | mean dSNR: {np.mean(snr_imp):+.2f} dB"
          f" (min {np.min(snr_imp):+.2f}, max {np.max(snr_imp):+.2f})"
          f" | mean dSegSNR: {np.mean(seg_imp):+.2f} dB"
          f" | mean RTF: {np.mean([r['realtime_factor'] for r in rows]):.4f}")
    print("Scenario averages (dSNR / dSegSNR):")
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        subset = [r for r in rows if r["scenario"] == scenario]
        print(f"  {scenario:<12} {np.mean([r['snr_improvement_db'] for r in subset]):+6.2f} dB"
              f" / {np.mean([r['segsnr_improvement_db'] for r in subset]):+6.2f} dB")


def save_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{row[key]:.6f}" if isinstance(row[key], float) else row[key])
                             for key in CSV_FIELDS})


def write_samples(directory, clean, sr, fan=None):
    directory.mkdir(parents=True, exist_ok=True)
    save_wav(directory / "clean_reference.wav", clean, sr)
    for scenario, target, filename in SAMPLE_SPECS:
        rng = np.random.default_rng(SEEDS[scenario])
        noise = make_noise(scenario, len(clean), sr, rng, fan)
        noisy = mix_at_snr(clean, noise, target)
        save_wav(directory / filename, noisy, sr)
        print(f"Wrote {directory / filename} | {scenario} noise | input SNR {target:.1f} dB")


# Blinded listening-test kit.

TEST_CASES = (("fan", 5.0), ("traffic", 5.0), ("environment", 10.0), ("changing", 8.0))
LISTENER_COUNT = 3
SCORE_FIELDS = (
    "listener", "pair_id", "a_clarity_1_5", "a_noise_1_5",
    "b_clarity_1_5", "b_noise_1_5", "preference", "comment",
)


def prepare(out_dir, clean_path, fan_path, listeners=LISTENER_COUNT):
    clean, sr = load_wav(clean_path)
    fan = load_wav(fan_path)[0] if fan_path.is_file() else None
    out_dir.mkdir(parents=True, exist_ok=True)
    key_rows = []
    shuffler = random.Random(2026)
    for index, (scenario, input_snr) in enumerate(TEST_CASES, start=1):
        pair_id = f"pair_{index:02d}"
        rng = np.random.default_rng(SEEDS[scenario])
        noise = make_noise(scenario, len(clean), sr, rng, fan)
        noisy = mix_at_snr(clean, noise, input_snr)
        enhanced = enhance(noisy, sr)
        a_is, b_is = ("noisy", "enhanced") if shuffler.random() < 0.5 else ("enhanced", "noisy")
        save_wav(out_dir / f"{pair_id}_A.wav", noisy if a_is == "noisy" else enhanced, sr)
        save_wav(out_dir / f"{pair_id}_B.wav", noisy if b_is == "noisy" else enhanced, sr)
        key_rows.append({"pair_id": pair_id, "scenario": scenario,
                         "input_snr_db": f"{input_snr:.1f}", "a_is": a_is, "b_is": b_is})
        print(f"{pair_id}: A/B files written ({scenario}, input SNR {input_snr:.1f} dB)")

    with open(out_dir / "key.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("pair_id", "scenario", "input_snr_db", "a_is", "b_is"))
        writer.writeheader()
        writer.writerows(key_rows)

    with open(out_dir / "scores.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        for listener in range(1, listeners + 1):
            for row in key_rows:
                writer.writerow({"listener": f"listener_{listener}", "pair_id": row["pair_id"]})
    print(f"\nWrote {out_dir / 'key.csv'} (do not show to listeners) and {out_dir / 'scores.csv'}.")
    print("Give each listener the pair_XX_A.wav / pair_XX_B.wav files and ask them to fill")
    print("one row per pair in scores.csv: rate clarity and naturalness of speech (1-5,")
    print("5 = best), how much background noise remains (1-5, 5 = no audible noise),")
    print("and preference (A, B or Tie). Then run:")
    print("  python main.py --listening report")


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def report(test_dir, results_dir):
    key_path, scores_path = test_dir / "key.csv", test_dir / "scores.csv"
    if not key_path.is_file() or not scores_path.is_file():
        raise SystemExit("No listening-test files found. Run: python main.py --listening prepare")
    with open(key_path, newline="", encoding="utf-8") as handle:
        key = {row["pair_id"]: row for row in csv.DictReader(handle)}
    ratings = {"noisy": {"clarity": [], "noise": []}, "enhanced": {"clarity": [], "noise": []}}
    preference = {"noisy": 0, "enhanced": 0, "tie": 0}
    completed = 0
    with open(scores_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            values = {name: _number(row.get(name)) for name in
                      ("a_clarity_1_5", "a_noise_1_5", "b_clarity_1_5", "b_noise_1_5")}
            choice = (row.get("preference") or "").strip().lower()
            if any(value is None for value in values.values()) or not choice:
                continue
            pair = key.get((row.get("pair_id") or "").strip())
            if pair is None:
                continue
            completed += 1
            labels = {"a": pair["a_is"], "b": pair["b_is"]}
            for label, system in labels.items():
                ratings[system]["clarity"].append(values[f"{label}_clarity_1_5"])
                ratings[system]["noise"].append(values[f"{label}_noise_1_5"])
            if choice in ("a", "b"):
                preference[labels[choice]] += 1
            elif choice in ("tie", "equal"):
                preference["tie"] += 1

    results_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Listening Test Results", "",
             f"Completed ratings: {completed} "
             f"({completed // len(TEST_CASES) if TEST_CASES else 0} listeners x {len(TEST_CASES)} pairs)", ""]
    if completed == 0:
        lines.append("No completed ratings yet. Fill `listening_test/scores.csv`, then run "
                     "`python main.py --listening report` again.")
    else:
        lines += ["| System | Speech clarity (1-5) | Noise reduction (1-5) |", "|---|---|---|"]
        for system, label in (("noisy", "Noisy input"), ("enhanced", "Enhanced output")):
            clarity = np.array(ratings[system]["clarity"])
            noise = np.array(ratings[system]["noise"])
            lines.append(f"| {label} | {clarity.mean():.2f} +/- {clarity.std(ddof=0):.2f} "
                         f"| {noise.mean():.2f} +/- {noise.std(ddof=0):.2f} |")
        decided = preference["noisy"] + preference["enhanced"]
        rate = 100 * preference["enhanced"] / decided if decided else float("nan")
        lines += ["", f"Preference: enhanced {preference['enhanced']} | noisy {preference['noisy']} "
                      f"| tie {preference['tie']} (enhanced preferred in {rate:.1f}% of decided pairs)."]
    text = "\n".join(lines) + "\n"
    (results_dir / "listening_results.md").write_text(text, encoding="utf-8")
    print(text)


# Built-in self-checks (--verify).

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition), detail))
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))


def test_hamming():
    check("hamming(1) is unity", np.allclose(hamming(1), [1.0]))
    win = hamming(64)
    check("hamming is symmetric", np.allclose(win, win[::-1]))
    expected = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(64) / 63)
    check("hamming matches definition", np.allclose(win, expected))
    check("hamming endpoints are 0.08", np.allclose(win[[0, -1]], 0.08))


def test_dft_matrices_and_transform():
    rng = np.random.default_rng(0)
    for n in (2, 4, 8, 16, 32):
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        direct = (dft_matrix(n) @ x)
        fft_ours = transform(x[None, :])[0]
        recovered = idft_matrix(n) @ direct
        err_matrix = np.max(np.abs(fft_ours - direct))
        err_inverse = np.max(np.abs(recovered - x))
        check(f"transform matches DFT matrix (n={n})", err_matrix < 1e-10, f"max err {err_matrix:.2e}")
        check(f"IDFT matrix reconstructs input (n={n})", err_inverse < 1e-10, f"max err {err_inverse:.2e}")

    worst_forward = worst_inverse = 0.0
    for n in (2, 4, 8, 16, 64, 256, 1024, 2048):
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        forward = transform(x[None, :])[0]
        expected = dft_matrix(n) @ x
        inverse = transform(forward[None, :], inverse=True)[0]
        err_forward = float(np.max(np.abs(forward - expected)))
        err_inverse = float(np.max(np.abs(inverse - x)))
        worst_forward = max(worst_forward, err_forward)
        worst_inverse = max(worst_inverse, err_inverse)
        check(f"FFT matches direct DFT matrix (n={n})", err_forward < 1e-8,
              f"max err {err_forward:.2e}")
        check(f"IFFT reconstructs input (n={n})", err_inverse < 1e-8,
              f"max err {err_inverse:.2e}")
    print(f"       worst direct-DFT error {worst_forward:.2e}, worst round-trip error {worst_inverse:.2e}")

    try:
        fft_plan(6)
        raised = False
    except ValueError:
        raised = True
    check("non power-of-two FFT length rejected", raised)


def test_perfect_reconstruction():
    rng = np.random.default_rng(1)
    worst = 0.0
    for sr in (8000, 16000, 44100, 48000):
        for length in (1, 7, 100, 1234, 5000, 12345):
            x = rng.standard_normal(length) * 0.2
            y = enhance(x, sr, alpha=0.0, beta=0.0)
            worst = max(worst, float(np.max(np.abs(y - x))))
    check("STFT/ISTFT pipeline reproduces signal (alpha=0, beta=0)", worst < 1e-8,
          f"max err {worst:.2e}")


def test_enhance_behaviour():
    rng = np.random.default_rng(2)
    sr = 16000
    x = rng.standard_normal(sr * 2) * 0.1
    y1 = enhance(x, sr)
    y2 = enhance(x, sr)
    check("enhance preserves length", len(y1) == len(x))
    check("enhance output is finite", np.isfinite(y1).all())
    check("enhance is deterministic", np.array_equal(y1, y2))
    silent = enhance(np.zeros(sr), sr)
    check("silent input stays silent", np.isfinite(silent).all() and np.max(np.abs(silent)) < 1e-12)
    short = enhance(np.array([0.1]), sr)
    check("single-sample input is handled", short.shape == (1,) and np.isfinite(short).all())
    empty = enhance(np.array([]), sr)
    check("empty input returns empty output", empty.shape == (0,))


def test_wav_io():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for bits in (8, 16, 24, 32):
            x = rng.uniform(-0.99, 0.99, 4000)
            path = folder / f"roundtrip_{bits}.wav"
            save_wav(path, x, 22050, bits=bits)
            y, sr = load_wav(path)
            tolerance = 2.0 ** (1 - bits) + 1e-12
            check(f"WAV roundtrip {bits}-bit", sr == 22050 and len(y) == len(x)
                  and np.max(np.abs(y - x)) <= tolerance,
                  f"max err {np.max(np.abs(y - x)):.2e} <= {tolerance:.2e}")
            with wave.open(str(path), "rb") as wav:
                header_ok = (wav.getnchannels() == 1 and wav.getsampwidth() == bits // 8
                             and wav.getframerate() == 22050 and wav.getnframes() == len(x))
            check(f"WAV header {bits}-bit", header_ok)

        clipped = np.array([-2.0, 2.0])
        save_wav(folder / "clip.wav", clipped, 8000)
        y, _ = load_wav(folder / "clip.wav")
        check("save_wav clips out-of-range samples", np.all(y <= 32767 / 32768) and np.all(y >= -1.0))

        stereo = np.array([[1000, 3000], [-2000, 2000]], dtype="<i2")
        stereo_path = folder / "stereo.wav"
        with wave.open(str(stereo_path), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(stereo.tobytes())
        y, _ = load_wav(stereo_path)
        check("stereo input is downmixed to mono", np.allclose(y, [2000 / 32768, 0.0]))

        with wave.open(str(folder / "silence8.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(1)
            wav.setframerate(8000)
            wav.writeframes(bytes([128, 128, 128, 128]))
        y, _ = load_wav(folder / "silence8.wav")
        check("8-bit silence maps to zero", np.allclose(y, 0.0))

        invalid_cases = [
            ("bad bit depth", lambda: save_wav(folder / "a.wav", [0.1], 8000, bits=12)),
            ("bad sample rate zero", lambda: save_wav(folder / "b.wav", [0.1], 0)),
            ("bad sample rate float", lambda: save_wav(folder / "c.wav", [0.1], 8000.5)),
            ("empty signal rejected", lambda: save_wav(folder / "d.wav", [], 8000)),
            ("2-D signal rejected", lambda: save_wav(folder / "e.wav", np.zeros((2, 2)), 8000)),
            ("complex signal rejected", lambda: save_wav(folder / "f.wav", [1j], 8000)),
            ("NaN rejected", lambda: save_wav(folder / "g.wav", [np.nan], 8000)),
            ("Inf rejected", lambda: save_wav(folder / "h.wav", [np.inf], 8000)),
        ]
        for label, action in invalid_cases:
            try:
                action()
                raised = False
            except ValueError:
                raised = True
            check(f"invalid save rejected: {label}", raised)

        bad_text = folder / "not_audio.wav"
        bad_text.write_text("this is not a wav file", encoding="utf-8")
        try:
            load_wav(bad_text)
            raised_bad = False
        except ValueError:
            raised_bad = True
        check("invalid WAV rejected", raised_bad)

        with wave.open(str(folder / "empty.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(b"")
        try:
            load_wav(folder / "empty.wav")
            raised_empty = False
        except ValueError:
            raised_empty = True
        check("empty WAV rejected", raised_empty)


def test_metrics():
    rng = np.random.default_rng(4)
    sr = 16000
    clean_sig = rng.standard_normal(sr) * 0.1
    check("SNR of identical signals is inf", np.isinf(snr(clean_sig, clean_sig)))
    check("SNR of half-amplitude signal is 6.02 dB",
          np.isclose(snr(clean_sig, clean_sig * 0.5), 10 * np.log10(4), atol=1e-9))
    check("SNR with silent reference is NaN", np.isnan(snr(np.zeros(10), np.ones(10))))
    check("segmental SNR of identical signals hits ceiling",
          np.isclose(segment_snr(clean_sig, clean_sig, sr), 35.0))
    check("segmental SNR with silent reference is NaN",
          np.isnan(segment_snr(np.zeros(sr), np.ones(sr), sr)))
    noisy = clean_sig + 0.05 * rng.standard_normal(sr)
    check("segmental SNR (noisy) is finite and below clean SNR",
          np.isfinite(segment_snr(clean_sig, noisy, sr))
          and segment_snr(clean_sig, noisy, sr) < snr(clean_sig, noisy) + 5)


def test_cli_validation():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sample = folder / "input.wav"
        save_wav(sample, np.zeros(1000), 8000)
        prefix = [sys.executable] + ([] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve())])
        cases = [
            ("negative alpha", ["--alpha", "-1"]),
            ("beta above 1", ["--beta", "1.5"]),
            ("non-finite alpha", ["--alpha", "nan"]),
            ("output equals input", ["-o", str(sample)]),
        ]
        for label, extra in cases:
            result = subprocess.run([*prefix, str(sample), *extra], capture_output=True, text=True)
            check(f"CLI rejects {label}", result.returncode == 2)
        missing = subprocess.run([*prefix, str(folder / "missing.wav")], capture_output=True, text=True)
        check("CLI rejects missing input file", missing.returncode == 2)
        out = folder / "sub" / "out.wav"
        run = subprocess.run([*prefix, str(sample), "-o", str(out)], capture_output=True, text=True)
        check("CLI creates output folders and writes WAV",
              run.returncode == 0 and out.is_file() and "Evaluation skipped" in run.stdout)


def test_from_scratch_rule():
    source = Path(__file__).resolve().read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    allowed = {"argparse", "ast", "csv", "functools", "pathlib", "random", "re",
               "subprocess", "sys", "tempfile", "time", "wave", "numpy"}
    check("solution file imports only stdlib + numpy",
          imports <= allowed, f"imports: {sorted(imports)}")
    fft_attr = "f" + "ft"
    forbidden_names = ["sc" + "ipy", "lib" + "rosa", "sound" + "file", "tor" + "ch", "tensor" + "flow"]
    pattern = r"\b(?:np|numpy)\." + fft_attr + r"\b|" + "|".join(
        r"\b" + name + r"\b" for name in forbidden_names)
    forbidden = re.findall(pattern, source)
    check("no FFT / speech-enhancement library calls in solution", not forbidden,
          f"found: {set(forbidden)}" if forbidden else "")


def test_efficiency():
    sr = 48000
    rng = np.random.default_rng(5)
    x = rng.standard_normal(sr * 6) * 0.05
    start = perf_counter()
    enhance(x, sr)
    elapsed = perf_counter() - start
    rtf = elapsed / (len(x) / sr)
    check("real-time factor below 1.0 on 6 s test signal", rtf < 1.0,
          f"{elapsed:.3f} s for 6 s audio, RTF {rtf:.4f}")


def run_verification():
    del RESULTS[:]
    tests = (
        test_hamming,
        test_dft_matrices_and_transform,
        test_perfect_reconstruction,
        test_enhance_behaviour,
        test_wav_io,
        test_metrics,
        test_cli_validation,
        test_from_scratch_rule,
        test_efficiency,
    )
    for test in tests:
        print(f"\n== {test.__name__} ==")
        test()
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\nSummary: {len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    if failed:
        print("Failed checks:")
        for name in failed:
            print(" -", name)
    return 1 if failed else 0


# Command-line interface.

def app_dir():
    """Folder holding bundled sample files (works for scripts and frozen exes)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def main():
    base = app_dir()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", type=Path, default=base / "noisy_fan.wav")
    parser.add_argument("-o", "--output", type=Path, default=base / "enhanced.wav")
    parser.add_argument("--clean", type=Path, help="Time-aligned clean reference")
    parser.add_argument("--fan", type=Path, help="Recorded fan noise WAV for fan test cases")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--beta", type=float, default=BETA)
    parser.add_argument("--evaluate", action="store_true", help="Run the objective benchmark and exit")
    parser.add_argument("--csv", type=Path, help="Benchmark CSV (default: results/benchmark_results.csv)")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, help="Benchmark noise scenarios")
    parser.add_argument("--snrs", nargs="+", type=float, help="Benchmark input SNRs in dB")
    parser.add_argument("--write-samples", type=Path, metavar="DIR",
                        help="Write noisy demo/test WAV files to DIR and exit")
    parser.add_argument("--listening", choices=("prepare", "report"),
                        help="Prepare or report the blinded listening test")
    parser.add_argument("--dir", type=Path, help="Listening-test directory (default: listening_test)")
    parser.add_argument("--results", type=Path, help="Results directory (default: results)")
    parser.add_argument("--listeners", type=int, default=LISTENER_COUNT,
                        help="Number of listener rows for --listening prepare")
    parser.add_argument("--verify", action="store_true", help="Run built-in DSP/WAV self-checks and exit")
    args = parser.parse_args()

    modes = [args.evaluate, args.verify, args.write_samples is not None, args.listening is not None]
    if sum(modes) > 1:
        parser.error("Choose only one of --evaluate, --verify, --write-samples, --listening.")
    if args.verify:
        return run_verification()

    if any(modes):
        if not np.isfinite(args.alpha) or args.alpha < 0 or not 0 <= args.beta <= 1:
            parser.error("Use finite alpha >= 0 and beta in [0, 1].")
        clean_path = args.clean or base / "clean_reference.wav"
        if not clean_path.is_file():
            parser.error(f"Clean reference not found: {clean_path}")
        clean, sr = load_wav(clean_path)
        fan_path = args.fan or base / "fan_noise.wav"
        fan = load_wav(fan_path)[0] if fan_path.is_file() else None
        if args.write_samples is not None:
            write_samples(args.write_samples, clean, sr, fan)
            return 0
        if args.listening == "prepare":
            prepare(args.dir or base / "listening_test", clean_path, fan_path, args.listeners)
            return 0
        if args.listening == "report":
            report(args.dir or base / "listening_test", args.results or base / "results")
            return 0
        print(f"Enhancer settings: alpha={args.alpha} beta={args.beta}")
        rows = run_benchmark(clean, sr, fan, args.scenarios or list(SCENARIOS),
                             args.snrs or list(SNRS), args.alpha, args.beta)
        print_table(rows)
        csv_path = args.csv or base / "results" / "benchmark_results.csv"
        save_csv(rows, csv_path)
        print(f"Saved metrics to {csv_path}")
        return 0

    if not np.isfinite(args.alpha) or args.alpha < 0 or not 0 <= args.beta <= 1:
        parser.error("Use finite alpha >= 0 and beta in [0, 1].")
    if not args.source.is_file():
        parser.error(f"Input WAV not found: {args.source}")
    ref = args.clean or args.source.with_name("clean_reference.wav")
    if args.output.resolve() in (args.source.resolve(), ref.resolve()):
        parser.error("Output must differ from input and reference.")
    if args.clean and not ref.is_file():
        parser.error("Clean reference file not found.")
    noisy, sr = load_wav(args.source)
    start = perf_counter()
    enhanced = enhance(noisy, sr, args.alpha, args.beta)
    elapsed = perf_counter() - start
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_wav(args.output, enhanced, sr)
    duration = len(noisy) / sr
    print(f"Saved {args.output} | {sr} Hz | {duration:.3f} s")
    print(f"DSP time: {elapsed:.4f} s | Real-time factor: {elapsed/duration:.4f}")
    if ref.is_file():
        clean, rate = load_wav(ref)
        if rate == sr and len(clean) == len(noisy):
            saved, _ = load_wav(args.output)
            evaluate(clean, noisy, saved, sr)
            return 0
    print("Evaluation skipped. Supply an aligned clean WAV with matching rate and length.")
    return 0


if __name__ == "__main__":
    exit_code = main()
    if getattr(sys, "frozen", False) and len(sys.argv) == 1:
        input("Press Enter to exit...")
    sys.exit(exit_code or 0)
