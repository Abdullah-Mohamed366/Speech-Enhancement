"""Speech enhancement by adaptive spectral subtraction. Requires NumPy."""
import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import wave

import numpy as np


FRAME_MS, HOP_MS = 25, 10
ALPHA, BETA = 2.5, 0.02
BLOCK = 128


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
        # 8-bit PCM stores silence at 128.
        samples = np.frombuffer(data, dtype=np.uint8).astype(np.int16) - 128
    elif width == 3:
        # Combine three little-endian bytes and restore the sign bit.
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
        # Keep the lowest three bytes of each signed 32-bit sample.
        data = samples.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
    else:
        data = samples.astype("<i2" if bits == 16 else "<i4")

    with wave.open(str(filename), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(int(bits // 8))
        wav.setframerate(int(sample_rate))
        wav.writeframes(data.tobytes())


def hamming(n):
    if n <= 1:
        return np.ones(n)
    indices = np.arange(n)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * indices / (n - 1))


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
    quiet = power <= np.percentile(power, 15)
    estimate = magnitude[quiet].mean(axis=0)
    if previous is None:
        return estimate
    # Track falling noise quickly; update upward conservatively to avoid absorbing speech.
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

    # Asymmetric temporal smoothing: fast attack for speech onsets, smooth release to suppress chirps.
    gain = np.empty_like(raw_gain)
    state = prev_gain if prev_gain is not None else raw_gain[0]
    for i in range(len(raw_gain)):
        curr = raw_gain[i]
        smooth_coef = np.where(curr >= state, 0.35, 0.70)
        state = smooth_coef * state + (1.0 - smooth_coef) * curr
        gain[i] = state

    return spec * gain, state


def enhance(audio, sr, alpha=ALPHA, beta=BETA):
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
        # Ignore partial edge frames when estimating the background.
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


def snr(reference, signal):
    power = np.sum(reference ** 2)
    error = np.sum((reference - signal) ** 2)
    if power == 0:
        return np.nan
    return np.inf if error == 0 else 10 * np.log10(power / error)


def segmental_snr(reference, signal, sample_rate, frame_ms=FRAME_MS, hop_ms=HOP_MS):
    """Compute Segmental SNR (dB) over active speech frames, clamped to [-10, 35] dB."""
    length = min(len(reference), len(signal))
    ref = reference[:length]
    sig = signal[:length]
    frame_len = max(2, round(sample_rate * frame_ms / 1000))
    hop = max(1, round(sample_rate * hop_ms / 1000))
    if length < frame_len:
        return snr(ref, sig)

    ref_frames = np.lib.stride_tricks.sliding_window_view(ref, frame_len)[::hop]
    sig_frames = np.lib.stride_tricks.sliding_window_view(sig, frame_len)[::hop]
    ref_power = np.sum(ref_frames ** 2, axis=1)
    err_power = np.sum((ref_frames - sig_frames) ** 2, axis=1)

    peak = np.max(ref_power)
    if peak <= 1e-20:
        return np.nan
    active = ref_power > peak * 10 ** (-3.5)
    if not np.any(active):
        return snr(ref, sig)

    frame_snrs = 10 * np.log10((ref_power[active] + 1e-12) / (err_power[active] + 1e-12))
    return float(np.mean(np.clip(frame_snrs, -10.0, 35.0)))


def evaluate(clean, noisy, enhanced, sr=None):
    before, after = snr(clean, noisy), snr(clean, enhanced)
    delta = after - before if np.isfinite([before, after]).all() else np.nan
    print(f"SNR before: {before:.2f} dB | after: {after:.2f} dB")
    print(f"SNR improvement: {delta:+.2f} dB" if np.isfinite(delta)
          else "SNR improvement unavailable for silent or exact matches.")
    if sr is not None:
        seg_before = segmental_snr(clean, noisy, sr)
        seg_after = segmental_snr(clean, enhanced, sr)
        seg_delta = seg_after - seg_before if np.isfinite([seg_before, seg_after]).all() else np.nan
        print(f"Segmental SNR before: {seg_before:.2f} dB | after: {seg_after:.2f} dB (delta: {seg_delta:+.2f} dB)")
    for label, x in (("Before", noisy), ("After", enhanced)):
        print(f"{label} RMSE: {np.sqrt(np.mean((clean - x)**2)):.6f}")


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=base / "noisy_fan.wav")
    parser.add_argument("-o", "--output", type=Path, default=base / "enhanced.wav")
    parser.add_argument("--clean", type=Path, help="Time-aligned clean reference")
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument("--beta", type=float, default=BETA)
    args = parser.parse_args()
    if not np.isfinite(args.alpha) or args.alpha < 0 or not 0 <= args.beta <= 1:
        parser.error("Use finite alpha >= 0 and beta in [0, 1].")
    ref = args.clean or args.source.with_name("clean_reference.wav")
    if args.output.resolve() in (args.source.resolve(), ref.resolve()):
        parser.error("Output must differ from input and reference.")
    if args.clean and not ref.is_file():
        parser.error("Clean reference file not found.")
    noisy, sr = load_wav(args.source)
    start = perf_counter()
    enhanced = enhance(noisy, sr, args.alpha, args.beta)
    elapsed = perf_counter() - start
    save_wav(args.output, enhanced, sr)
    duration = len(noisy) / sr
    print(f"Saved {args.output} | {sr} Hz | {duration:.3f} s")
    print(f"DSP time: {elapsed:.4f} s | Real-time factor: {elapsed/duration:.4f}")
    if ref.is_file():
        clean, rate = load_wav(ref)
        if rate == sr and len(clean) == len(noisy):
            saved, _ = load_wav(args.output)
            evaluate(clean, noisy, saved, sr)
            return
    print("Evaluation skipped. Supply an aligned clean WAV with matching rate and length.")


if __name__ == "__main__":
    main()
