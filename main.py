
import math
import os
import sys
import wave
import numpy as np


if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(BASE_DIR, "noisy_fan.wav")
OUTPUT_FILE = os.path.join(BASE_DIR, "enhanced.wav")
CLEAN_REFERENCE = os.path.join(BASE_DIR, "clean_reference.wav")

FRAME_MS = 25
HOP_MS = 10
ALPHA = 2.5
BETA = 0.02
NOISE_DURATION = 0.5

  
def load_wav(filename):
    with wave.open(filename, "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())
  
    if sample_width == 1:
        audio = np.frombuffer(frames, dtype=np.uint8)
        audio = (audio.astype(np.float64) - 128.0) / 128.0

    elif sample_width == 2:
        audio = np.frombuffer(frames, dtype="<i2")
        audio = audio.astype(np.float64) / 32768.0

    elif sample_width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8)
        raw = raw.reshape(-1, 3)

        audio = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )

        audio = np.where(audio >= 0x800000, audio - 0x1000000, audio)
        audio = audio.astype(np.float64) / 8388608.0

    elif sample_width == 4:
        audio = np.frombuffer(frames, dtype="<i4")
        audio = audio.astype(np.float64) / 2147483648.0

    else:
        raise ValueError("Unsupported WAV sample width")

    if channels > 1:
        audio = audio.reshape(-1, channels)
        audio = np.mean(audio, axis=1)

    return audio, sample_rate


def save_wav(filename, audio, sample_rate):
    audio = np.clip(audio, -1.0, 1.0)
    audio = np.rint(audio * 32767.0).astype("<i2")

    with wave.open(filename, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(audio.tobytes())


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


def stft(signal, W, win, hop):
    n = len(signal)
    frame_len = len(win)

    n_frames = max(
        1,
        math.ceil(max(0, n - frame_len) / hop) + 1
    )

    total_len = (n_frames - 1) * hop + frame_len

    padded = np.zeros(total_len)
    padded[:n] = signal

    spec = np.zeros((n_frames, frame_len), dtype=np.complex128)

    for m in range(n_frames):
        start = m * hop
        frame = padded[start:start + frame_len]
        spec[m] = W @ (frame * win)

    return spec, n


def istft(spec, iW, win, hop, signal_length):
    n_frames, frame_len = spec.shape

    total_len = (n_frames - 1) * hop + frame_len

    output = np.zeros(total_len)
    normalization = np.zeros(total_len)

    for m in range(n_frames):
        start = m * hop

        frame = np.real(iW @ spec[m])
        frame = frame * win

        output[start:start + frame_len] += frame
        normalization[start:start + frame_len] += win * win

    valid = normalization > 1e-10
    output[valid] /= normalization[valid]

    return output[:signal_length]


def noise_profile(spec, noise_frames):
    magnitudes = np.abs(spec)

    noise_frames = max(1, min(noise_frames, len(spec)))

    noise = np.mean(magnitudes[:noise_frames], axis=0)

    return noise


def spectral_subtract(spec, noise, alpha, beta):
    magnitudes = np.abs(spec)

    estimated_magnitude = np.maximum(
        magnitudes - alpha * noise,
        beta * noise
    )

    gain = estimated_magnitude / (magnitudes + 1e-12)

    enhanced_spec = spec * gain

    return enhanced_spec


def snr(reference, signal):
    length = min(len(reference), len(signal))

    reference = reference[:length]
    signal = signal[:length]

    noise = reference - signal

    signal_power = np.sum(reference * reference)
    noise_power = np.sum(noise * noise)

    if noise_power <= 1e-20:
        return float("inf")

    if signal_power <= 1e-20:
        return float("-inf")

    return 10.0 * np.log10(signal_power / noise_power)


def main():
    print("EXE/Python directory:", BASE_DIR)
    print("Input file:", INPUT_FILE)
    print("Input exists:", os.path.exists(INPUT_FILE))
    print("Loading audio...")

    noisy, sample_rate = load_wav(INPUT_FILE)

    frame_len = int(sample_rate * FRAME_MS / 1000)
    hop = int(sample_rate * HOP_MS / 1000)

    print(
        f"SR={sample_rate} Hz | Frame={frame_len} | "
        f"Hop={hop} | Alpha={ALPHA} | Beta={BETA}"
    )

    print("Creating DFT and IDFT matrices...")

    W = dft_matrix(frame_len)
    iW = idft_matrix(frame_len)

    win = hamming(frame_len)

    print("STFT...")

    spec, original_length = stft(noisy, W, win, hop)

    print("Simple noise estimation...")

    noise_frames = max(
        1,
        math.ceil(NOISE_DURATION * sample_rate / hop)
    )

    noise = noise_profile(spec, noise_frames)

    print(
        f"Noise estimation duration: {NOISE_DURATION} seconds "
        f"({noise_frames} frames)"
    )

    print("Spectral subtraction...")

    enhanced_spec = spectral_subtract(
        spec,
        noise,
        ALPHA,
        BETA
    )

    print("Inverse STFT...")

    enhanced = istft(
        enhanced_spec,
        iW,
        win,
        hop,
        original_length
    )

    print("Saving enhanced audio...")

    save_wav(OUTPUT_FILE, enhanced, sample_rate)

    print(f"Saved: {OUTPUT_FILE}")

    if os.path.exists(CLEAN_REFERENCE):
        clean, clean_sample_rate = load_wav(CLEAN_REFERENCE)

        if clean_sample_rate != sample_rate:
            print("Warning: Clean reference sample rate does not match.")
        else:
            length = min(len(clean), len(noisy), len(enhanced))

            clean = clean[:length]
            noisy_eval = noisy[:length]
            enhanced_eval = enhanced[:length]

            snr_before = snr(clean, noisy_eval)
            snr_after = snr(clean, enhanced_eval)

            print("\n=== SNR Evaluation ===")
            print(f"SNR Before:  {snr_before:.2f} dB")
            print(f"SNR After:   {snr_after:.2f} dB")
            print(f"Improvement: {snr_after - snr_before:.2f} dB")

    else:
        print("\nClean reference not found. SNR evaluation skipped.")

    print("\nDone.")


if __name__ == "__main__":
    main()


// 
