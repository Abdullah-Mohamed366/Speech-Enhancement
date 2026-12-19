
import math
import os
import sys
import wave
import time
import numpy as np


if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))


FRAME_MS = 25
HOP_MS = 10
FFT_SIZE = 2048

ALPHA = 1.8
BETA = 0.03

NOISE_DURATION = 0.5
NOISE_SMOOTHING = 0.92

ENERGY_THRESHOLD = 2.5
FLATNESS_THRESHOLD = 0.35
MAX_NOISE_ENERGY_RATIO = 8.0


TESTS = [
    {
        "name": "Stationary Noise",
        "noisy": "noisy_rain.wav",
        "clean": "clean_reference.wav",
        "output": "enhanced_stationary.wav",
        "adaptive": False
    },
    {
        "name": "Variable Traffic Noise",
        "noisy": "noisy_traffic.wav",
        "clean": "clean_reference_traffic.wav",
        "output": "enhanced_traffic.wav",
        "adaptive": True
    }
]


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

        audio = np.where(
            audio >= 0x800000,
            audio - 0x1000000,
            audio
        )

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

    return (
        0.54
        - 0.46 * np.cos(
            2.0 * np.pi * indices / (n - 1)
        )
    )


def bit_reversal_indices(n):
    indices = np.zeros(n, dtype=np.int64)
    j = 0

    for i in range(n):
        indices[i] = j
        bit = n >> 1

        while bit > 0 and (j & bit):
            j ^= bit
            bit >>= 1

        j ^= bit

    return indices


def fft_frames(frames):
    n_frames, n = frames.shape

    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("FFT size must be a power of 2")

    indices = bit_reversal_indices(n)

    result = np.asarray(
        frames,
        dtype=np.complex128
    )[:, indices].copy()

    size = 2

    while size <= n:
        half = size // 2

        angles = (
            -2.0 * np.pi
            * np.arange(half) / size
        )

        twiddles = np.exp(1j * angles)

        blocks = result.reshape(
            n_frames,
            n // size,
            size
        )

        even = blocks[:, :, :half].copy()
        odd = blocks[:, :, half:].copy()

        temp = odd * twiddles

        blocks[:, :, :half] = even + temp
        blocks[:, :, half:] = even - temp

        size *= 2

    return result


def ifft_frames(spec):
    return (
        np.conjugate(
            fft_frames(np.conjugate(spec))
        ) / spec.shape[1]
    )


def stft(signal, win, hop, fft_size):
    n = len(signal)
    frame_len = len(win)

    n_frames = max(
        1,
        math.ceil(
            max(0, n - frame_len) / hop
        ) + 1
    )

    frames = np.zeros(
        (n_frames, fft_size),
        dtype=np.float64
    )

    for m in range(n_frames):
        start = m * hop
        frame = signal[start:start + frame_len]

        frames[m, :len(frame)] = (
            frame * win[:len(frame)]
        )

    return fft_frames(frames), n


def istft(spec, win, hop, signal_length):
    n_frames, fft_size = spec.shape
    frame_len = len(win)

    total_len = (
        (n_frames - 1) * hop + frame_len
    )

    output = np.zeros(total_len)
    normalization = np.zeros(total_len)

    frames = np.real(ifft_frames(spec))

    for m in range(n_frames):
        start = m * hop

        frame = frames[m, :frame_len] * win

        output[start:start + frame_len] += frame

        normalization[start:start + frame_len] += (
            win * win
        )

    valid = normalization > 1e-10

    output[valid] /= normalization[valid]

    return output[:signal_length]


def spectral_flatness(magnitude):
    magnitude = magnitude[1:]

    eps = 1e-12

    geometric_mean = np.exp(
        np.mean(np.log(magnitude + eps))
    )

    arithmetic_mean = np.mean(magnitude)

    return geometric_mean / (arithmetic_mean + eps)


def simple_noise_profile(spec, initial_frames):
    magnitudes = np.abs(spec)

    initial_frames = max(
        1,
        min(initial_frames, len(magnitudes))
    )

    noise = np.mean(
        magnitudes[:initial_frames],
        axis=0
    )

    return np.repeat(
        noise[np.newaxis, :],
        len(magnitudes),
        axis=0
    )


def adaptive_noise_profile(spec, initial_frames):
    magnitudes = np.abs(spec)

    n_frames = len(magnitudes)

    initial_frames = max(
        1,
        min(initial_frames, n_frames)
    )

    noise = np.mean(
        magnitudes[:initial_frames],
        axis=0
    )

    noise_profiles = np.zeros_like(magnitudes)

    noise_profiles[:initial_frames] = noise

    updated_frames = 0

    for i in range(initial_frames, n_frames):
        current = magnitudes[i]

        noise_profiles[i] = noise

        noise_power = np.mean(noise * noise)
        frame_power = np.mean(current * current)

        energy_ratio = (
            frame_power / (noise_power + 1e-12)
        )

        flatness = spectral_flatness(current)

        is_noise = (
            energy_ratio <= ENERGY_THRESHOLD
            or (
                flatness >= FLATNESS_THRESHOLD
                and energy_ratio <= MAX_NOISE_ENERGY_RATIO
            )
        )

        if is_noise:
            noise = (
                NOISE_SMOOTHING * noise
                + (1.0 - NOISE_SMOOTHING) * current
            )

            updated_frames += 1

    return noise_profiles, updated_frames


def spectral_subtract(spec, noise, alpha, beta):
    magnitudes = np.abs(spec)

    estimated_magnitude = np.maximum(
        magnitudes - alpha * noise,
        beta * noise
    )

    gain = estimated_magnitude / (
        magnitudes + 1e-12
    )

    return spec * gain


def calculate_snr(reference, signal):
    length = min(
        len(reference),
        len(signal)
    )

    reference = reference[:length]
    signal = signal[:length]

    error = reference - signal

    signal_power = np.sum(reference * reference)
    noise_power = np.sum(error * error)

    if noise_power <= 1e-20:
        return float("inf")

    if signal_power <= 1e-20:
        return float("-inf")

    return 10.0 * np.log10(
        signal_power / noise_power
    )


def process_test(test):
    print("\n" + "=" * 55)
    print(test["name"])
    print("=" * 55)

    noisy_path = os.path.join(BASE_DIR, test["noisy"])
    clean_path = os.path.join(BASE_DIR, test["clean"])
    output_path = os.path.join(BASE_DIR, test["output"])

    if not os.path.exists(noisy_path):
        print("Noisy file not found:", test["noisy"])
        return

    print("Loading noisy audio...")

    noisy, sample_rate = load_wav(noisy_path)

    if test["adaptive"]:
        noisy = noisy[:int(15 * sample_rate)]
        print("Testing first 15 seconds only.")

    frame_len = int(sample_rate * FRAME_MS / 1000)
    hop = int(sample_rate * HOP_MS / 1000)

    if FFT_SIZE < frame_len:
        raise ValueError(
            "FFT_SIZE must be greater than frame length"
        )

    print(
        f"SR={sample_rate} Hz | "
        f"Frame={frame_len} | "
        f"Hop={hop} | "
        f"FFT Size={FFT_SIZE}"
    )

    win = hamming(frame_len)

    processing_start = time.perf_counter()

    print("STFT...")

    spec, original_length = stft(
        noisy,
        win,
        hop,
        FFT_SIZE
    )

    noise_frames = max(
        1,
        math.ceil(NOISE_DURATION * sample_rate / hop)
    )

    if test["adaptive"]:
        print("Adaptive noise estimation...")

        noise_profiles, updated_frames = (
            adaptive_noise_profile(
                spec,
                noise_frames
            )
        )

        print(
            "Adaptive updates:",
            updated_frames,
            "frames"
        )

    else:
        print("Simple noise estimation...")

        noise_profiles = simple_noise_profile(
            spec,
            noise_frames
        )

        print(
            "Noise estimation duration:",
            NOISE_DURATION,
            "seconds"
        )

    print("Spectral subtraction...")

    enhanced_spec = spectral_subtract(
        spec,
        noise_profiles,
        ALPHA,
        BETA
    )

    print("Inverse STFT...")

    enhanced = istft(
        enhanced_spec,
        win,
        hop,
        original_length
    )

    processing_time = (
        time.perf_counter() - processing_start
    )

    print("Saving enhanced audio...")

    save_wav(
        output_path,
        enhanced,
        sample_rate
    )

    print("Saved:", output_path)

    duration = len(noisy) / sample_rate

    print("\nProcessing Performance")
    print(f"Audio duration: {duration:.2f} seconds")
    print(f"Processing time: {processing_time:.3f} seconds")

    if processing_time > 0:
        rtf = processing_time / duration

        print(f"Real-Time Factor: {rtf:.4f}")

        if rtf < 1:
            print("Processing is faster than real time.")
        else:
            print("Processing is slower than real time.")

    if not os.path.exists(clean_path):
        print("\nClean reference not found.")
        print("SNR evaluation skipped.")
        return

    print("\nLoading clean reference...")

    clean, clean_sample_rate = load_wav(clean_path)

    if clean_sample_rate != sample_rate:
        print("SNR evaluation skipped: sample rates differ.")
        return

    if test["adaptive"]:
        clean = clean[:int(15 * sample_rate)]

    length = min(
        len(clean),
        len(noisy),
        len(enhanced)
    )

    if len(clean) != len(noisy):
        print(
            "Warning: Clean and noisy durations differ."
        )
        print(
            "SNR uses the common starting duration."
        )
        print(
            "This is valid only if both recordings "
            "are aligned from the beginning."
        )

    clean_eval = clean[:length]
    noisy_eval = noisy[:length]
    enhanced_eval = enhanced[:length]

    snr_before = calculate_snr(
        clean_eval,
        noisy_eval
    )

    snr_after = calculate_snr(
        clean_eval,
        enhanced_eval
    )

    print("\nSNR Evaluation")
    print(f"SNR Before: {snr_before:.2f} dB")
    print(f"SNR After:  {snr_after:.2f} dB")

    print(
        f"SNR Improvement: "
        f"{snr_after - snr_before:.2f} dB"
    )


def main():
    print("Speech Enhancement Project")
    print("Application directory:", BASE_DIR)

    for test in TESTS:
        process_test(test)

    print("\n" + "=" * 55)
    print("All tests completed.")
    print("=" * 55)


if __name__ == "__main__":
    main()
