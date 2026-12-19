Speech Enhancement – DSP Project

1. Project Description

This project implements a speech enhancement system using Digital Signal Processing (DSP) techniques.

The main goal is to reduce background noise from noisy speech recordings while preserving the original speech signal.

The project supports two test cases:

- Stationary Noise:** Reducing stationary background noise.
- Variable Traffic Noise:** Reducing changing background noise using adaptive noise estimation.

The system processes noisy audio recordings without requiring a separate noise reference as an input to the enhancement algorithm.

2. Implemented DSP Techniques

The project implements the following DSP techniques:

- Short-Time Fourier Transform (STFT).
- Inverse Short-Time Fourier Transform (ISTFT).
- Hamming window.
- Radix-2 FFT and IFFT implemented from scratch.
- Simple noise estimation using the first 0.5 seconds.
- Adaptive noise estimation for variable background noise.
- Spectral subtraction.
- Signal-to-Noise Ratio (SNR) calculation before and after enhancement.

The core DSP operations are implemented manually by the team using Python and NumPy array and matrix operations.

No ready-made FFT, STFT, or speech enhancement libraries are used.

3. Project Files

Source Code and Execution Files

- `main.py`: Main Python source code.
- `requirements.txt`: Required Python packages.
- `run.bat`: Runs the project using Python.
- `build.bat`: Builds the standalone Windows executable.
- `speech_enhancement.exe`: Standalone Windows executable.

Input Audio Files

- `noisy_rain.wav`: Noisy input used for the stationary noise test.
- `clean_reference.wav`: Clean reference used only for SNR evaluation.
- `noisy_traffic.wav`: Noisy input used for the variable traffic noise test.
- `clean_reference_traffic.wav`: Clean reference used only for SNR evaluation of the traffic test.

Output Audio Files

- `enhanced_stationary.wav`: Enhanced output for the stationary noise test.
- `enhanced_traffic.wav`: Enhanced output for the variable traffic noise test.

Output files are generated automatically when the program runs.

4. How to Run

Option A: Windows Executable (Recommended)

1. Place `speech_enhancement.exe` and the required input WAV files in the same folder.
2. Place the clean reference WAV files in the same folder if SNR evaluation is required.
3. Double-click `speech_enhancement.exe`.
4. The program processes the configured audio files.
5. The enhanced audio files are saved in the same folder.

No Python installation is required to run the executable.

Option B: Run Using Python

**Requirements:**

- Python 3
- NumPy

Install the required packages:

```bash
py -m pip install -r requirements.txt
```

Run the program:

```bash
python main.py
```

Building the Executable

After installing the requirements, double-click:

```text
build.bat
```

The executable will be generated as:

```text
speech_enhancement.exe
```

Keep the required input WAV files in the same folder as the executable.

5. Input and Output

Input

The system uses noisy WAV recordings:

- `noisy_rain.wav`
- `noisy_traffic.wav`

Clean reference recordings are optional and are used only for SNR evaluation.

Output

The system generates:

- `enhanced_stationary.wav`
- `enhanced_traffic.wav`

The WAV loader supports PCM 8-bit, 16-bit, 24-bit, and 32-bit audio input.

Multichannel audio is converted to mono before processing. Enhanced output is saved as a mono 16-bit PCM WAV file.

6. SNR Evaluation

The Signal-to-Noise Ratio (SNR) is calculated before and after enhancement when the corresponding clean reference recording is available.

Stationary Noise Results

- **SNR Before:** 8.10 dB
- **SNR After:** 13.72 dB
- **SNR Improvement:** 5.62 dB

### Variable Traffic Noise Results

- **Test Duration:** First 15 seconds
- **SNR Before:** 6.78 dB
- **SNR After:** 10.74 dB
- **SNR Improvement:** 3.96 dB

The results show an improvement in SNR for both test cases.

Actual results may vary depending on the input recordings and their alignment with the clean reference files.

7. Team Implementation

The team implemented the main DSP processing blocks, including:

- Radix-2 FFT and IFFT.
- Hamming window.
- STFT and inverse STFT.
- Simple and adaptive noise estimation.
- Spectral subtraction.
- SNR calculation.

Basic WAV file reading and writing are implemented using Python's standard `wave` module.

NumPy is used for numerical array and matrix operations.

8. Important Notes

- The enhancement algorithm processes noisy audio recordings without using clean reference recordings.
- Clean reference files are used only for SNR evaluation.
- The stationary noise test uses simple noise estimation.
- The variable traffic noise test uses adaptive noise estimation.
- Required WAV input files must be placed beside `main.py` or `speech_enhancement.exe`.
- Enhanced audio files are generated automatically after processing.
