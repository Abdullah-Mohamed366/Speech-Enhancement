/**
 * Pure JavaScript Custom DSP Engine matching main.py:
 * - Default settings: ALPHA = 5.0, BETA = 0.005, FRAME_MS = 25, HOP_MS = 10, BLOCK = 128, QUIET_PERCENTILE = 15
 * - PCM WAV I/O (8/16/24/32-bit), Radix-2 Cooley-Tukey FFT/IFFT, STFT/ISTFT (WOLA)
 * - Block-adaptive noise floor estimation & spectro-temporal spectral subtraction
 * - Objective metrics: Global SNR, Segmental SNR (20ms/10ms), Log-Spectral Distance (LSD), RMSE
 * - Synthetic scenario noise generators (fan, traffic, environment, changing), benchmark, & self-checks
 */

export const FRAME_MS = 25;
export const HOP_MS = 10;
export const DEFAULT_ALPHA = 5.0;
export const DEFAULT_BETA = 0.005;
export const BLOCK_SIZE = 128;
export const QUIET_PERCENTILE = 15;

export const SCENARIOS = ["fan", "traffic", "environment", "changing"];
export const BENCHMARK_SNRS = [0.0, 5.0, 10.0, 15.0];
export const SCENARIO_SEEDS = {
  fan: 101,
  traffic: 202,
  environment: 303,
  changing: 404,
};
export const LISTENING_CASES = [
  { scenario: "fan", snrDb: 5.0, label: "Fan Noise (5 dB)" },
  { scenario: "traffic", snrDb: 5.0, label: "Traffic Noise (5 dB)" },
  { scenario: "environment", snrDb: 10.0, label: "Environment Noise (10 dB)" },
  { scenario: "changing", snrDb: 8.0, label: "Changing Noise (8 dB)" },
];

export function decodeWav(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (arrayBuffer.byteLength < 44) {
    throw new Error("File is too small to be a valid WAV file.");
  }

  const riff = readAscii(view, 0, 4);
  const wave = readAscii(view, 8, 4);
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error("Expected an uncompressed integer PCM WAV file.");
  }

  let offset = 12;
  let audioFormat = null;
  let channels = null;
  let sampleRate = null;
  let bitsPerSample = null;
  let dataOffset = null;
  let dataLength = null;

  while (offset + 8 <= arrayBuffer.byteLength) {
    const chunkId = readAscii(view, offset, 4);
    const chunkSize = view.getUint32(offset + 4, true);
    const chunkBody = offset + 8;

    if (chunkId === "fmt ") {
      if (chunkSize < 16 || chunkBody + 16 > arrayBuffer.byteLength) {
        throw new Error("Invalid WAV fmt chunk.");
      }
      audioFormat = view.getUint16(chunkBody, true);
      channels = view.getUint16(chunkBody + 2, true);
      sampleRate = view.getUint32(chunkBody + 4, true);
      bitsPerSample = view.getUint16(chunkBody + 14, true);
    } else if (chunkId === "data") {
      dataOffset = chunkBody;
      dataLength = Math.min(chunkSize, arrayBuffer.byteLength - chunkBody);
      break;
    }

    offset = chunkBody + chunkSize + (chunkSize & 1);
  }

  if (audioFormat === null || dataOffset === null) {
    throw new Error("Missing fmt or data chunk in WAV file.");
  }
  if (audioFormat !== 1 && audioFormat !== 3) {
    throw new Error("Expected an uncompressed integer PCM or float WAV file.");
  }
  if (audioFormat === 1 && ![8, 16, 24, 32].includes(bitsPerSample)) {
    throw new Error("Supported PCM depths are 8, 16, 24 and 32 bits.");
  }
  if (audioFormat === 3 && bitsPerSample !== 32) {
    throw new Error("Supported IEEE-float depth is 32 bits.");
  }
  if (!channels || !sampleRate) {
    throw new Error("Invalid WAV channel count or sample rate.");
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameBytes = channels * bytesPerSample;
  const frameCount = Math.floor(dataLength / frameBytes);
  if (frameCount <= 0) {
    throw new Error("Empty or incomplete WAV data.");
  }

  const mono = new Float64Array(frameCount);
  const scale = audioFormat === 1 ? Math.pow(2, bitsPerSample - 1) : 1.0;

  let pos = dataOffset;
  for (let i = 0; i < frameCount; i++) {
    let sum = 0;
    for (let ch = 0; ch < channels; ch++) {
      let val = 0;
      if (audioFormat === 3) {
        val = view.getFloat32(pos, true);
      } else if (bitsPerSample === 8) {
        val = (view.getUint8(pos) - 128) / scale;
      } else if (bitsPerSample === 16) {
        val = view.getInt16(pos, true) / scale;
      } else if (bitsPerSample === 24) {
        let s =
          view.getUint8(pos) |
          (view.getUint8(pos + 1) << 8) |
          (view.getUint8(pos + 2) << 16);
        if (s >= 0x800000) s -= 0x1000000;
        val = s / scale;
      } else if (bitsPerSample === 32) {
        val = view.getInt32(pos, true) / scale;
      }
      sum += val;
      pos += bytesPerSample;
    }
    mono[i] = sum / channels;
  }

  return { samples: mono, sampleRate, channels, bitsPerSample };
}

export function encodeWav(samples, sampleRate, bits = 16) {
  if (![8, 16, 24, 32].includes(bits)) {
    throw new Error("Choose 8, 16, 24 or 32 bits.");
  }
  const count = samples.length;
  const bytesPerSample = bits / 8;
  const dataSize = count * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * bytesPerSample, true);
  view.setUint16(32, bytesPerSample, true);
  view.setUint16(34, bits, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  const scale = Math.pow(2, bits - 1);
  let pos = 44;
  for (let i = 0; i < count; i++) {
    const clamped = Math.max(-1.0, Math.min(1.0, samples[i]));
    const q = Math.max(-scale, Math.min(scale - 1, Math.round(clamped * scale)));
    if (bits === 8) {
      view.setUint8(pos, q + 128);
    } else if (bits === 16) {
      view.setInt16(pos, q, true);
    } else if (bits === 24) {
      const u = q < 0 ? q + 0x1000000 : q;
      view.setUint8(pos, u & 0xff);
      view.setUint8(pos + 1, (u >> 8) & 0xff);
      view.setUint8(pos + 2, (u >> 16) & 0xff);
    } else {
      view.setInt32(pos, q, true);
    }
    pos += bytesPerSample;
  }

  return buffer;
}

function readAscii(view, offset, length) {
  let out = "";
  for (let i = 0; i < length; i++) {
    out += String.fromCharCode(view.getUint8(offset + i));
  }
  return out;
}

function writeAscii(view, offset, text) {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}

export function hamming(n) {
  const win = new Float64Array(n);
  if (n <= 1) {
    win.fill(1);
    return win;
  }
  for (let i = 0; i < n; i++) {
    win[i] = 0.54 - 0.46 * Math.cos((2.0 * Math.PI * i) / (n - 1));
  }
  return win;
}

const fftPlanCache = new Map();

export function getFftPlan(n) {
  if (n < 1 || (n & (n - 1)) !== 0) {
    throw new Error(`FFT length must be a power of two, got ${n}`);
  }
  if (fftPlanCache.has(n)) {
    return fftPlanCache.get(n);
  }

  const bits = Math.log2(n) | 0;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let x = i;
    let rev = 0;
    for (let b = 0; b < bits; b++) {
      rev = (rev << 1) | (x & 1);
      x >>= 1;
    }
    order[i] = rev;
  }

  const stages = [];
  for (let half = 1; half < n; half *= 2) {
    const cosTable = new Float64Array(half);
    const sinTable = new Float64Array(half);
    for (let k = 0; k < half; k++) {
      const angle = (-Math.PI * k) / half;
      cosTable[k] = Math.cos(angle);
      sinTable[k] = Math.sin(angle);
    }
    stages.push({ half, cosTable, sinTable });
  }

  const plan = { n, order, stages };
  fftPlanCache.set(n, plan);
  return plan;
}

export function fftInPlace(re, im, plan, inverse = false) {
  const { n, order, stages } = plan;

  const tmpRe = new Float64Array(n);
  const tmpIm = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const idx = order[i];
    tmpRe[i] = re[idx];
    tmpIm[i] = inverse ? -im[idx] : im[idx];
  }
  re.set(tmpRe);
  im.set(tmpIm);

  for (let s = 0; s < stages.length; s++) {
    const { half, cosTable, sinTable } = stages[s];
    const step = half * 2;
    for (let base = 0; base < n; base += step) {
      for (let k = 0; k < half; k++) {
        const iEven = base + k;
        const iOdd = iEven + half;
        const wr = cosTable[k];
        const wi = sinTable[k];

        const or = re[iOdd];
        const oi = im[iOdd];
        const tr = or * wr - oi * wi;
        const ti = or * wi + oi * wr;

        const er = re[iEven];
        const ei = im[iEven];
        re[iEven] = er + tr;
        im[iEven] = ei + ti;
        re[iOdd] = er - tr;
        im[iOdd] = ei - ti;
      }
    }
  }

  if (inverse) {
    const invN = 1.0 / n;
    for (let i = 0; i < n; i++) {
      re[i] *= invN;
      im[i] = -im[i] * invN;
    }
  }
}

function quickSelectPercentile(values, p) {
  const sorted = Float64Array.from(values).sort();
  const pos = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function estimateBlockNoise(mags, validIndices, nBins, previousNoise) {
  const count = validIndices.length;
  const power = new Float64Array(count);
  for (let idx = 0; idx < count; idx++) {
    const frameMag = mags[validIndices[idx]];
    let sumSq = 0;
    for (let b = 0; b < nBins; b++) {
      sumSq += frameMag[b] * frameMag[b];
    }
    power[idx] = sumSq / nBins;
  }

  const threshold = quickSelectPercentile(power, QUIET_PERCENTILE);
  const estimate = new Float64Array(nBins);
  let quietCount = 0;
  for (let idx = 0; idx < count; idx++) {
    if (power[idx] <= threshold) {
      const frameMag = mags[validIndices[idx]];
      for (let b = 0; b < nBins; b++) {
        estimate[b] += frameMag[b];
      }
      quietCount++;
    }
  }
  if (quietCount > 0) {
    for (let b = 0; b < nBins; b++) {
      estimate[b] /= quietCount;
    }
  }

  if (previousNoise === null) {
    return estimate;
  }

  let prevMean = 0;
  let prevMax = 0;
  for (let b = 0; b < nBins; b++) {
    prevMean += previousNoise[b];
    if (previousNoise[b] > prevMax) prevMax = previousNoise[b];
  }
  prevMean /= nBins;

  const updated = new Float64Array(nBins);
  for (let b = 0; b < nBins; b++) {
    const prev = previousNoise[b];
    let est = estimate[b];
    if (prevMax > 1e-12) {
      const limit = 3.0 * prev + 0.1 * prevMean;
      if (est > limit) est = limit;
    }
    const rate = est < prev ? 0.65 : 0.12;
    updated[b] = prev + rate * (est - prev);
  }
  return updated;
}

export async function enhanceAudio(
  audio,
  sampleRate,
  { alpha = DEFAULT_ALPHA, beta = DEFAULT_BETA, onProgress = null, buildSpectrogram = true } = {}
) {
  const tStart = performance.now();
  if (audio.length === 0) {
    return {
      enhanced: new Float64Array(0),
      elapsedSec: 0,
      durationSec: 0,
      nfft: 0,
      frameLength: 0,
      hopLength: 0,
      spectrogram: null,
    };
  }

  const length = Math.max(2, Math.round((sampleRate * FRAME_MS) / 1000));
  const hop = Math.max(1, Math.round((sampleRate * HOP_MS) / 1000));
  const nfft = 1 << Math.ceil(Math.log2(length));
  const nBins = (nfft >> 1) + 1;
  const plan = getFftPlan(nfft);
  const win = hamming(length);
  const winSq = new Float64Array(length);
  for (let i = 0; i < length; i++) winSq[i] = win[i] * win[i];

  const margin = length >> 1;
  const totalPadded = margin + audio.length + length + hop;
  const padded = new Float64Array(totalPadded);
  padded.set(audio, margin);

  const nFrames = Math.floor((audio.length + hop - 1) / hop) + 1;
  const output = new Float64Array(totalPadded);
  const weights = new Float64Array(totalPadded);

  const specColsTarget = buildSpectrogram ? Math.min(nFrames, 240) : 0;
  const specBinsTarget = buildSpectrogram ? Math.min(nBins, 128) : 0;
  const noisySpecVis = buildSpectrogram
    ? new Float32Array(specColsTarget * specBinsTarget).fill(-120)
    : null;
  const enhSpecVis = buildSpectrogram
    ? new Float32Array(specColsTarget * specBinsTarget).fill(-120)
    : null;

  let noise = null;
  let prevGain = null;

  const fftRe = new Float64Array(nfft);
  const fftIm = new Float64Array(nfft);
  const rawGain = new Float64Array(nBins);
  const smoothFreqGain = new Float64Array(nBins);

  for (let blockStart = 0; blockStart < nFrames; blockStart += BLOCK_SIZE) {
    const blockEnd = Math.min(nFrames, blockStart + BLOCK_SIZE);
    const blockLen = blockEnd - blockStart;

    const specsRe = new Array(blockLen);
    const specsIm = new Array(blockLen);
    const mags = new Array(blockLen);
    const validIndices = [];

    for (let f = 0; f < blockLen; f++) {
      const globalIdx = blockStart + f;
      const frameOffset = globalIdx * hop;

      fftRe.fill(0);
      fftIm.fill(0);
      for (let i = 0; i < length; i++) {
        fftRe[i] = padded[frameOffset + i] * win[i];
      }
      fftInPlace(fftRe, fftIm, plan, false);

      const sRe = fftRe.slice(0, nBins);
      const sIm = fftIm.slice(0, nBins);
      const mag = new Float64Array(nBins);
      for (let b = 0; b < nBins; b++) {
        mag[b] = Math.hypot(sRe[b], sIm[b]);
      }

      specsRe[f] = sRe;
      specsIm[f] = sIm;
      mags[f] = mag;

      const center = globalIdx * hop;
      if (center >= margin && center + length - margin <= audio.length) {
        validIndices.push(f);
      }
    }

    if (validIndices.length > 0) {
      noise = estimateBlockNoise(mags, validIndices, nBins, noise);
    }

    for (let f = 0; f < blockLen; f++) {
      const globalIdx = blockStart + f;
      const sRe = specsRe[f];
      const sIm = specsIm[f];
      const mag = mags[f];

      if (noise !== null) {
        for (let b = 0; b < nBins; b++) {
          const m = mag[b];
          const nVal = noise[b];
          const target = Math.max(m - alpha * nVal, beta * nVal);
          rawGain[b] = Math.min(1.0, target / Math.max(m, 1e-15));
        }

        if (nBins >= 3) {
          smoothFreqGain[0] = 0.8 * rawGain[0] + 0.2 * rawGain[1];
          for (let b = 1; b < nBins - 1; b++) {
            smoothFreqGain[b] =
              0.2 * rawGain[b - 1] + 0.6 * rawGain[b] + 0.2 * rawGain[b + 1];
          }
          smoothFreqGain[nBins - 1] =
            0.2 * rawGain[nBins - 2] + 0.8 * rawGain[nBins - 1];
        } else {
          smoothFreqGain.set(rawGain);
        }

        if (prevGain === null) {
          prevGain = new Float64Array(smoothFreqGain);
        }

        for (let b = 0; b < nBins; b++) {
          const curr = smoothFreqGain[b];
          const state = prevGain[b];
          const coef = curr >= state ? 0.35 : 0.7;
          const g = coef * state + (1.0 - coef) * curr;
          prevGain[b] = g;
          sRe[b] *= g;
          sIm[b] *= g;
        }
      }

      if (buildSpectrogram) {
        const col = Math.min(
          specColsTarget - 1,
          Math.floor((globalIdx / nFrames) * specColsTarget)
        );
        if (col >= 0) {
          for (let sb = 0; sb < specBinsTarget; sb++) {
            const bin = Math.min(nBins - 1, Math.floor((sb / specBinsTarget) * nBins));
            const noisyDb = 20 * Math.log10(mag[bin] + 1e-6);
            const enhMag = Math.hypot(sRe[bin], sIm[bin]);
            const enhDb = 20 * Math.log10(enhMag + 1e-6);
            const idx = col * specBinsTarget + sb;
            if (noisyDb > noisySpecVis[idx]) noisySpecVis[idx] = noisyDb;
            if (enhDb > enhSpecVis[idx]) enhSpecVis[idx] = enhDb;
          }
        }
      }

      fftRe[0] = sRe[0];
      fftIm[0] = 0;
      for (let b = 1; b < nBins - 1; b++) {
        fftRe[b] = sRe[b];
        fftIm[b] = sIm[b];
        fftRe[nfft - b] = sRe[b];
        fftIm[nfft - b] = -sIm[b];
      }
      if (nfft % 2 === 0) {
        fftRe[nBins - 1] = sRe[nBins - 1];
        fftIm[nBins - 1] = 0;
      }

      fftInPlace(fftRe, fftIm, plan, true);

      const frameOffset = globalIdx * hop;
      for (let i = 0; i < length; i++) {
        output[frameOffset + i] += fftRe[i] * win[i];
        weights[frameOffset + i] += winSq[i];
      }
    }

    if (onProgress) {
      onProgress(blockEnd / nFrames);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  const enhanced = new Float64Array(audio.length);
  for (let i = 0; i < audio.length; i++) {
    const w = weights[margin + i];
    enhanced[i] = w > 1e-12 ? output[margin + i] / w : 0;
  }

  const elapsedSec = (performance.now() - tStart) / 1000;
  return {
    enhanced,
    elapsedSec,
    durationSec: audio.length / sampleRate,
    nfft,
    frameLength: length,
    hopLength: hop,
    spectrogram: buildSpectrogram
      ? {
          cols: specColsTarget,
          bins: specBinsTarget,
          noisy: noisySpecVis,
          enhanced: enhSpecVis,
        }
      : null,
  };
}

// Objective evaluation metrics matching main.py.

export function computeSnr(reference, signal) {
  const len = Math.min(reference.length, signal.length);
  let power = 0;
  let error = 0;
  for (let i = 0; i < len; i++) {
    const r = reference[i];
    const d = r - signal[i];
    power += r * r;
    error += d * d;
  }
  if (power === 0) return NaN;
  return error === 0 ? Infinity : 10 * Math.log10(power / error);
}

export function computeRmse(reference, signal) {
  const len = Math.min(reference.length, signal.length);
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const d = reference[i] - signal[i];
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / len);
}

/**
 * Mean segmental SNR (dB) over non-silent short frames (frame_ms=20, hop_ms=10, floor=-10, ceiling=35).
 */
export function computeSegmentalSnr(
  reference,
  signal,
  sampleRate,
  frameMs = 20,
  hopMs = 10,
  floor = -10.0,
  ceiling = 35.0
) {
  const len = Math.min(reference.length, signal.length);
  const frame = Math.max(1, Math.round((sampleRate * frameMs) / 1000));
  const hop = Math.max(1, Math.round((sampleRate * hopMs) / 1000));
  if (len < frame) return NaN;

  let sumSnr = 0;
  let count = 0;
  for (let start = 0; start <= len - frame; start += hop) {
    let rp = 0;
    let ep = 0;
    for (let i = 0; i < frame; i++) {
      const r = reference[start + i];
      const d = r - signal[start + i];
      rp += r * r;
      ep += d * d;
    }
    if (rp / frame < 1e-8) continue;
    const ratio = rp / Math.max(ep, 1e-20);
    const val = Math.max(floor, Math.min(ceiling, 10 * Math.log10(ratio)));
    sumSnr += val;
    count++;
  }
  return count > 0 ? sumSnr / count : NaN;
}

/**
 * Mean log-spectral distance (dB) matching log_spectral_distance in main.py.
 */
export function computeLogSpectralDistance(clean, processed, sampleRate, floor = 1e-4) {
  const len = Math.min(clean.length, processed.length);
  if (len === 0) return NaN;
  const size = Math.max(16, Math.round(sampleRate * 0.032));
  const nfft = 1 << Math.ceil(Math.log2(size));
  const hop = Math.max(1, nfft >> 2);
  const win = hamming(nfft);
  const nBins = (nfft >> 1) + 1;
  const nFrames = Math.floor((len + hop - 1) / hop) + 1;
  const plan = getFftPlan(nfft);

  const padBefore = nfft >> 1;
  const cleanPad = new Float64Array(padBefore + len + nfft);
  cleanPad.set(clean.subarray(0, len), padBefore);
  const procPad = new Float64Array(padBefore + len + nfft);
  procPad.set(processed.subarray(0, len), padBefore);

  const cRe = new Float64Array(nfft);
  const cIm = new Float64Array(nfft);
  const pRe = new Float64Array(nfft);
  const pIm = new Float64Array(nfft);

  let totalDist = 0;
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    for (let i = 0; i < nfft; i++) {
      cRe[i] = cleanPad[start + i] * win[i];
      cIm[i] = 0;
      pRe[i] = procPad[start + i] * win[i];
      pIm[i] = 0;
    }
    fftInPlace(cRe, cIm, plan, false);
    fftInPlace(pRe, pIm, plan, false);

    let sqSum = 0;
    for (let b = 0; b < nBins; b++) {
      const cMag = Math.max(Math.hypot(cRe[b], cIm[b]), floor);
      const pMag = Math.max(Math.hypot(pRe[b], pIm[b]), floor);
      const diff = 20 * Math.log10(cMag) - 20 * Math.log10(pMag);
      sqSum += diff * diff;
    }
    totalDist += Math.sqrt(sqSum / nBins);
  }

  return totalDist / nFrames;
}

export function evaluateMetrics(clean, noisy, enhanced, sampleRate) {
  const snrBefore = computeSnr(clean, noisy);
  const snrAfter = computeSnr(clean, enhanced);
  const segBefore = computeSegmentalSnr(clean, noisy, sampleRate);
  const segAfter = computeSegmentalSnr(clean, enhanced, sampleRate);
  const lsdBefore = computeLogSpectralDistance(clean, noisy, sampleRate);
  const lsdAfter = computeLogSpectralDistance(clean, enhanced, sampleRate);
  const rmseBefore = computeRmse(clean, noisy);
  const rmseAfter = computeRmse(clean, enhanced);

  return {
    snrBefore,
    snrAfter,
    snrDelta: snrAfter - snrBefore,
    segBefore,
    segAfter,
    segDelta: segAfter - segBefore,
    lsdBefore,
    lsdAfter,
    lsdDelta: lsdAfter - lsdBefore,
    rmseBefore,
    rmseAfter,
  };
}

// Synthetic benchmark & scenario generators matching main.py.

function createPrng(seed) {
  let state = seed >>> 0;
  return {
    uniform() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    normal() {
      let u1 = this.uniform();
      if (u1 < 1e-12) u1 = 1e-12;
      const u2 = this.uniform();
      return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    },
  };
}

function normalArray(rng, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = rng.normal();
  return out;
}

function smoothSignal(signal, width) {
  const w = Math.max(1, Math.round(width));
  if (w === 1) return Float64Array.from(signal);
  const n = signal.length;
  const out = new Float64Array(n);
  const half = Math.floor(w / 2);
  const prefix = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) prefix[i + 1] = prefix[i] + signal[i];
  for (let i = 0; i < n; i++) {
    const lo = Math.max(0, i - half);
    const hi = Math.min(n - 1, i - half + w - 1);
    out[i] = (prefix[hi + 1] - prefix[lo]) / w;
  }
  return out;
}

function trafficNoise(rng, n, sr) {
  const white = normalArray(rng, n);
  const width = Math.max(1, Math.round(sr * 0.002));
  const rumble = smoothSignal(smoothSignal(white, width), width);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    rumble[i] *= 0.6 + 0.4 * Math.sin(2 * Math.PI * 0.3 * t + 0.4);
  }
  return rumble;
}

function environmentNoise(rng, n, sr) {
  const white = normalArray(rng, n);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const hiss = white[i] - 0.9 * (i > 0 ? white[i - 1] : 0);
    const t = i / sr;
    const hum =
      0.5 * Math.sin(2 * Math.PI * 120 * t) +
      0.3 * Math.sin(2 * Math.PI * 180 * t + 0.7);
    out[i] = hiss + hum;
  }
  return out;
}

function changingNoise(rng, n, sr) {
  const traffic = trafficNoise(rng, n, sr);
  const env = environmentNoise(rng, n, sr);
  const duration = n / sr;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / sr;
    const crossfade = t / duration;
    let level =
      0.2 +
      1.3 * 0.5 * (1 + Math.tanh((t - 0.55 * duration) / (0.12 * duration)));
    const tail = Math.max(0, Math.min(1, (t - 0.8 * duration) / (0.2 * duration)));
    level *= 1.0 - 0.45 * tail;
    out[i] = (0.8 * traffic[i] + 1.2 * crossfade * env[i]) * level;
  }
  return out;
}

export function makeNoise(kind, n, sr, seed = SCENARIO_SEEDS[kind] ?? 101) {
  const rng = createPrng(seed);
  if (kind === "fan") {
    const white = normalArray(rng, n);
    const sm = smoothSignal(white, Math.round(sr * 0.0015));
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      sm[i] *= 0.8 + 0.2 * Math.sin(2 * Math.PI * 0.5 * t);
    }
    return sm;
  }
  if (kind === "traffic") return trafficNoise(rng, n, sr);
  if (kind === "environment") return environmentNoise(rng, n, sr);
  if (kind === "changing") return changingNoise(rng, n, sr);
  throw new Error(`Unknown noise scenario: ${kind}`);
}

export function mixAtSnr(clean, noise, snrDb) {
  let cleanSum = 0;
  let noiseSum = 0;
  const n = clean.length;
  for (let i = 0; i < n; i++) {
    cleanSum += clean[i] * clean[i];
    noiseSum += noise[i] * noise[i];
  }
  const cleanPower = cleanSum / n;
  const noisePower = noiseSum / n;
  if (cleanPower === 0 || noisePower === 0) {
    throw new Error("Clean signal and noise must be non-silent.");
  }
  const scale = Math.sqrt(cleanPower / Math.pow(10, snrDb / 10) / noisePower);
  const mixed = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    mixed[i] = clean[i] + noise[i] * scale;
  }
  return mixed;
}

export async function runBenchmarkSuite(
  clean,
  sr,
  { alpha = DEFAULT_ALPHA, beta = DEFAULT_BETA, scenarios = SCENARIOS, snrs = BENCHMARK_SNRS, onRow = null } = {}
) {
  const rows = [];
  const duration = clean.length / sr;
  for (const scenario of scenarios) {
    const noise = makeNoise(scenario, clean.length, sr);
    for (const targetSnr of snrs) {
      const noisy = mixAtSnr(clean, noise, targetSnr);
      const res = await enhanceAudio(noisy, sr, {
        alpha,
        beta,
        buildSpectrogram: false,
      });
      const m = evaluateMetrics(clean, noisy, res.enhanced, sr);
      const row = {
        scenario,
        targetSnrDb: targetSnr,
        snrBeforeDb: m.snrBefore,
        snrAfterDb: m.snrAfter,
        snrImprovementDb: m.snrDelta,
        segBeforeDb: m.segBefore,
        segAfterDb: m.segAfter,
        segImprovementDb: m.segDelta,
        lsdBeforeDb: m.lsdBefore,
        lsdAfterDb: m.lsdAfter,
        rmseBefore: m.rmseBefore,
        rmseAfter: m.rmseAfter,
        dspTimeS: res.elapsedSec,
        rtf: res.elapsedSec / duration,
      };
      rows.push(row);
      if (onRow) onRow(row, rows.length, scenarios.length * snrs.length);
      await new Promise((r) => setTimeout(r, 0));
    }
  }
  return rows;
}

/**
 * Built-in browser self-checks matching --verify in main.py.
 */
export async function runSelfChecks() {
  const checks = [];
  const push = (name, ok, detail = "") => checks.push({ name, ok: Boolean(ok), detail });

  // 1. Hamming checks
  const h1 = hamming(1);
  push("hamming(1) is unity", Math.abs(h1[0] - 1.0) < 1e-12);
  const h64 = hamming(64);
  let symErr = 0;
  for (let i = 0; i < 64; i++) symErr = Math.max(symErr, Math.abs(h64[i] - h64[63 - i]));
  push("hamming(64) is symmetric & endpoints are 0.08",
    symErr < 1e-12 && Math.abs(h64[0] - 0.08) < 1e-12 && Math.abs(h64[63] - 0.08) < 1e-12,
    `symErr=${symErr.toExponential(2)}`);

  // 2. Direct DFT vs Radix-2 FFT & roundtrip
  const rng = createPrng(777);
  let worstDft = 0;
  let worstInv = 0;
  for (const n of [8, 32, 128, 512]) {
    const plan = getFftPlan(n);
    const xRe = new Float64Array(n);
    const xIm = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xRe[i] = rng.normal();
      xIm[i] = rng.normal();
    }
    const re = xRe.slice();
    const im = xIm.slice();
    fftInPlace(re, im, plan, false);

    // Compare against direct DFT O(N^2) on small sizes
    if (n <= 128) {
      for (let k = 0; k < n; k++) {
        let dRe = 0;
        let dIm = 0;
        for (let m = 0; m < n; m++) {
          const ang = (-2 * Math.PI * k * m) / n;
          const c = Math.cos(ang);
          const s = Math.sin(ang);
          dRe += xRe[m] * c - xIm[m] * s;
          dIm += xRe[m] * s + xIm[m] * c;
        }
        worstDft = Math.max(worstDft, Math.hypot(re[k] - dRe, im[k] - dIm));
      }
    }
    fftInPlace(re, im, plan, true);
    for (let i = 0; i < n; i++) {
      worstInv = Math.max(worstInv, Math.hypot(re[i] - xRe[i], im[i] - xIm[i]));
    }
  }
  push("Radix-2 FFT matches direct DFT matrix", worstDft < 1e-9, `max err ${worstDft.toExponential(2)}`);
  push("Radix-2 IFFT reconstructs input", worstInv < 1e-11, `max err ${worstInv.toExponential(2)}`);

  // 3. STFT/ISTFT perfect reconstruction (alpha=0, beta=0)
  const testSig = new Float64Array(4096);
  for (let i = 0; i < testSig.length; i++) testSig[i] = rng.normal() * 0.2;
  const pr = await enhanceAudio(testSig, 16000, { alpha: 0, beta: 0, buildSpectrogram: false });
  let prErr = 0;
  for (let i = 0; i < testSig.length; i++) prErr = Math.max(prErr, Math.abs(pr.enhanced[i] - testSig[i]));
  push("STFT/ISTFT reproduces signal (alpha=0, beta=0)", prErr < 1e-8, `max err ${prErr.toExponential(2)}`);

  // 4. WAV 8/16/24/32-bit roundtrip
  let wavMaxErr = 0;
  let wavOk = true;
  for (const bits of [8, 16, 24, 32]) {
    const x = new Float64Array(1000);
    for (let i = 0; i < x.length; i++) x[i] = (rng.uniform() * 2 - 1) * 0.95;
    const dec = decodeWav(encodeWav(x, 22050, bits));
    const tol = Math.pow(2, 1 - bits) + 1e-12;
    let err = 0;
    for (let i = 0; i < x.length; i++) err = Math.max(err, Math.abs(dec.samples[i] - x[i]));
    wavMaxErr = Math.max(wavMaxErr, err);
    if (dec.sampleRate !== 22050 || dec.samples.length !== x.length || err > tol) wavOk = false;
  }
  push("WAV 8/16/24/32-bit roundtrip", wavOk, `max err ${wavMaxErr.toExponential(2)}`);

  // 5. Edge cases (silent, empty)
  const emptyRes = await enhanceAudio(new Float64Array(0), 16000, { buildSpectrogram: false });
  const silentRes = await enhanceAudio(new Float64Array(4000), 16000, { buildSpectrogram: false });
  let silentMax = 0;
  for (let i = 0; i < silentRes.enhanced.length; i++) silentMax = Math.max(silentMax, Math.abs(silentRes.enhanced[i]));
  push("Empty & silent input handled cleanly", emptyRes.enhanced.length === 0 && silentMax < 1e-12);

  // 6. Metrics sanity
  const sig = new Float64Array(16000);
  const halfSig = new Float64Array(16000);
  for (let i = 0; i < sig.length; i++) {
    sig[i] = rng.normal() * 0.1;
    halfSig[i] = sig[i] * 0.5;
  }
  const halfSnr = computeSnr(sig, halfSig);
  const selfLsd = computeLogSpectralDistance(sig, sig, 16000);
  push("SNR & LSD metrics sanity check", Math.abs(halfSnr - 6.0206) < 0.01 && selfLsd < 1e-9,
    `halfSNR=${halfSnr.toFixed(2)} dB, selfLSD=${selfLsd.toExponential(1)}`);

  return checks;
}
