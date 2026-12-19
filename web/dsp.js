/**
 * Pure JavaScript Custom DSP Engine for Single-Channel Adaptive Speech Enhancement.
 * Implements PCM WAV I/O, Radix-2 Cooley-Tukey FFT/IFFT, STFT/ISTFT (WOLA),
 * block-adaptive noise floor tracking, spectro-temporal spectral subtraction,
 * and objective speech enhancement metrics (SNR, Segmental SNR, RMSE).
 *
 * Zero external audio or speech-enhancement libraries used.
 */

export const FRAME_MS = 25;
export const HOP_MS = 10;
export const DEFAULT_ALPHA = 2.5;
export const DEFAULT_BETA = 0.02;
export const BLOCK_SIZE = 128;

/**
 * Decode an uncompressed PCM WAV ArrayBuffer (8, 16, 24, or 32-bit, mono or multichannel)
 * into mono Float64Array samples normalized to [-1, 1] and sampleRate in Hz.
 */
export function decodeWav(arrayBuffer) {
  const view = new DataView(arrayBuffer);
  if (arrayBuffer.byteLength < 44) {
    throw new Error("File is too small to be a valid WAV file.");
  }

  const riff = readAscii(view, 0, 4);
  const wave = readAscii(view, 8, 4);
  if (riff !== "RIFF" || wave !== "WAVE") {
    throw new Error("Expected a RIFF/WAVE file.");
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
    throw new Error("Only uncompressed PCM or IEEE-float WAV files are supported.");
  }
  if (audioFormat === 1 && ![8, 16, 24, 32].includes(bitsPerSample)) {
    throw new Error("Supported PCM bit depths are 8, 16, 24, and 32 bits.");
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
    throw new Error("WAV file contains no audio frames.");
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

/**
 * Encode mono Float64Array samples into a 16-bit PCM WAV ArrayBuffer.
 */
export function encodeWav(samples, sampleRate) {
  const count = samples.length;
  const dataSize = count * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, dataSize, true);

  let pos = 44;
  for (let i = 0; i < count; i++) {
    const clamped = Math.max(-1.0, Math.min(1.0, samples[i]));
    const pcm = Math.max(-32768, Math.min(32767, Math.round(clamped * 32768.0)));
    view.setInt16(pos, pcm, true);
    pos += 2;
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
    throw new Error(`FFT length must be a power of 2, got ${n}`);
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

/**
 * In-place Radix-2 Cooley-Tukey FFT/IFFT on real/imag Float64Arrays of length N.
 */
export function fftInPlace(re, im, plan, inverse = false) {
  const { n, order, stages } = plan;

  // Bit-reversal copy using scratch buffers stored on plan or local arrays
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

/**
 * Adaptive noise profile estimation across quiet frames in each block.
 */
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

  const threshold = quickSelectPercentile(power, 15);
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

/**
 * Run adaptive speech enhancement and return enhanced samples plus spectrogram summaries.
 */
export async function enhanceAudio(
  audio,
  sampleRate,
  { alpha = DEFAULT_ALPHA, beta = DEFAULT_BETA, onProgress = null } = {}
) {
  const tStart = performance.now();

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

  const nFrames = Math.ceil(audio.length / hop) + 1;
  const output = new Float64Array(totalPadded);
  const weights = new Float64Array(totalPadded);

  // Downsampled spectrogram data for visualization (time x bins)
  const specColsTarget = Math.min(nFrames, 240);
  const specBinsTarget = Math.min(nBins, 128);
  const noisySpecVis = new Float32Array(specColsTarget * specBinsTarget).fill(-120);
  const enhSpecVis = new Float32Array(specColsTarget * specBinsTarget).fill(-120);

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

      // Record downsampled spectrogram pixel column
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
          if (noisyDb > noisySpecVis[idx]) {
            noisySpecVis[idx] = noisyDb;
          }
          if (enhDb > enhSpecVis[idx]) {
            enhSpecVis[idx] = enhDb;
          }
        }
      }

      // Reconstruct Hermitian symmetry for real IFFT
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
      // Yield to browser event loop between blocks so UI stays responsive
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
    spectrogram: {
      cols: specColsTarget,
      bins: specBinsTarget,
      noisy: noisySpecVis,
      enhanced: enhSpecVis,
    },
  };
}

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

export function computeSegmentalSnr(reference, signal, sampleRate) {
  const len = Math.min(reference.length, signal.length);
  const frameLen = Math.max(2, Math.round((sampleRate * FRAME_MS) / 1000));
  const hop = Math.max(1, Math.round((sampleRate * HOP_MS) / 1000));
  if (len < frameLen) return computeSnr(reference, signal);

  const nFrames = Math.floor((len - frameLen) / hop) + 1;
  const refPower = new Float64Array(nFrames);
  const errPower = new Float64Array(nFrames);
  let peak = 0;

  for (let f = 0; f < nFrames; f++) {
    const start = f * hop;
    let rp = 0;
    let ep = 0;
    for (let i = 0; i < frameLen; i++) {
      const r = reference[start + i];
      const d = r - signal[start + i];
      rp += r * r;
      ep += d * d;
    }
    refPower[f] = rp;
    errPower[f] = ep;
    if (rp > peak) peak = rp;
  }

  if (peak <= 1e-20) return NaN;
  const activeThresh = peak * Math.pow(10, -3.5);
  let sumSnr = 0;
  let count = 0;

  for (let f = 0; f < nFrames; f++) {
    if (refPower[f] > activeThresh) {
      const frameSnr = 10 * Math.log10((refPower[f] + 1e-12) / (errPower[f] + 1e-12));
      sumSnr += Math.max(-10.0, Math.min(35.0, frameSnr));
      count++;
    }
  }

  return count > 0 ? sumSnr / count : computeSnr(reference, signal);
}

export function evaluateMetrics(clean, noisy, enhanced, sampleRate) {
  const snrBefore = computeSnr(clean, noisy);
  const snrAfter = computeSnr(clean, enhanced);
  const segBefore = computeSegmentalSnr(clean, noisy, sampleRate);
  const segAfter = computeSegmentalSnr(clean, enhanced, sampleRate);
  const rmseBefore = computeRmse(clean, noisy);
  const rmseAfter = computeRmse(clean, enhanced);

  return {
    snrBefore,
    snrAfter,
    snrDelta: snrAfter - snrBefore,
    segBefore,
    segAfter,
    segDelta: segAfter - segBefore,
    rmseBefore,
    rmseAfter,
  };
}
