import {
  decodeWav,
  encodeWav,
  enhanceAudio,
  evaluateMetrics,
} from "./dsp.js";

const els = {
  noisyFileInput: document.getElementById("noisyFileInput"),
  cleanFileInput: document.getElementById("cleanFileInput"),
  noisyDropzone: document.getElementById("noisyDropzone"),
  cleanDropzone: document.getElementById("cleanDropzone"),
  noisyFileName: document.getElementById("noisyFileName"),
  cleanFileName: document.getElementById("cleanFileName"),
  demoRainBtn: document.getElementById("demoRainBtn"),
  demoTrafficBtn: document.getElementById("demoTrafficBtn"),
  recordBtn: document.getElementById("recordBtn"),
  alphaRange: document.getElementById("alphaRange"),
  betaRange: document.getElementById("betaRange"),
  alphaValue: document.getElementById("alphaValue"),
  betaValue: document.getElementById("betaValue"),
  enhanceBtn: document.getElementById("enhanceBtn"),
  downloadBtn: document.getElementById("downloadBtn"),
  statusText: document.getElementById("statusText"),
  progressFill: document.getElementById("progressFill"),
  metricSnr: document.getElementById("metricSnr"),
  metricSnrSub: document.getElementById("metricSnrSub"),
  metricSegSnr: document.getElementById("metricSegSnr"),
  metricSegSnrSub: document.getElementById("metricSegSnrSub"),
  metricRmse: document.getElementById("metricRmse"),
  metricRmseSub: document.getElementById("metricRmseSub"),
  metricSpeed: document.getElementById("metricSpeed"),
  metricSpeedSub: document.getElementById("metricSpeedSub"),
  noisyMeta: document.getElementById("noisyMeta"),
  enhancedMeta: document.getElementById("enhancedMeta"),
  noisyPlayer: document.getElementById("noisyPlayer"),
  enhancedPlayer: document.getElementById("enhancedPlayer"),
  noisyWaveCanvas: document.getElementById("noisyWaveCanvas"),
  enhancedWaveCanvas: document.getElementById("enhancedWaveCanvas"),
  noisySpecCanvas: document.getElementById("noisySpecCanvas"),
  enhancedSpecCanvas: document.getElementById("enhancedSpecCanvas"),
};

const state = {
  noisy: null, // { samples, sampleRate, label }
  clean: null, // { samples, sampleRate, label }
  enhanced: null, // { samples, sampleRate }
  noisyUrl: null,
  enhancedUrl: null,
  recording: false,
  recCleanup: null,
};

function setStatus(message, progress = null) {
  els.statusText.textContent = message;
  if (progress !== null) {
    els.progressFill.style.width = `${Math.round(progress * 100)}%`;
  }
}

function revokeUrl(key) {
  if (state[key]) {
    URL.revokeObjectURL(state[key]);
    state[key] = null;
  }
}

function drawWaveform(canvas, samples, strokeColor) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);

  // Subtle center line
  ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.stroke();

  if (!samples || samples.length === 0) return;

  const step = Math.max(1, Math.floor(samples.length / width));
  const mid = height / 2;
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1.25;
  ctx.beginPath();

  for (let x = 0; x < width; x++) {
    const start = Math.floor((x / width) * samples.length);
    const end = Math.min(samples.length, start + step);
    let min = 1;
    let max = -1;
    for (let i = start; i < end; i++) {
      const v = samples[i];
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const yMin = mid - max * (mid - 6);
    const yMax = mid - min * (mid - 6);
    ctx.moveTo(x + 0.5, yMin);
    ctx.lineTo(x + 0.5, Math.max(yMin + 1, yMax));
  }
  ctx.stroke();
}

function clearCanvas(canvas, placeholder = "") {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (placeholder) {
    ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(placeholder, canvas.width / 2, canvas.height / 2 + 4);
  }
}

function dbToColor(norm) {
  // Smooth acoustic heatmap: deep navy -> cyan -> emerald -> bright yellow
  const t = Math.max(0, Math.min(1, norm));
  let r = 0;
  let g = 0;
  let b = 0;
  if (t < 0.35) {
    const u = t / 0.35;
    r = Math.round(6 + 10 * u);
    g = Math.round(12 + 50 * u);
    b = Math.round(28 + 115 * u);
  } else if (t < 0.7) {
    const u = (t - 0.35) / 0.35;
    r = Math.round(16 + 24 * u);
    g = Math.round(62 + 145 * u);
    b = Math.round(143 + 45 * u);
  } else {
    const u = (t - 0.7) / 0.3;
    r = Math.round(40 + 210 * u);
    g = Math.round(207 + 40 * u);
    b = Math.round(188 - 110 * u);
  }
  return [r, g, b];
}

function drawSpectrogram(canvas, specData, cols, bins, minDb, maxDb) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  const img = ctx.createImageData(width, height);
  const data = img.data;
  const span = Math.max(1e-6, maxDb - minDb);

  for (let y = 0; y < height; y++) {
    const bin = Math.min(bins - 1, Math.floor(((height - 1 - y) / height) * bins));
    for (let x = 0; x < width; x++) {
      const col = Math.min(cols - 1, Math.floor((x / width) * cols));
      const db = specData[col * bins + bin];
      const [r, g, b] = dbToColor((db - minDb) / span);
      const px = (y * width + x) * 4;
      data[px] = r;
      data[px + 1] = g;
      data[px + 2] = b;
      data[px + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

function resetEnhancedOutput() {
  revokeUrl("enhancedUrl");
  state.enhanced = null;
  els.enhancedPlayer.removeAttribute("src");
  els.enhancedPlayer.load();
  els.enhancedMeta.textContent = "Run enhancement to preview";
  els.downloadBtn.classList.add("disabled");
  els.downloadBtn.setAttribute("aria-disabled", "true");
  els.downloadBtn.removeAttribute("href");
  clearCanvas(els.enhancedWaveCanvas, "Enhanced waveform will appear here");
  clearCanvas(els.enhancedSpecCanvas, "Enhanced spectrogram will appear here");
  resetMetrics();
}

function resetMetrics() {
  els.metricSnr.textContent = "\u2014";
  els.metricSnr.classList.remove("positive");
  els.metricSnrSub.textContent = "Supply clean reference for SNR";
  els.metricSegSnr.textContent = "\u2014";
  els.metricSegSnr.classList.remove("positive");
  els.metricSegSnrSub.textContent = "Active speech frames [-10, 35] dB";
  els.metricRmse.textContent = "\u2014";
  els.metricRmseSub.textContent = "Lower error indicates closer match";
  els.metricSpeed.textContent = "\u2014";
  els.metricSpeedSub.textContent = "Real-time factor & FFT size";
}

function loadNoisyBuffer(arrayBuffer, label) {
  const decoded = decodeWav(arrayBuffer);
  state.noisy = { ...decoded, label };
  els.noisyFileName.textContent = `${label} (${decoded.sampleRate} Hz, ${decoded.bitsPerSample}-bit)`;

  revokeUrl("noisyUrl");
  const blob = new Blob([encodeWav(decoded.samples, decoded.sampleRate)], { type: "audio/wav" });
  state.noisyUrl = URL.createObjectURL(blob);
  els.noisyPlayer.src = state.noisyUrl;

  const duration = decoded.samples.length / decoded.sampleRate;
  els.noisyMeta.textContent = `${decoded.sampleRate} Hz \u2022 ${duration.toFixed(2)} s \u2022 ${decoded.channels}ch\u2192mono`;
  drawWaveform(els.noisyWaveCanvas, decoded.samples, "#22d3ee");
  clearCanvas(els.noisySpecCanvas, "Spectrogram renders on enhancement");

  els.enhanceBtn.disabled = false;
  resetEnhancedOutput();
  setStatus(`Loaded "${label}". Click "Enhance Speech" to process.`, 0);
}

function loadCleanBuffer(arrayBuffer, label) {
  const decoded = decodeWav(arrayBuffer);
  state.clean = { ...decoded, label };
  els.cleanFileName.textContent = `${label} (${decoded.sampleRate} Hz)`;
  if (state.enhanced && state.noisy) {
    renderMetricsFromCurrent();
  }
}

function renderMetricsFromCurrent() {
  if (!state.clean || !state.noisy || !state.enhanced) return;
  if (state.clean.sampleRate !== state.noisy.sampleRate) {
    els.metricSnrSub.textContent = "Sample rate mismatch with clean reference";
    return;
  }

  const m = evaluateMetrics(
    state.clean.samples,
    state.noisy.samples,
    state.enhanced.samples,
    state.noisy.sampleRate
  );

  els.metricSnr.textContent = `${m.snrDelta >= 0 ? "+" : ""}${m.snrDelta.toFixed(2)} dB`;
  if (m.snrDelta > 0) els.metricSnr.classList.add("positive");
  els.metricSnrSub.textContent = `${m.snrBefore.toFixed(2)} dB \u2192 ${m.snrAfter.toFixed(2)} dB`;

  els.metricSegSnr.textContent = `${m.segDelta >= 0 ? "+" : ""}${m.segDelta.toFixed(2)} dB`;
  if (m.segDelta > 0) els.metricSegSnr.classList.add("positive");
  els.metricSegSnrSub.textContent = `${m.segBefore.toFixed(2)} dB \u2192 ${m.segAfter.toFixed(2)} dB`;

  els.metricRmse.textContent = m.rmseAfter.toFixed(6);
  els.metricRmseSub.textContent = `Before: ${m.rmseBefore.toFixed(6)}`;
}

async function runEnhancement() {
  if (!state.noisy) return;
  els.enhanceBtn.disabled = true;
  els.demoRainBtn.disabled = true;
  els.demoTrafficBtn.disabled = true;
  setStatus("Running custom Radix-2 STFT & adaptive spectral subtraction...", 0.05);

  try {
    const alpha = parseFloat(els.alphaRange.value);
    const beta = parseFloat(els.betaRange.value);
    const result = await enhanceAudio(state.noisy.samples, state.noisy.sampleRate, {
      alpha,
      beta,
      onProgress: (p) => setStatus(`Enhancing speech... ${Math.round(p * 100)}%`, p),
    });

    const outWavBuffer = encodeWav(result.enhanced, state.noisy.sampleRate);
    // Decode quantized 16-bit output so metrics match saved WAV accurately (like main.py)
    const savedDecoded = decodeWav(outWavBuffer);
    state.enhanced = {
      samples: savedDecoded.samples,
      sampleRate: state.noisy.sampleRate,
    };

    revokeUrl("enhancedUrl");
    const blob = new Blob([outWavBuffer], { type: "audio/wav" });
    state.enhancedUrl = URL.createObjectURL(blob);
    els.enhancedPlayer.src = state.enhancedUrl;
    els.downloadBtn.href = state.enhancedUrl;
    els.downloadBtn.classList.remove("disabled");
    els.downloadBtn.setAttribute("aria-disabled", "false");

    const rtf = result.elapsedSec / result.durationSec;
    els.enhancedMeta.textContent = `${state.noisy.sampleRate} Hz \u2022 ${result.durationSec.toFixed(2)} s \u2022 \u03b1=${alpha.toFixed(1)}, \u03b2=${beta.toFixed(2)}`;
    els.metricSpeed.textContent = `${result.elapsedSec.toFixed(3)} s`;
    els.metricSpeedSub.textContent = `RTF: ${rtf.toFixed(3)}x \u2022 NFFT: ${result.nfft}`;

    drawWaveform(els.enhancedWaveCanvas, savedDecoded.samples, "#34d399");

    // Share identical dB color scale across both spectrograms for honest visual comparison
    const { cols, bins, noisy, enhanced } = result.spectrogram;
    let maxDb = -120;
    for (let i = 0; i < noisy.length; i++) {
      if (noisy[i] > maxDb) maxDb = noisy[i];
    }
    const minDb = maxDb - 65;
    drawSpectrogram(els.noisySpecCanvas, noisy, cols, bins, minDb, maxDb);
    drawSpectrogram(els.enhancedSpecCanvas, enhanced, cols, bins, minDb, maxDb);

    renderMetricsFromCurrent();
    setStatus(`Enhancement complete in ${result.elapsedSec.toFixed(3)} s.`, 1);
  } catch (err) {
    setStatus(`Error: ${err.message}`, 0);
  } finally {
    els.enhanceBtn.disabled = false;
    els.demoRainBtn.disabled = false;
    els.demoTrafficBtn.disabled = false;
  }
}

async function loadDemo(noisyFile, cleanFile) {
  try {
    setStatus(`Fetching ${noisyFile} from repository...`, 0.1);
    const [noisyResp, cleanResp] = await Promise.all([
      fetch(`./${noisyFile}`),
      fetch(`./${cleanFile}`),
    ]);
    if (!noisyResp.ok) {
      throw new Error(`Could not fetch ${noisyFile} (serve via HTTP or GitHub Pages).`);
    }
    const noisyBuf = await noisyResp.arrayBuffer();
    loadNoisyBuffer(noisyBuf, noisyFile);

    if (cleanResp.ok) {
      const cleanBuf = await cleanResp.arrayBuffer();
      loadCleanBuffer(cleanBuf, cleanFile);
    }
    await runEnhancement();
  } catch (err) {
    setStatus(`Demo load failed: ${err.message}`, 0);
  }
}

async function toggleMicRecording() {
  if (state.recording) {
    if (state.recCleanup) state.recCleanup();
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus("Microphone recording is not supported in this browser context.", 0);
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    const source = ctx.createMediaStreamSource(stream);
    const processor = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    let totalSamples = 0;

    processor.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      chunks.push(new Float32Array(input));
      totalSamples += input.length;
    };

    source.connect(processor);
    processor.connect(ctx.destination);

    state.recording = true;
    els.recordBtn.textContent = "Stop Recording";
    els.recordBtn.classList.add("recording");
    setStatus("Recording from microphone... Speak now and click Stop when finished.", 0);

    state.recCleanup = async () => {
      state.recording = false;
      els.recordBtn.textContent = "Record Mic";
      els.recordBtn.classList.remove("recording");
      processor.disconnect();
      source.disconnect();
      stream.getTracks().forEach((t) => t.stop());

      const merged = new Float64Array(totalSamples);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }

      const sr = ctx.sampleRate;
      await ctx.close();

      if (merged.length < sr * 0.1) {
        setStatus("Recording was too short. Please record at least 0.2 seconds.", 0);
        return;
      }

      state.clean = null;
      els.cleanFileName.textContent = "Optional — cleared for live mic recording";
      const wavBuf = encodeWav(merged, sr);
      loadNoisyBuffer(wavBuf, "mic_recording.wav");
    };
  } catch (err) {
    setStatus(`Microphone error: ${err.message}`, 0);
  }
}

function wireDropzone(dropzone, input, onFile) {
  input.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      onFile(buf, file.name);
    } catch (err) {
      setStatus(`File error (${file.name}): ${err.message}`, 0);
    }
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    });
  });

  dropzone.addEventListener("drop", async (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      onFile(buf, file.name);
    } catch (err) {
      setStatus(`File error (${file.name}): ${err.message}`, 0);
    }
  });
}

els.alphaRange.addEventListener("input", () => {
  els.alphaValue.textContent = parseFloat(els.alphaRange.value).toFixed(1);
});

els.betaRange.addEventListener("input", () => {
  els.betaValue.textContent = parseFloat(els.betaRange.value).toFixed(2);
});

els.enhanceBtn.addEventListener("click", runEnhancement);
els.demoRainBtn.addEventListener("click", () => loadDemo("noisy_rain.wav", "clean_reference.wav"));
els.demoTrafficBtn.addEventListener("click", () => loadDemo("noisy_traffic.wav", "clean_reference_traffic.wav"));
els.recordBtn.addEventListener("click", toggleMicRecording);

wireDropzone(els.noisyDropzone, els.noisyFileInput, loadNoisyBuffer);
wireDropzone(els.cleanDropzone, els.cleanFileInput, loadCleanBuffer);

clearCanvas(els.noisyWaveCanvas, "Load a noisy WAV file");
clearCanvas(els.noisySpecCanvas, "Spectrogram renders on enhancement");
clearCanvas(els.enhancedWaveCanvas, "Enhanced waveform will appear here");
clearCanvas(els.enhancedSpecCanvas, "Enhanced spectrogram will appear here");
