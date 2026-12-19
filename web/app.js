import {
  BENCHMARK_SNRS,
  LISTENING_CASES,
  SCENARIOS,
  decodeWav,
  encodeWav,
  enhanceAudio,
  evaluateMetrics,
  makeNoise,
  mixAtSnr,
  runBenchmarkSuite,
  runSelfChecks,
} from "./dsp.js";

const els = {
  tabBtns: document.querySelectorAll(".tab-btn"),
  tabPanels: {
    studio: document.getElementById("tab-studio"),
    benchmark: document.getElementById("tab-benchmark"),
    listening: document.getElementById("tab-listening"),
    verify: document.getElementById("tab-verify"),
  },
  noisyFileInput: document.getElementById("noisyFileInput"),
  cleanFileInput: document.getElementById("cleanFileInput"),
  noisyDropzone: document.getElementById("noisyDropzone"),
  cleanDropzone: document.getElementById("cleanDropzone"),
  noisyFileName: document.getElementById("noisyFileName"),
  cleanFileName: document.getElementById("cleanFileName"),
  demoRainBtn: document.getElementById("demoRainBtn"),
  demoTrafficBtn: document.getElementById("demoTrafficBtn"),
  recordBtn: document.getElementById("recordBtn"),
  synthScenarioSelect: document.getElementById("synthScenarioSelect"),
  synthSnrSelect: document.getElementById("synthSnrSelect"),
  synthMixBtn: document.getElementById("synthMixBtn"),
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
  metricLsd: document.getElementById("metricLsd"),
  metricLsdSub: document.getElementById("metricLsdSub"),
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
  runBenchmarkBtn: document.getElementById("runBenchmarkBtn"),
  exportCsvBtn: document.getElementById("exportCsvBtn"),
  benchmarkStatus: document.getElementById("benchmarkStatus"),
  benchmarkSummary: document.getElementById("benchmarkSummary"),
  benchmarkBody: document.getElementById("benchmarkBody"),
  prepareListeningBtn: document.getElementById("prepareListeningBtn"),
  revealListeningBtn: document.getElementById("revealListeningBtn"),
  listeningStatus: document.getElementById("listeningStatus"),
  listeningPairs: document.getElementById("listeningPairs"),
  listeningSummary: document.getElementById("listeningSummary"),
  runVerifyBtn: document.getElementById("runVerifyBtn"),
  verifySummary: document.getElementById("verifySummary"),
  verifyResults: document.getElementById("verifyResults"),
};

const state = {
  noisy: null,
  clean: null,
  enhanced: null,
  noisyUrl: null,
  enhancedUrl: null,
  recording: false,
  recCleanup: null,
  benchmarkRows: [],
  listeningPairs: [],
  listeningUrls: [],
};

// Tab switching
els.tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    els.tabBtns.forEach((b) => {
      const active = b.dataset.tab === target;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", String(active));
    });
    Object.entries(els.tabPanels).forEach(([key, panel]) => {
      panel.classList.toggle("active", key === target);
    });
  });
});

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

function resetMetrics() {
  [els.metricSnr, els.metricSegSnr, els.metricLsd].forEach((el) => {
    el.textContent = "\u2014";
    el.classList.remove("positive");
  });
  els.metricSnrSub.textContent = "Supply clean reference for SNR";
  els.metricSegSnrSub.textContent = "20ms active frames [-10, 35] dB";
  els.metricLsdSub.textContent = "Lower dB = less spectral distortion";
  els.metricRmse.textContent = "\u2014";
  els.metricRmseSub.textContent = "Lower error indicates closer match";
  els.metricSpeed.textContent = "\u2014";
  els.metricSpeedSub.textContent = "Real-time factor & FFT size";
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

  els.metricLsd.textContent = `${m.lsdAfter.toFixed(2)} dB`;
  if (m.lsdAfter < m.lsdBefore) els.metricLsd.classList.add("positive");
  els.metricLsdSub.textContent = `Before: ${m.lsdBefore.toFixed(2)} dB (\u0394 ${m.lsdDelta.toFixed(2)} dB)`;

  els.metricRmse.textContent = m.rmseAfter.toFixed(6);
  els.metricRmseSub.textContent = `Before: ${m.rmseBefore.toFixed(6)}`;
}

async function runEnhancement() {
  if (!state.noisy) return;
  els.enhanceBtn.disabled = true;
  els.demoRainBtn.disabled = true;
  els.demoTrafficBtn.disabled = true;
  els.synthMixBtn.disabled = true;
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
    els.enhancedMeta.textContent = `${state.noisy.sampleRate} Hz \u2022 ${result.durationSec.toFixed(2)} s \u2022 \u03b1=${alpha.toFixed(1)}, \u03b2=${beta.toFixed(3)}`;
    els.metricSpeed.textContent = `${result.elapsedSec.toFixed(3)} s`;
    els.metricSpeedSub.textContent = `RTF: ${rtf.toFixed(3)}x \u2022 NFFT: ${result.nfft}`;

    drawWaveform(els.enhancedWaveCanvas, savedDecoded.samples, "#34d399");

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
    els.synthMixBtn.disabled = false;
  }
}

async function ensureCleanReference() {
  if (state.clean) return state.clean;
  const resp = await fetch("./clean_reference.wav");
  if (!resp.ok) {
    throw new Error("Upload a Clean Reference WAV or serve via HTTP/GitHub Pages.");
  }
  const buf = await resp.arrayBuffer();
  loadCleanBuffer(buf, "clean_reference.wav");
  return state.clean;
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

async function runSyntheticMix() {
  try {
    setStatus("Generating synthetic noisy mix...", 0.1);
    const clean = await ensureCleanReference();
    const scenario = els.synthScenarioSelect.value;
    const targetSnr = parseFloat(els.synthSnrSelect.value);
    const noise = makeNoise(scenario, clean.samples.length, clean.sampleRate);
    const mixed = mixAtSnr(clean.samples, noise, targetSnr);
    const wavBuf = encodeWav(mixed, clean.sampleRate);
    loadNoisyBuffer(wavBuf, `noisy_${scenario}_snr${targetSnr}.wav`);
    await runEnhancement();
  } catch (err) {
    setStatus(`Synthetic mix error: ${err.message}`, 0);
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
      els.cleanFileName.textContent = "Optional \u2014 cleared for live mic recording";
      loadNoisyBuffer(encodeWav(merged, sr), "mic_recording.wav");
    };
  } catch (err) {
    setStatus(`Microphone error: ${err.message}`, 0);
  }
}

// Benchmark tab
async function handleRunBenchmark() {
  els.runBenchmarkBtn.disabled = true;
  els.exportCsvBtn.disabled = true;
  els.benchmarkSummary.innerHTML = "";
  els.benchmarkBody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;">Running 16-case benchmark...</td></tr>`;

  try {
    const clean = await ensureCleanReference();
    const alpha = parseFloat(els.alphaRange.value);
    const beta = parseFloat(els.betaRange.value);
    const rows = [];
    els.benchmarkBody.innerHTML = "";

    const allRows = await runBenchmarkSuite(clean.samples, clean.sampleRate, {
      alpha,
      beta,
      scenarios: SCENARIOS,
      snrs: BENCHMARK_SNRS,
      onRow: (r, done, total) => {
        rows.push(r);
        els.benchmarkStatus.textContent = `Running case ${done}/${total}: ${r.scenario} @ ${r.targetSnrDb} dB (\u03b1=${alpha.toFixed(1)}, \u03b2=${beta.toFixed(3)})`;
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td>${r.scenario}</td>
          <td>${r.snrBeforeDb.toFixed(2)}</td>
          <td>${r.snrAfterDb.toFixed(2)}</td>
          <td class="${r.snrImprovementDb > 0 ? "val-pos" : ""}">${r.snrImprovementDb >= 0 ? "+" : ""}${r.snrImprovementDb.toFixed(2)}</td>
          <td>${r.segBeforeDb.toFixed(2)}</td>
          <td>${r.segAfterDb.toFixed(2)}</td>
          <td class="${r.segImprovementDb > 0 ? "val-pos" : ""}">${r.segImprovementDb >= 0 ? "+" : ""}${r.segImprovementDb.toFixed(2)}</td>
          <td>${r.lsdBeforeDb.toFixed(2)}</td>
          <td>${r.lsdAfterDb.toFixed(2)}</td>
          <td>${r.rtf.toFixed(4)}</td>
        `;
        els.benchmarkBody.appendChild(tr);
      },
    });

    state.benchmarkRows = allRows;
    const meanSnr = allRows.reduce((s, r) => s + r.snrImprovementDb, 0) / allRows.length;
    const meanSeg = allRows.reduce((s, r) => s + r.segImprovementDb, 0) / allRows.length;
    const meanRtf = allRows.reduce((s, r) => s + r.rtf, 0) / allRows.length;
    els.benchmarkSummary.innerHTML = `
      <span class="summary-chip">Cases: ${allRows.length}</span>
      <span class="summary-chip">Mean &Delta;SNR: ${meanSnr >= 0 ? "+" : ""}${meanSnr.toFixed(2)} dB</span>
      <span class="summary-chip">Mean &Delta;SegSNR: ${meanSeg >= 0 ? "+" : ""}${meanSeg.toFixed(2)} dB</span>
      <span class="summary-chip">Mean RTF: ${meanRtf.toFixed(4)}x</span>
    `;
    els.benchmarkStatus.textContent = `Benchmark complete (${allRows.length} cases, \u03b1=${alpha.toFixed(1)}, \u03b2=${beta.toFixed(3)}).`;
    els.exportCsvBtn.disabled = false;
  } catch (err) {
    els.benchmarkStatus.textContent = `Benchmark error: ${err.message}`;
  } finally {
    els.runBenchmarkBtn.disabled = false;
  }
}

function handleExportCsv() {
  if (!state.benchmarkRows.length) return;
  const headers = [
    "scenario", "target_snr_db", "snr_before_db", "snr_after_db", "snr_improvement_db",
    "segsnr_before_db", "segsnr_after_db", "segsnr_improvement_db",
    "lsd_before_db", "lsd_after_db", "rmse_before", "rmse_after", "dsp_time_s", "realtime_factor",
  ];
  const lines = [headers.join(",")];
  for (const r of state.benchmarkRows) {
    lines.push([
      r.scenario, r.targetSnrDb.toFixed(6), r.snrBeforeDb.toFixed(6), r.snrAfterDb.toFixed(6),
      r.snrImprovementDb.toFixed(6), r.segBeforeDb.toFixed(6), r.segAfterDb.toFixed(6),
      r.segImprovementDb.toFixed(6), r.lsdBeforeDb.toFixed(6), r.lsdAfterDb.toFixed(6),
      r.rmseBefore.toFixed(6), r.rmseAfter.toFixed(6), r.dspTimeS.toFixed(6), r.rtf.toFixed(6),
    ].join(","));
  }
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "benchmark_results.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Blinded listening test tab
async function handlePrepareListening() {
  els.prepareListeningBtn.disabled = true;
  els.revealListeningBtn.disabled = true;
  els.listeningSummary.innerHTML = "";
  els.listeningPairs.innerHTML = "";
  state.listeningUrls.forEach((u) => URL.revokeObjectURL(u));
  state.listeningUrls = [];
  state.listeningPairs = [];

  try {
    const clean = await ensureCleanReference();
    const alpha = parseFloat(els.alphaRange.value);
    const beta = parseFloat(els.betaRange.value);

    for (let i = 0; i < LISTENING_CASES.length; i++) {
      const c = LISTENING_CASES[i];
      els.listeningStatus.textContent = `Preparing pair ${i + 1}/${LISTENING_CASES.length}: ${c.label}...`;
      const noise = makeNoise(c.scenario, clean.samples.length, clean.sampleRate);
      const noisy = mixAtSnr(clean.samples, noise, c.snrDb);
      const res = await enhanceAudio(noisy, clean.sampleRate, {
        alpha,
        beta,
        buildSpectrogram: false,
      });

      const swap = Math.random() < 0.5;
      const aSamples = swap ? res.enhanced : noisy;
      const bSamples = swap ? noisy : res.enhanced;
      const aRole = swap ? "enhanced" : "noisy";
      const bRole = swap ? "noisy" : "enhanced";

      const urlA = URL.createObjectURL(new Blob([encodeWav(aSamples, clean.sampleRate)], { type: "audio/wav" }));
      const urlB = URL.createObjectURL(new Blob([encodeWav(bSamples, clean.sampleRate)], { type: "audio/wav" }));
      state.listeningUrls.push(urlA, urlB);

      const pair = {
        id: `pair_${String(i + 1).padStart(2, "0")}`,
        label: c.label,
        aRole,
        bRole,
      };
      state.listeningPairs.push(pair);

      const card = document.createElement("article");
      card.className = "listening-card";
      card.innerHTML = `
        <div class="panel-header">
          <h3>Pair ${i + 1}: ${c.label}</h3>
          <span class="tag" id="reveal-${pair.id}">Blinded</span>
        </div>
        <div class="ab-row">
          <span class="muted">Clip A</span>
          <audio controls src="${urlA}"></audio>
        </div>
        <div class="ab-row">
          <span class="muted">Clip B</span>
          <audio controls src="${urlB}"></audio>
        </div>
        <div class="rating-row">
          <label>A Clarity (1-5)
            <select data-pair="${pair.id}" data-field="aClarity">
              <option value="1">1</option><option value="2">2</option><option value="3" selected>3</option><option value="4">4</option><option value="5">5</option>
            </select>
          </label>
          <label>A Noise Free (1-5)
            <select data-pair="${pair.id}" data-field="aNoise">
              <option value="1">1</option><option value="2">2</option><option value="3" selected>3</option><option value="4">4</option><option value="5">5</option>
            </select>
          </label>
          <label>B Clarity (1-5)
            <select data-pair="${pair.id}" data-field="bClarity">
              <option value="1">1</option><option value="2">2</option><option value="3" selected>3</option><option value="4">4</option><option value="5">5</option>
            </select>
          </label>
          <label>B Noise Free (1-5)
            <select data-pair="${pair.id}" data-field="bNoise">
              <option value="1">1</option><option value="2">2</option><option value="3" selected>3</option><option value="4">4</option><option value="5">5</option>
            </select>
          </label>
        </div>
        <label class="muted">Preference:
          <select data-pair="${pair.id}" data-field="pref" style="width:100%;margin-top:0.25rem;">
            <option value="A">Prefer Clip A</option>
            <option value="B">Prefer Clip B</option>
            <option value="Tie">Tie / Equal</option>
          </select>
        </label>
      `;
      els.listeningPairs.appendChild(card);
    }

    els.listeningStatus.textContent = "Blinded pairs ready! Listen, score each pair, then click \"Calculate & Reveal Results\".";
    els.revealListeningBtn.disabled = false;
  } catch (err) {
    els.listeningStatus.textContent = `Listening test error: ${err.message}`;
  } finally {
    els.prepareListeningBtn.disabled = false;
  }
}

function handleRevealListening() {
  if (!state.listeningPairs.length) return;
  const scores = {
    noisy: { clarity: [], noise: [] },
    enhanced: { clarity: [], noise: [] },
  };
  const prefCounts = { noisy: 0, enhanced: 0, tie: 0 };

  for (const p of state.listeningPairs) {
    const val = (field) => parseFloat(document.querySelector(`[data-pair="${p.id}"][data-field="${field}"]`).value);
    const pref = document.querySelector(`[data-pair="${p.id}"][data-field="pref"]`).value;

    scores[p.aRole].clarity.push(val("aClarity"));
    scores[p.aRole].noise.push(val("aNoise"));
    scores[p.bRole].clarity.push(val("bClarity"));
    scores[p.bRole].noise.push(val("bNoise"));

    if (pref === "A") prefCounts[p.aRole]++;
    else if (pref === "B") prefCounts[p.bRole]++;
    else prefCounts.tie++;

    const tag = document.getElementById(`reveal-${p.id}`);
    if (tag) tag.textContent = `A=${p.aRole} | B=${p.bRole}`;
  }

  const avg = (arr) => arr.reduce((a, b) => a + b, 0) / arr.length;
  const decided = prefCounts.enhanced + prefCounts.noisy;
  const winPct = decided ? ((100 * prefCounts.enhanced) / decided).toFixed(1) : "N/A";

  els.listeningSummary.innerHTML = `
    <div class="table-wrap">
      <table class="data-table">
        <thead>
          <tr><th>System</th><th>Mean Clarity (1-5)</th><th>Mean Noise Free (1-5)</th><th>Preferred</th></tr>
        </thead>
        <tbody>
          <tr>
            <td>Noisy Input</td>
            <td>${avg(scores.noisy.clarity).toFixed(2)}</td>
            <td>${avg(scores.noisy.noise).toFixed(2)}</td>
            <td>${prefCounts.noisy}</td>
          </tr>
          <tr>
            <td>Enhanced Output</td>
            <td class="val-pos">${avg(scores.enhanced.clarity).toFixed(2)}</td>
            <td class="val-pos">${avg(scores.enhanced.noise).toFixed(2)}</td>
            <td class="val-pos">${prefCounts.enhanced} (${winPct}% of decided, ${prefCounts.tie} ties)</td>
          </tr>
        </tbody>
      </table>
    </div>
  `;
}

// Verify self-checks tab
async function handleRunVerify() {
  els.runVerifyBtn.disabled = true;
  els.verifySummary.textContent = "Running DSP & WAV self-checks...";
  els.verifyResults.innerHTML = "";
  try {
    const checks = await runSelfChecks();
    const passed = checks.filter((c) => c.ok).length;
    els.verifySummary.textContent = `Summary: ${passed}/${checks.length} checks passed.`;
    for (const c of checks) {
      const div = document.createElement("div");
      div.className = "verify-item";
      div.innerHTML = `
        <span><strong>${c.name}</strong>${c.detail ? ` <span class="muted">(${c.detail})</span>` : ""}</span>
        <span class="status-pill ${c.ok ? "status-pass" : "status-fail"}">${c.ok ? "PASS" : "FAIL"}</span>
      `;
      els.verifyResults.appendChild(div);
    }
  } catch (err) {
    els.verifySummary.textContent = `Verification error: ${err.message}`;
  } finally {
    els.runVerifyBtn.disabled = false;
  }
}

function wireDropzone(dropzone, input, onFile) {
  input.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      onFile(await file.arrayBuffer(), file.name);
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
      onFile(await file.arrayBuffer(), file.name);
    } catch (err) {
      setStatus(`File error (${file.name}): ${err.message}`, 0);
    }
  });
}

els.alphaRange.addEventListener("input", () => {
  els.alphaValue.textContent = parseFloat(els.alphaRange.value).toFixed(1);
});

els.betaRange.addEventListener("input", () => {
  els.betaValue.textContent = parseFloat(els.betaRange.value).toFixed(3);
});

els.enhanceBtn.addEventListener("click", runEnhancement);
els.demoRainBtn.addEventListener("click", () => loadDemo("noisy_rain.wav", "clean_reference.wav"));
els.demoTrafficBtn.addEventListener("click", () => loadDemo("noisy_traffic.wav", "clean_reference_traffic.wav"));
els.synthMixBtn.addEventListener("click", runSyntheticMix);
els.recordBtn.addEventListener("click", toggleMicRecording);
els.runBenchmarkBtn.addEventListener("click", handleRunBenchmark);
els.exportCsvBtn.addEventListener("click", handleExportCsv);
els.prepareListeningBtn.addEventListener("click", handlePrepareListening);
els.revealListeningBtn.addEventListener("click", handleRevealListening);
els.runVerifyBtn.addEventListener("click", handleRunVerify);

wireDropzone(els.noisyDropzone, els.noisyFileInput, loadNoisyBuffer);
wireDropzone(els.cleanDropzone, els.cleanFileInput, loadCleanBuffer);

clearCanvas(els.noisyWaveCanvas, "Load a noisy WAV file");
clearCanvas(els.noisySpecCanvas, "Spectrogram renders on enhancement");
clearCanvas(els.enhancedWaveCanvas, "Enhanced waveform will appear here");
clearCanvas(els.enhancedSpecCanvas, "Enhanced spectrogram will appear here");
