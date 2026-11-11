import * as ort from "./vendor/ort.wasm.min.mjs";
import { Navya, decodeTo16k, resample, SR } from "./navya.js";
import { NgramLM } from "./lm.js";

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const $ = (id) => document.getElementById(id);
const ui = {
  modelSeg: $("model-seg"), precSeg: $("prec-seg"), rec: $("rec"), file: $("file"), drop: $("drop"),
  hint: $("hint"), level: $("level"), transcript: $("transcript"), copy: $("copy"), player: $("player"),
  sModel: $("s-model"), sParams: $("s-params"), sSize: $("s-size"), sCkpt: $("s-ckpt"),
  sLoad: $("s-load"), sLoadSub: $("s-load-sub"), sProc: $("s-proc"), sRtf: $("s-rtf"),
};

// w8 = int8 weights with fp32 compute (default), int8 = onnxruntime quantize_dynamic (only via ?prec=int8)
const PREC_LABEL = { w8: "int8", int8: "int8 dyn", fp32: "fp32" };
const PREC_NOTE = { w8: "int8 weights", int8: "int8 dynamic", fp32: "fp32" };
const state = { models: [], modelId: null, prec: "w8", cache: new Map(), current: null, audio: null, busy: false, loadToken: 0 };
// for automated tests
window.__navya = { state, ready: false, last: null };

const fmtMB = (b) => (b / 1e6).toFixed(b < 1e7 ? 1 : 0) + " MB";
const fmtParams = (p) => (p / 1e6).toFixed(1) + "M params";
const fmtS = (ms) => (ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " s");

function setHint(text, err = false) { ui.hint.textContent = text; ui.hint.classList.toggle("err", err); }

function setTranscript(text, st) {
  ui.transcript.dataset.state = st;
  ui.transcript.textContent = "";
  if (text) ui.transcript.textContent = text;
  else {
    const s = document.createElement("span");
    s.className = "placeholder";
    s.textContent = st === "busy" ? "सुन्दै…" : st === "done" ? "(केही सुनिएन)" : "तपाईंको बोली यहाँ देखिनेछ।.";
    ui.transcript.appendChild(s);
  }
  ui.copy.hidden = !(st === "done" && text);
}

function radio(seg, attr, value) {
  for (const b of seg.querySelectorAll("button")) b.setAttribute("aria-checked", String(b.dataset[attr] === value));
}

function meta() { return state.models.find((m) => m.id === state.modelId); }

function renderStats() {
  const m = meta();
  if (!m) return;
  ui.sModel.textContent = m.label;
  ui.sParams.textContent = `${fmtParams(m.params)} · ${m.n_layers} layers`;
  ui.sSize.textContent = fmtMB(m.files[state.prec]);
  ui.sCkpt.textContent = `${PREC_NOTE[state.prec]} · ${m.checkpoint.replace(/\.nemo$/, "")}`;
}

async function loadModel() {
  const m = meta();
  const key = `${m.id}/${state.prec}`;
  const token = ++state.loadToken;
  renderStats();
  ui.rec.disabled = true;
  let entry = state.cache.get(key);
  if (!entry) {
    ui.sLoad.textContent = "…";
    ui.sLoadSub.textContent = "downloading";
    setHint(`Downloading ${m.label} (${fmtMB(m.files[state.prec])})…`);
    const t0 = performance.now();
    let tFetched = 0;
    const model = await Navya.load(ort, `models/${m.id}/model.${state.prec}.onnx`, `models/${m.id}/vocab.json`, (got, total) => {
      if (token !== state.loadToken) return;
      ui.sLoadSub.textContent = total ? `downloading ${Math.round((100 * got) / total)}%` : `downloading ${fmtMB(got)}`;
      if (total && got >= total) tFetched = performance.now();
    }, state.prec === "w8" ? "basic" : "all");
    // Nepali word model (n-gram over the same pieces); ?lm=0 turns it off for comparison
    if (m.lm && new URLSearchParams(location.search).get("lm") !== "0") {
      try { model.lm = await NgramLM.load(`models/${m.id}/${m.lm.file}`); if (m.lm.alpha != null) Object.assign(model.lmOpts, { alpha: m.lm.alpha, beta: m.lm.beta }); }
      catch (e) { console.warn("LM not loaded, using greedy decoding", e); }
    }
    const t1 = performance.now();
    entry = { model, loadMs: t1 - t0, initMs: tFetched ? t1 - tFetched : null };
    state.cache.set(key, entry);
  }
  if (token !== state.loadToken) return;
  state.current = entry.model;
  ui.sLoad.textContent = fmtS(entry.loadMs);
  ui.sLoadSub.textContent = entry.initMs != null ? `incl. ${fmtS(entry.initMs)} init` : "download + init";
  ui.rec.disabled = false;
  window.__navya.ready = true;
  window.__navya.loaded = { key, loadMs: entry.loadMs };
  setHint(state.audio ? "Model ready." : "Model ready. Record up to a minute of speech, or upload a file. You can also drop a file here.");
  if (state.audio) run();
}

async function run() {
  if (!state.audio || !state.current || state.busy) return;
  state.busy = true;
  const { pcm16k, prepMs, label } = state.audio;
  const dur = pcm16k.length / SR;
  setTranscript("", "busy");
  setHint(`Transcribing ${dur.toFixed(1)} s of audio…`);
  ui.sProc.textContent = "…";
  ui.sRtf.textContent = "";
  await new Promise((r) => setTimeout(r, 30)); // let the UI paint
  try {
    const t0 = performance.now();
    const r = await state.current.transcribe(pcm16k);
    const ms = performance.now() - t0 + prepMs;
    const rtf = dur / (ms / 1000);
    ui.sProc.textContent = fmtS(ms);
    ui.sRtf.textContent = `${rtf.toFixed(rtf < 10 ? 1 : 0)}× real time`;
    setTranscript(r.text, "done");
    setHint(`${label} · ${dur.toFixed(1)} s audio · features ${fmtS(r.featMs + prepMs)} · model ${fmtS(r.modelMs)}`);
    window.__navya.last = { text: r.text, ids: r.ids, totalMs: ms, featMs: r.featMs, prepMs, modelMs: r.modelMs, audioS: dur, rtf, model: `${state.modelId}/${state.prec}` };
  } catch (e) {
    console.error(e);
    setTranscript("", "idle");
    setHint("Could not transcribe: " + e.message, true);
  } finally {
    state.busy = false;
  }
}

// ---- inputs -------------------------------------------------------------------------------------
async function useFile(file) {
  if (!file) return;
  try {
    setHint(`Decoding ${file.name}…`);
    const buf = await file.arrayBuffer();
    const t0 = performance.now();
    const pcm16k = await decodeTo16k(buf);
    const prepMs = performance.now() - t0;
    showPlayer(file);
    state.audio = { pcm16k, prepMs, label: file.name };
    run();
  } catch (e) {
    console.error(e);
    setHint("This file could not be decoded. Try a WAV, MP3 or M4A file.", true);
  }
}

function showPlayer(blob) {
  if (ui.player.src) URL.revokeObjectURL(ui.player.src);
  ui.player.src = URL.createObjectURL(blob);
  ui.player.hidden = false;
}

ui.file.addEventListener("change", () => useFile(ui.file.files[0]));
for (const ev of ["dragenter", "dragover"]) ui.drop.addEventListener(ev, (e) => { e.preventDefault(); ui.drop.classList.add("drag"); });
for (const ev of ["dragleave", "drop"]) ui.drop.addEventListener(ev, (e) => { e.preventDefault(); ui.drop.classList.remove("drag"); });
ui.drop.addEventListener("drop", (e) => useFile(e.dataTransfer.files[0]));

const MAX_REC_S = 600;
let rec = null;

// ---- live typing -------------------------------------------------------------------------------
// While you talk, the open phrase is re-transcribed every TICK_MS and shown as grey text.
// A pause of SIL_S seconds (simple energy VAD) commits the phrase; a new one starts.
const TICK_MS = 200, SIL_S = 0.45, MAX_SEG_S = 10, TAIL_S = 0.25;

// Script tells the language: Latin = English (tinted), Devanagari = Nepali.
function appendLang(el, text) {
  for (const part of text.split(/(\s+)/)) {
    if (!part) continue;
    if (/[A-Za-z]/.test(part) && !/[\u0900-\u097F]/.test(part)) {
      const w = document.createElement("span");
      w.className = "en";
      w.textContent = part;
      el.appendChild(w);
    } else el.append(part);
  }
}

function renderLive(committed, partial) {
  ui.transcript.dataset.state = "live";
  ui.transcript.textContent = "";
  if (!committed && !partial) {
    const s = document.createElement("span");
    s.className = "placeholder";
    s.textContent = "बोल्नुहोस्…";
    ui.transcript.appendChild(s);
    return;
  }
  if (committed) appendLang(ui.transcript, committed + (partial ? " " : ""));
  if (partial) {
    const s = document.createElement("span");
    s.className = "partial";
    appendLang(s, partial);
    ui.transcript.appendChild(s);
  }
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
}

function concat(chunks) {
  const total = chunks.reduce((a, c) => a + c.length, 0);
  const out = new Float32Array(total);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}

async function decodeSeg(r, raw) {
  if (raw.length < r.sr * 0.25) return "";
  const t0 = performance.now();
  const pcm = resample(raw, r.sr);
  const res = await state.current.transcribe(pcm);
  const ms = performance.now() - t0;
  r.lastMs = ms;
  ui.sProc.textContent = fmtS(ms);
  const rtf = pcm.length / SR / (ms / 1000);
  ui.sRtf.textContent = `${rtf.toFixed(rtf < 10 ? 1 : 0)}× real time · live`;
  return res.text.trim();
}

async function tick(r, final = false) {
  if (r.decoding) { if (final) await r.decoding; else return; }
  const job = (async () => {
    const segN = r.segChunks.reduce((a, c) => a + c.length, 0);
    const silent = (r.n - r.lastSpeech) / r.sr;
    const segS = segN / r.sr;
    const commit = final || (r.hadSpeech && silent >= SIL_S) || segS >= MAX_SEG_S;
    if (commit) {
      const chunks = r.segChunks;
      r.segChunks = [];
      r.hadSpeech = false;
      if (!chunks.length) return;
      let raw = concat(chunks);
      // trim long trailing silence (keep a short tail)
      const keep = Math.min(raw.length, Math.max(0, raw.length - Math.floor((silent - TAIL_S) * r.sr)));
      if (!final && keep > 0) raw = raw.subarray(0, keep);
      const text = r.speechInSeg ? await decodeSeg(r, raw) : "";
      r.speechInSeg = false;
      if (text) r.committed = r.committed ? r.committed + " " + text : text;
      r.partial = "";
    } else if (r.hadSpeech && segN) {
      r.partial = await decodeSeg(r, concat(r.segChunks));
    }
    if (rec === r || final) renderLive(r.committed, r.partial);
  })();
  r.decoding = job;
  try { await job; } finally { r.decoding = null; }
}

async function startRecording() {
  if (!state.current) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  } catch (e) {
    setHint("Microphone access was blocked. You can still upload a file.", true);
    return;
  }
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  await ctx.audioWorklet.addModule(new URL("./recorder-worklet.js", import.meta.url));
  const src = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "recorder");
  const r = { stream, ctx, node, sr: ctx.sampleRate, all: [], segChunks: [], n: 0, lastSpeech: 0,
    hadSpeech: false, speechInSeg: false, noise: 0.003, committed: "", partial: "", decoding: null, lastMs: 0 };
  node.port.onmessage = (e) => {
    const c = e.data;
    r.all.push(c);
    r.segChunks.push(c);
    r.n += c.length;
    let s = 0;
    for (let i = 0; i < c.length; i++) s += c[i] * c[i];
    const rms = Math.sqrt(s / c.length);
    // adaptive noise floor: falls fast, rises slowly
    r.noise = rms < r.noise ? 0.9 * r.noise + 0.1 * rms : 0.999 * r.noise + 0.001 * rms;
    if (rms > Math.max(0.008, r.noise * 3)) { r.lastSpeech = r.n; r.hadSpeech = true; r.speechInSeg = true; }
    // drop leading silence so phrases start clean
    if (!r.hadSpeech) {
      while (r.segChunks.length > 4) r.segChunks.shift();
    }
    ui.level.style.width = Math.min(100, rms * 400) + "%";
    const secs = r.n / r.sr;
    ui.rec.querySelector(".label").textContent = `Stop · ${secs.toFixed(0)} s`;
    if (secs >= MAX_REC_S) stopRecording();
  };
  src.connect(node);
  node.connect(ctx.destination); // keeps the node pulled; it outputs silence
  r.timer = setInterval(() => tick(r), TICK_MS);
  rec = r;
  ui.rec.classList.add("recording");
  ui.copy.hidden = true;
  renderLive("", "");
  setHint("Listening. Talk, and the text appears as you speak. Pause briefly between phrases.");
}

async function stopRecording() {
  if (!rec) return;
  const r = rec;
  rec = null;
  clearInterval(r.timer);
  r.node.port.onmessage = null;
  r.stream.getTracks().forEach((t) => t.stop());
  await r.ctx.close();
  ui.rec.classList.remove("recording");
  ui.rec.querySelector(".label").textContent = "Record";
  ui.level.style.width = "0";
  await tick(r, true);
  const raw = concat(r.all);
  if (raw.length > r.sr * 0.3) {
    const pcm16k = resample(raw, r.sr);
    showPlayer(wavBlob(pcm16k, SR));
    state.audio = null; // live text is the result; don't re-run on model switch
  }
  setTranscript(r.committed, "done");
  setHint(r.committed ? `Done. Last phrase decoded in ${fmtS(r.lastMs)}.` : "Nothing was heard. Check the mic level bar while you talk.");
  window.__navya.last = { text: r.committed, live: true };
}

function wavBlob(samples, sr) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, samples[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}

ui.rec.addEventListener("click", () => (rec ? stopRecording() : startRecording()));
ui.copy.addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(ui.transcript.textContent); ui.copy.textContent = "Copied"; setTimeout(() => (ui.copy.textContent = "Copy"), 1200); } catch {}
});

ui.precSeg.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || b.dataset.prec === state.prec) return;
  state.prec = b.dataset.prec;
  radio(ui.precSeg, "prec", state.prec);
  loadModel().catch(fail);
});

function fail(e) {
  console.error(e);
  setHint("Could not load the model: " + e.message, true);
}

// ---- boot ---------------------------------------------------------------------------------------
async function boot() {
  const idx = await fetch("models/index.json").then((r) => r.json());
  state.models = idx.models;
  const params = new URLSearchParams(location.search);
  state.modelId = params.get("model") && idx.models.some((m) => m.id === params.get("model")) ? params.get("model") : idx.models[0].id;
  const askPrec = params.get("prec");
  if (askPrec && PREC_LABEL[askPrec]) state.prec = askPrec;
  const precs = ["w8", "fp32"].concat(state.prec === "int8" ? ["int8"] : []);
  for (const p of precs) {
    const b = document.createElement("button");
    b.setAttribute("role", "radio");
    b.dataset.prec = p;
    b.textContent = PREC_LABEL[p];
    ui.precSeg.appendChild(b);
  }
  radio(ui.precSeg, "prec", state.prec);
  for (const m of idx.models) {
    const b = document.createElement("button");
    b.setAttribute("role", "radio");
    b.dataset.model = m.id;
    b.textContent = m.label;
    ui.modelSeg.appendChild(b);
  }
  radio(ui.modelSeg, "model", state.modelId);
  ui.modelSeg.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.dataset.model === state.modelId) return;
    state.modelId = b.dataset.model;
    radio(ui.modelSeg, "model", state.modelId);
    loadModel().catch(fail);
  });
  if (!navigator.mediaDevices?.getUserMedia) ui.rec.title = "Microphone not available here";
  await loadModel();
}
boot().catch(fail);
