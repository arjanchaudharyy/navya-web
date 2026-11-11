// Navya front end: resampling, NeMo-matching log-mel features, CTC decoding (greedy, or beam search
// with a Nepali n-gram LM when one is loaded).
import { beamCtc } from "./lm.js";
// A line-by-line port of box/navya_fe.py. Runs in the browser and in Node (for test/features_check.mjs).

export const SR = 16000;
const N_FFT = 512;
const WIN = 400;
const HOP = 160;
const N_MELS = 80;
const PREEMPH = 0.97;
const LOG_GUARD = 2 ** -24;
const STD_EPS = 1e-5;
export const CHUNK_S = 60; // exported positional table covers 64 s; longer audio is chunked

// ---- resampler (windowed sinc, arbitrary ratio, float64) ----------------------------------------
export function resample(x, srIn, srOut = SR, zeros = 16) {
  if (srIn === srOut) return Float64Array.from(x);
  const ratio = srOut / srIn;
  const fc = Math.min(1, ratio) * 0.95;
  const half = Math.ceil(zeros / fc);
  const nOut = Math.floor(x.length * ratio);
  const out = new Float64Array(nOut);
  const n = x.length;
  for (let i = 0; i < nOut; i++) {
    const t = i / ratio;
    const base = Math.floor(t);
    let acc = 0;
    for (let j = -half + 1; j <= half; j++) {
      const k = base + j;
      if (k < 0 || k >= n) continue;
      const d = t - k;
      const u = d * fc;
      const sinc = u === 0 ? 1 : Math.sin(Math.PI * u) / (Math.PI * u);
      const r = Math.max(-1, Math.min(1, d / half));
      acc += x[k] * fc * sinc * (0.5 + 0.5 * Math.cos(Math.PI * r));
    }
    out[i] = acc;
  }
  return out;
}

// ---- mel filterbank (librosa slaney) ------------------------------------------------------------
const F_SP = 200 / 3, MIN_LOG_HZ = 1000, MIN_LOG_MEL = MIN_LOG_HZ / F_SP, LOGSTEP = Math.log(6.4) / 27;
const hzToMel = (f) => (f < MIN_LOG_HZ ? f / F_SP : MIN_LOG_MEL + Math.log(f / MIN_LOG_HZ) / LOGSTEP);
const melToHz = (m) => (m < MIN_LOG_MEL ? F_SP * m : MIN_LOG_HZ * Math.exp(LOGSTEP * (m - MIN_LOG_MEL)));

export function melFilterbank(sr = SR, nFft = N_FFT, nMels = N_MELS, fmin = 0, fmax = sr / 2) {
  const nBins = nFft / 2 + 1;
  const fftFreqs = new Float64Array(nBins);
  for (let i = 0; i < nBins; i++) fftFreqs[i] = ((sr / 2) * i) / (nBins - 1);
  const lo = hzToMel(fmin), hi = hzToMel(fmax);
  const melF = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) melF[i] = melToHz(lo + ((hi - lo) * i) / (nMels + 1));
  const fb = new Float64Array(nMels * nBins);
  for (let m = 0; m < nMels; m++) {
    const enorm = 2 / (melF[m + 2] - melF[m]);
    // float32 rounding like librosa (it returns float32 weights)
    for (let b = 0; b < nBins; b++) {
      const lower = -(melF[m] - fftFreqs[b]) / (melF[m + 1] - melF[m]);
      const upper = (melF[m + 2] - fftFreqs[b]) / (melF[m + 2] - melF[m + 1]);
      fb[m * nBins + b] = Math.fround(Math.max(0, Math.min(lower, upper)) * enorm);
    }
  }
  return fb;
}

function hannPadded() {
  const w = new Float64Array(N_FFT);
  const left = (N_FFT - WIN) >> 1;
  for (let n = 0; n < WIN; n++) w[left + n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (WIN - 1));
  return w;
}

// ---- radix-2 FFT --------------------------------------------------------------------------------
function makeFft(n) {
  const levels = Math.log2(n);
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    let r = 0;
    for (let b = 0; b < levels; b++) r |= ((i >> b) & 1) << (levels - 1 - b);
    rev[i] = r;
  }
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
  for (let i = 0; i < n / 2; i++) {
    cos[i] = Math.cos((2 * Math.PI * i) / n);
    sin[i] = Math.sin((2 * Math.PI * i) / n);
  }
  return (re, im) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let size = 2; size <= n; size <<= 1) {
      const halfSize = size >> 1, step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let j = 0, k = 0; j < halfSize; j++, k += step) {
          const a = i + j, b = a + halfSize;
          const tre = re[b] * cos[k] + im[b] * sin[k];
          const tim = -re[b] * sin[k] + im[b] * cos[k];
          re[b] = re[a] - tre; im[b] = im[a] - tim;
          re[a] += tre; im[a] += tim;
        }
      }
    }
  };
}

let FB = null, WINDOW = null, FFT = null;

// audio: Float64Array/Float32Array at 16 kHz. Returns { data: Float32Array [80 * T] (row-major), frames: T }
export function features(audio) {
  if (!FB) { FB = melFilterbank(); WINDOW = hannPadded(); FFT = makeFft(N_FFT); }
  const n = audio.length;
  const x = new Float64Array(n);
  x[0] = audio[0];
  for (let i = 1; i < n; i++) x[i] = audio[i] - PREEMPH * audio[i - 1];
  const pad = N_FFT / 2;
  const reflect = (i) => (i < 0 ? x[-i] : i >= n ? x[2 * n - 2 - i] : x[i]);
  const T = 1 + Math.floor(n / HOP);
  const nBins = N_FFT / 2 + 1;
  const mel = new Float64Array(N_MELS * T);
  const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT), pw = new Float64Array(nBins);
  for (let t = 0; t < T; t++) {
    const start = t * HOP - pad;
    for (let k = 0; k < N_FFT; k++) { re[k] = reflect(start + k) * WINDOW[k]; im[k] = 0; }
    FFT(re, im);
    for (let b = 0; b < nBins; b++) pw[b] = re[b] * re[b] + im[b] * im[b];
    for (let m = 0; m < N_MELS; m++) {
      let s = 0;
      const row = m * nBins;
      for (let b = 0; b < nBins; b++) s += FB[row + b] * pw[b];
      mel[m * T + t] = Math.log(s + LOG_GUARD);
    }
  }
  const out = new Float32Array(N_MELS * T);
  for (let m = 0; m < N_MELS; m++) {
    let mean = 0;
    for (let t = 0; t < T; t++) mean += mel[m * T + t];
    mean /= T;
    let v = 0;
    for (let t = 0; t < T; t++) { const d = mel[m * T + t] - mean; v += d * d; }
    const std = Math.sqrt(v / (T - 1)) + STD_EPS;
    for (let t = 0; t < T; t++) out[m * T + t] = (mel[m * T + t] - mean) / std;
  }
  return { data: out, frames: T };
}

// ---- decoding -----------------------------------------------------------------------------------
export function greedyCtc(logprobs, frames, vocabPlusBlank, blank) {
  const ids = [];
  let prev = -1;
  for (let t = 0; t < frames; t++) {
    let best = 0, bestV = -Infinity;
    const o = t * vocabPlusBlank;
    for (let v = 0; v < vocabPlusBlank; v++) if (logprobs[o + v] > bestV) { bestV = logprobs[o + v]; best = v; }
    if (best !== prev && best !== blank) ids.push(best);
    prev = best;
  }
  return ids;
}

export function detok(ids, vocab) {
  const s = ids.map((i) => (vocab[i] === "<unk>" ? "" : vocab[i])).join("");
  return s.replaceAll("▁", " ").split(/\s+/).filter(Boolean).join(" ");
}

// ---- model wrapper ------------------------------------------------------------------------------
export class Navya {
  constructor(ort, session, vocab) {
    this.ort = ort; this.session = session; this.vocab = vocab; this.blank = vocab.length;
    this.lm = null; this.lmOpts = { alpha: 0.5, beta: 0.5, beam: 8, topK: 12 };
  }

  // optLevel "basic" for the weight-only int8 model: at "extended"/"all" onnxruntime rewrites
  // DequantizeLinear+MatMul into MatMulNBits, whose kernels differ per platform (see README).
  static async load(ort, modelUrl, vocabUrl, onProgress, optLevel = "all") {
    const [modelBytes, vocab] = await Promise.all([
      fetchWithProgress(modelUrl, onProgress),
      fetch(vocabUrl).then((r) => r.json()),
    ]);
    const session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: optLevel,
    });
    return new Navya(ort, session, vocab);
  }

  // audio16k: Float32Array/Float64Array at 16 kHz. Returns { text, ids, timings }
  async transcribe(audio16k) {
    const ids = [];
    let featMs = 0, modelMs = 0;
    const chunk = CHUNK_S * SR;
    for (let s = 0; s < Math.max(audio16k.length, 1); s += chunk) {
      const seg = audio16k.subarray(s, s + chunk);
      if (seg.length < HOP * 2) continue;
      let t0 = performance.now();
      const f = features(seg);
      featMs += performance.now() - t0;
      t0 = performance.now();
      const feeds = {
        audio_signal: new this.ort.Tensor("float32", f.data, [1, N_MELS, f.frames]),
        length: new this.ort.Tensor("int64", BigInt64Array.from([BigInt(f.frames)]), [1]),
      };
      const out = await this.session.run(feeds);
      modelMs += performance.now() - t0;
      const lp = out.logprobs;
      const frames = Number(out.encoded_lengths.data[0]);
      ids.push(...(this.lm ? beamCtc(lp.data, frames, lp.dims[2], this.blank, this.lm, this.lmOpts)
                           : greedyCtc(lp.data, frames, lp.dims[2], this.blank)));
    }
    return { text: detok(ids, this.vocab), ids, featMs, modelMs };
  }
}

async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!res.body || !onProgress) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}

// ---- audio decoding helpers (browser) -----------------------------------------------------------
// Parse PCM/float WAV directly so its samples reach our resampler untouched (decodeAudioData would
// resample with the browser's own resampler). Returns { samples: Float32Array (mono), sampleRate } or null.
export function parseWav(buf) {
  const dv = new DataView(buf);
  if (dv.byteLength < 44 || dv.getUint32(0, false) !== 0x52494646 || dv.getUint32(8, false) !== 0x57415645) return null;
  let off = 12, fmt = null;
  while (off + 8 <= dv.byteLength) {
    const id = dv.getUint32(off, false), size = dv.getUint32(off + 4, true);
    const body = off + 8;
    if (id === 0x666d7420) {
      let format = dv.getUint16(body, true);
      const channels = dv.getUint16(body + 2, true), sampleRate = dv.getUint32(body + 4, true);
      const bits = dv.getUint16(body + 14, true);
      if (format === 0xfffe && size >= 40) format = dv.getUint16(body + 24, true);
      fmt = { format, channels, sampleRate, bits };
    } else if (id === 0x64617461 && fmt) {
      const { format, channels, sampleRate, bits } = fmt;
      const bps = bits / 8;
      const len = Math.min(size, dv.byteLength - body);
      const n = Math.floor(len / (bps * channels));
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        let s = 0;
        for (let c = 0; c < channels; c++) {
          const p = body + (i * channels + c) * bps;
          let v;
          if (format === 1 && bits === 16) v = dv.getInt16(p, true) / 32768;
          else if (format === 1 && bits === 24) v = ((dv.getUint8(p) | (dv.getUint8(p + 1) << 8) | (dv.getInt8(p + 2) << 16))) / 8388608;
          else if (format === 1 && bits === 32) v = dv.getInt32(p, true) / 2147483648;
          else if (format === 1 && bits === 8) v = (dv.getUint8(p) - 128) / 128;
          else if (format === 3 && bits === 32) v = dv.getFloat32(p, true);
          else if (format === 3 && bits === 64) v = dv.getFloat64(p, true);
          else return null;
          s += v;
        }
        out[i] = s / channels;
      }
      return { samples: out, sampleRate };
    }
    off = body + size + (size & 1);
  }
  return null;
}

// Any file the browser can decode -> mono Float64Array at 16 kHz.
export async function decodeTo16k(arrayBuffer) {
  let pcm = parseWav(arrayBuffer);
  if (!pcm) {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    const ab = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const mono = new Float32Array(ab.length);
    for (let c = 0; c < ab.numberOfChannels; c++) {
      const ch = ab.getChannelData(c);
      for (let i = 0; i < ab.length; i++) mono[i] += ch[i] / ab.numberOfChannels;
    }
    pcm = { samples: mono, sampleRate: ab.sampleRate };
    ctx.close();
  }
  return resample(pcm.samples, pcm.sampleRate);
}
