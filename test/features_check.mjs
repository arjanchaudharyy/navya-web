// Compare the JS front end (site/navya.js) with the numpy reference (box/navya_fe.py) on the test clips.
//   .venv/bin/python test/reference.py && node test/features_check.mjs
// NAVYA_CLIPS=<dir> reads <dir>/*.wav and <dir>/ref_features_<clip>.f32 instead (used by CI with
// the synthetic clips from test/make_synth_clips.py).
import { readFileSync, readdirSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { resample, features, parseWav } from "../site/navya.js";

const custom = process.env.NAVYA_CLIPS;
const dir = custom ? pathToFileURL(custom.replace(/\/?$/, "/")) : new URL("./clips/", import.meta.url);
const refDir = custom ? dir : new URL("./", import.meta.url);
let worst = 0, checked = 0;
for (const name of readdirSync(dir).filter((f) => f.endsWith(".wav"))) {
  const buf = readFileSync(new URL(name, dir));
  const pcm = parseWav(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const t0 = performance.now();
  const a = resample(pcm.samples, pcm.sampleRate);
  const t1 = performance.now();
  const f = features(a);
  const t2 = performance.now();
  const rb = readFileSync(new URL(`ref_features_${name}.f32`, refDir));
  // copy exactly this file's bytes: small reads can share a larger pooled ArrayBuffer
  const ref = new Float32Array(rb.buffer.slice(rb.byteOffset, rb.byteOffset + rb.byteLength));
  if (ref.length !== f.data.length) throw new Error(`${name}: length ${f.data.length} vs numpy ${ref.length}`);
  let max = 0, sum = 0;
  for (let i = 0; i < ref.length; i++) { const d = Math.abs(ref[i] - f.data[i]); max = Math.max(max, d); sum += d; }
  worst = Math.max(worst, max);
  checked++;
  console.log(`${name}: ${pcm.sampleRate} Hz -> ${a.length} samples, ${f.frames} frames | max|diff| ${max.toExponential(2)} mean ${(sum / ref.length).toExponential(2)} | resample ${(t1 - t0).toFixed(0)} ms, features ${(t2 - t1).toFixed(0)} ms`);
}
if (!checked) { console.error("FAIL: no .wav clips in " + dir.pathname); process.exit(1); }
if (worst > 1e-3) { console.error("FAIL: JS features differ from numpy"); process.exit(1); }
console.log("OK: JS features match numpy (worst max|diff| " + worst.toExponential(2) + ")");
