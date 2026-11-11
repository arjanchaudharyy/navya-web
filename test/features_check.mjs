// Compare the JS front end (site/navya.js) with the numpy reference (box/navya_fe.py) on the test clips.
//   .venv/bin/python test/reference.py && node test/features_check.mjs
import { readFileSync, readdirSync } from "node:fs";
import { resample, features, parseWav } from "../site/navya.js";

const dir = new URL("./clips/", import.meta.url);
let worst = 0;
for (const name of readdirSync(dir).filter((f) => f.endsWith(".wav"))) {
  const buf = readFileSync(new URL(name, dir));
  const pcm = parseWav(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  const t0 = performance.now();
  const a = resample(pcm.samples, pcm.sampleRate);
  const t1 = performance.now();
  const f = features(a);
  const t2 = performance.now();
  const ref = new Float32Array(readFileSync(new URL(`../test/ref_features_${name}.f32`, import.meta.url)).buffer.slice(0));
  if (ref.length !== f.data.length) throw new Error(`${name}: length ${f.data.length} vs numpy ${ref.length}`);
  let max = 0, sum = 0;
  for (let i = 0; i < ref.length; i++) { const d = Math.abs(ref[i] - f.data[i]); max = Math.max(max, d); sum += d; }
  worst = Math.max(worst, max);
  console.log(`${name}: ${pcm.sampleRate} Hz -> ${a.length} samples, ${f.frames} frames | max|diff| ${max.toExponential(2)} mean ${(sum / ref.length).toExponential(2)} | resample ${(t1 - t0).toFixed(0)} ms, features ${(t2 - t1).toFixed(0)} ms`);
}
if (worst > 1e-3) { console.error("FAIL: JS features differ from numpy"); process.exit(1); }
console.log("OK: JS features match numpy (worst max|diff| " + worst.toExponential(2) + ")");
