// JS beam+LM must reproduce lm/beam.py on the same log-probs.
import { readFileSync } from "node:fs";
import { NgramLM, beamCtc } from "../site/lm.js";
import { detok, greedyCtc } from "../site/navya.js";
const buf = readFileSync(new URL("./ne_lm.bin", import.meta.url));
const lm = new NgramLM(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const vocab = JSON.parse(readFileSync(new URL("../site/models/navya-5m/vocab.json", import.meta.url)));
const ref = JSON.parse(readFileSync(new URL("./js_parity.json", import.meta.url)));
let same = 0, gsame = 0, ms = 0, fr = 0;
for (const r of ref) {
  const T = r.lp.length, V = r.lp[0].length, flat = new Float32Array(T * V);
  r.lp.forEach((row, t) => flat.set(row, t * V));
  const t0 = performance.now();
  const hyp = detok(beamCtc(flat, T, V, V - 1, lm, { alpha: 0.5, beta: 0.5 }), vocab);
  ms += performance.now() - t0; fr += T;
  const g = detok(greedyCtc(flat, T, V, V - 1), vocab);
  if (hyp === r.hyp.trim().split(/\s+/).join(" ")) same++; else console.log("DIFF\n js:", hyp.slice(0, 120), "\n py:", r.hyp.slice(0, 120));
  if (g === r.greedy.trim().split(/\s+/).join(" ")) gsame++;
}
console.log(`beam identical ${same}/${ref.length}, greedy identical ${gsame}/${ref.length}, beam ${(ms / (fr * 0.04)).toFixed(1)} ms per second of audio`);
if (same !== ref.length || gsame !== ref.length) { console.error("FAIL: JS decoding differs from lm/beam.py"); process.exit(1); }
