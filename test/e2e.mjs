// End-to-end browser test: serve site/, open it in headless Chromium, push NepTel clips through the
// upload path for every model + precision, and check each transcript equals the Python ONNX output
// (test/reference.json, from `.venv/bin/python test/reference.py`).
//
//   node test/e2e.mjs [--clips a.wav,b.wav] [--headed]
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const ref = JSON.parse(readFileSync(path.join(ROOT, "test/reference.json"), "utf8"));
const index = JSON.parse(readFileSync(path.join(ROOT, "site/models/index.json"), "utf8"));
const clipsArg = process.argv.indexOf("--clips");
const clips = clipsArg > 0 ? process.argv[clipsArg + 1].split(",") : readdirSync(path.join(ROOT, "test/clips")).filter((f) => f.endsWith(".wav"));

// port 0: let the OS pick a free port, serve.py prints the one it bound
const server = spawn("python3", [path.join(ROOT, "serve.py"), "0"], { stdio: ["ignore", "pipe", "inherit"] });
const PORT = await new Promise((resolve, reject) => {
  server.stdout.once("data", (d) => resolve(String(d).match(/localhost:(\d+)/)[1]));
  server.once("exit", (c) => reject(new Error("server exited " + c)));
});

// share of reference words reproduced in order (1 - word edit distance / length)
function wordAgree(a, b) {
  const x = a.split(" "), y = (b || "").split(" ");
  let d = Array.from({ length: y.length + 1 }, (_, j) => j);
  for (let i = 1; i <= x.length; i++) {
    const n = [i];
    for (let j = 1; j <= y.length; j++) n[j] = Math.min(d[j] + 1, n[j - 1] + 1, d[j - 1] + (x[i - 1] !== y[j - 1]));
    d = n;
  }
  return Math.round(100 * (1 - d[y.length] / y.length));
}

const browser = await chromium.launch({ headless: !process.argv.includes("--headed") });
let failures = 0;
const rows = [];
try {
  for (const m of index.models) {
    for (const prec of Object.keys(m.files)) {
      const key = `${m.id}/${prec}`;
      const page = await browser.newPage();
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      page.on("console", (msg) => msg.type() === "error" && errors.push(msg.text()));
      await page.goto(`http://localhost:${PORT}/?model=${m.id}&prec=${prec}`);
      await page.waitForFunction(() => window.__navya?.ready, null, { timeout: 120000 });
      const info = await page.evaluate(() => ({ load: window.__navya.loaded, isolated: self.crossOriginIsolated, threads: navigator.hardwareConcurrency }));
      for (const clip of clips) {
        const expected = ref[clip]?.models?.[key];
        const times = [];
        let got;
        for (let rep = 0; rep < 2; rep++) {  // second pass = warm
          await page.evaluate(() => { window.__navya.last = null; });
          await page.setInputFiles("#file", []);
          await page.setInputFiles("#file", path.join(ROOT, "test/clips", clip));
          await page.waitForFunction(() => window.__navya.last, null, { timeout: 120000 });
          got = await page.evaluate(() => window.__navya.last);
          times.push(got);
        }
        const domText = await page.textContent("#transcript");
        const ok = expected !== undefined && got.text === expected && domText.trim() === expected;
        // quantize_dynamic int8 uses integer kernels that differ between native onnxruntime and WASM, so
        // it is reported but not required to match (w8 and fp32 must match exactly)
        const strict = prec !== "int8";
        if (!ok && strict) failures++;
        const warm = times[1];
        rows.push({ model: key, clip, match: ok ? "yes" : strict ? "NO" : `no (${wordAgree(got.text, expected)}% words)`, audio_s: warm.audioS.toFixed(1),
          cold_ms: Math.round(times[0].totalMs), warm_ms: Math.round(warm.totalMs), feat_ms: Math.round(warm.featMs + warm.prepMs),
          model_ms: Math.round(warm.modelMs), x_realtime: warm.rtf.toFixed(1), load_ms: Math.round(info.load.loadMs) });
        if (!ok && strict) console.log(`MISMATCH ${key} ${clip}\n  browser: ${got.text}\n  python : ${expected}`);
      }
      if (errors.length) console.log(`console errors on ${key}:`, errors);
      console.log(`${key}: crossOriginIsolated=${info.isolated}, cores=${info.threads}`);
      await page.close();
    }
  }
} finally {
  await browser.close();
  server.kill();
}
console.table(rows);
if (failures) { console.error(`${failures} transcript(s) differ from the Python ONNX reference`); process.exit(1); }
console.log("OK: browser transcripts match the Python ONNX reference");
