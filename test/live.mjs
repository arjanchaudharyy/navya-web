// Live-typing check: feeds test/live_input.wav as a fake microphone and logs the transcript as it grows.
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";
const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const model = process.argv[2] || "navya-5m";
const server = spawn("python3", [path.join(ROOT, "serve.py"), "0"], { stdio: ["ignore", "pipe", "inherit"] });
const PORT = await new Promise((res) => server.stdout.once("data", (d) => res(String(d).match(/localhost:(\d+)/)[1])));
const browser = await chromium.launch({ headless: true, args: [
  "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
  `--use-file-for-fake-audio-capture=${path.join(ROOT, "test/live_input.wav")}%noloop`, "--autoplay-policy=no-user-gesture-required"] });
const page = await browser.newPage();
page.on("console", (m) => m.type() === "error" && console.log("console:", m.text()));
await page.goto(`http://localhost:${PORT}/?model=${model}`);
await page.waitForFunction(() => window.__navya.ready, null, { timeout: 60000 });
await page.click("#rec");
const t0 = Date.now(); let last = "";
while (Date.now() - t0 < 12000) {
  const t = await page.$eval("#transcript", (e) => e.textContent);
  if (t !== last) { console.log(((Date.now() - t0) / 1000).toFixed(1) + "s", t); last = t; }
  await page.waitForTimeout(150);
}
await page.click("#rec");
await page.waitForTimeout(1500);
console.log("FINAL", await page.$eval("#transcript", (e) => e.textContent));
console.log("stats", await page.$eval("#s-proc", (e) => e.textContent), await page.$eval("#s-rtf", (e) => e.textContent));
await browser.close(); server.kill();
