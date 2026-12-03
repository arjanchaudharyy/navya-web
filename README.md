# Navya web demo

Nepali speech to text that runs entirely in the browser. The live model is **Navya-5M**
(5.2M parameters, Nepali only) plus a small Nepali 4-gram language model, both downloaded once
and run on the user's CPU. Nothing is uploaded.

| Navya-5M, word error rate | NepTel v0.2 (phone calls) | FLEURS Nepali |
|---|---|---|
| kd5, greedy | 59.8% | 48.4% |
| kd5 + LM | 54.1% | 42.0% |
| **ne5 + LM (live)** | **51.8%** | **39.7%** |

Download: 7.6 MB model (`w8`) plus 2.3 MB LM (gzipped). Speed: 35 to 58 times faster than real time
on a laptop. Add `?lm=0` to the URL for plain greedy decoding.

Weights and checkpoints are also on Hugging Face (`Aarjan/navya-5m-nepali`).

## How it was trained

* `training/kd/`: Navya-5M (FastConformer CTC, 128 dim, 12 layers) trained from scratch on Nepali
  audio labelled by the larger Kriti model (knowledge distillation), giving `kd5`.
* `training/bi/run_ne.sh`: `ne5` is a 10-epoch Nepali-only fine-tune (Kriti labels plus clean
  FLEURS Nepali) starting from the bilingual `bi5` checkpoint.
* `training/nlm/`: the language model is a pruned 4-gram over the model's own 256 sentencepiece
  pieces (KenLM), packed into a compact binary by `pack_lm.py`. `beam.py` is the Python CTC prefix
  beam search; `site/lm.js` is its browser port (identical output on 10 of 10 test clips,
  `lm/parity.mjs`). Beam 8, top 12 tokens per frame, alpha 0.5, beta 0.5.
* `training/bi/results_bi.tsv`: per-epoch scores for every run.

## Details

Navya (Naamche Labs) is a NeMo
FastConformer CTC model with a 256-piece SentencePiece vocabulary; this folder turns a `.nemo`
checkpoint into ONNX, checks it against NeMo, and serves a static page that runs it with
onnxruntime-web (WebAssembly, CPU only, nothing uploaded).

## Rebuild with a new checkpoint (one command)

```bash
NAVYA_HOST=root@<gpu-box> ./build.sh /home/rani_beat/ne/ne5.nemo navya-5m
cp lm/ne_lm.bin site/models/navya-5m/lm.bin   # then add lm.json and rerun scripts/index_models.py site/models
```

The second argument is the folder name in `site/models/`. The page shows every folder listed in
`site/models/index.json`, labelled from the name (`navya-5m` shows as Navya-5M), sorted by size.

What it does:

1. copies `box/*.py` to the GPU box (`/home/navya_web`), creating `venv/` there on first use
   (`--system-site-packages` + onnxruntime; system packages untouched)
2. exports encoder + CTC head to `model.fp32.onnx` (system NeMo python, CPU only, does not touch the GPU)
3. writes `model.int8.onnx` (onnxruntime `quantize_dynamic`) and `model.w8.onnx` (weight-only int8)
4. runs the parity check on all 78 NepTel v0.2 clips (about 1 minute; skip with `--no-parity`)
5. copies everything back to `models/<name>/`, deletes the ONNX files on the box, publishes
   `w8`, `int8`, `fp32`, `vocab.json`, `meta.json` into `site/models/<name>/`, rebuilds `index.json`

Then refresh the browser reference and run the tests:

```bash
.venv/bin/python test/reference.py     # Python ONNX transcripts for test/clips/*.wav
node test/features_check.mjs           # JS features vs numpy
node test/e2e.mjs                      # headless Chromium, upload path, every model and precision
python3 serve.py                       # http://localhost:8765
```

Checks that need no model run, no test clips and no browser (these run in CI on every pull request):

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/mypy                         # type check (config in mypy.ini)
.venv/bin/pytest -q                    # unit tests: front end, decoding, LM packer, index, server
node lm/parity.mjs                     # JS beam search + LM vs lm/beam.py output
.venv/bin/python test/make_synth_clips.py /tmp/clips && NAVYA_CLIPS=/tmp/clips node test/features_check.mjs
```

CI skips `test/e2e.mjs` and `test/live*.mjs`: they need the NepTel test clips (not in the repo) and a browser.

First time on a new Mac: `python3 -m venv .venv && .venv/bin/pip install onnxruntime onnx numpy soundfile`
and `npm install`.

## Layout

| Path | What |
|---|---|
| `build.sh` | the one command above |
| `box/export.py` | NeMo to ONNX, plus quantisation (`export` and `quantize` stages) |
| `box/navya_fe.py` | reference numpy front end: resampler, NeMo-matching log-mel, greedy CTC, detokeniser |
| `box/parity.py` | NeMo `transcribe()` vs ONNX variants on NepTel, scored with `eval/score_v02.py` |
| `site/navya.js` | the browser front end, a line-by-line port of `navya_fe.py` |
| `site/app.js`, `index.html`, `style.css`, `recorder-worklet.js` | the demo page |
| `site/vendor/` | onnxruntime-web 1.31.1 (WASM build), served locally |
| `site/models/<name>/` | ONNX files, `vocab.json`, `meta.json` |
| `models/<name>/` | full build output incl. `parity.json`, `parity.log`, `hyps_*.json`, `tokenizer.model` |
| `serve.py` | static server with COOP/COEP headers (needed for multi-threaded WASM) |
| `test/` | feature check, Python reference, Playwright end-to-end test, end-to-end checks (audio clips are not in the repo) |

## How the pieces match NeMo

* Features (`AudioToMelSpectrogramPreprocessor`, inference mode): pre-emphasis 0.97, `torch.stft`
  with n_fft 512, hop 160, 400-sample symmetric Hann zero-padded to 512, `center=True` with reflect
  padding, power spectrum, librosa Slaney mel (80 bins, 0 to 8 kHz), `log(x + 2^-24)`, per-feature
  mean/std over time (unbiased std + 1e-5). No dither at inference.
* Decoding: CTC prefix beam search with the 4-gram LM (`site/lm.js`); without the LM, argmax per frame, collapse repeats, drop blank (id 256), join pieces and turn `▁` into
  spaces. `<unk>` is dropped.
* Long audio is cut into 60 s chunks. The export bakes the relative positional table for 64 s
  (`--max-seconds` in `export.py`), which keeps it at 1.6 MB instead of NeMo's default 5 MB.
* Resampling: NeMo uses librosa (soxr). The page uses its own windowed-sinc resampler
  (`resample()` in both `navya.js` and `navya_fe.py`) so browser and Python agree exactly. WAV files
  are parsed directly; other formats go through `decodeAudioData` and then the same resampler.

## Precisions

* `w8` (shown as "int8" on the page, the default): int8 weights with per-channel scales and a
  `DequantizeLinear` in front of each MatMul and Conv. Compute stays fp32, so it gives the same
  transcript in the browser and in Python, and the download is roughly a third of fp32. It must be run
  with graph optimisation level `basic` (the page and `test/reference.py` do this): at `extended`/`all`
  onnxruntime rewrites DequantizeLinear + MatMul into `MatMulNBits`, whose kernels differ between the
  native and WASM builds and break exact parity.
* `int8`: onnxruntime `quantize_dynamic` (activations quantised at run time). Kept for comparison
  and reachable with `?prec=int8`. Its integer kernels differ between onnxruntime's native CPU build
  and the WASM build, so browser output can differ from Python by a few tokens, and it is no faster
  in the browser.
* `fp32`: the exported model.

URL parameters: `?model=navya-12m&prec=fp32`.
