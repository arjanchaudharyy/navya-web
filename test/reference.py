#!/usr/bin/env python3
"""Python ONNX reference for the browser test: the web front end (navya_fe.resample + features)
-> onnxruntime -> greedy CTC. Writes test/reference.json and test/ref_features_<clip>.f32 (the numpy
features, row-major [80, T]) used by test/features_check.mjs.

    .venv/bin/python test/reference.py
"""
import glob
import json
import os
import sys
from typing import Any

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "box"))
import navya_fe  # noqa: E402

models = json.load(open(os.path.join(ROOT, "site/models/index.json")))["models"]
clips = sorted(glob.glob(os.path.join(HERE, "clips/*.wav")))
out: dict[str, dict[str, Any]] = {}
for c in clips:
    x, sr = sf.read(c, dtype="float32")
    a = navya_fe.resample(x if x.ndim == 1 else x.mean(1), sr)
    f = navya_fe.features(a)
    name = os.path.basename(c)
    f.tofile(os.path.join(HERE, f"ref_features_{name}.f32"))
    out[name] = {"samples_16k": len(a), "frames": f.shape[1], "models": {}}
    for m in models:
        vocab = json.load(open(os.path.join(ROOT, "site/models", m["id"], "vocab.json")))
        for p in m["files"]:
            so = ort.SessionOptions()
            if p == "w8":  # same as the page: keep DequantizeLinear + fp32 MatMul (no MatMulNBits rewrite)
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            s = ort.InferenceSession(os.path.join(ROOT, "site/models", m["id"], f"model.{p}.onnx"), so,
                                     providers=["CPUExecutionProvider"])
            out[name]["models"][f"{m['id']}/{p}"] = navya_fe.transcribe(s, a, vocab)[0]
json.dump(out, open(os.path.join(HERE, "reference.json"), "w"), ensure_ascii=False, indent=1)
for k, v in out.items():
    for mk, t in v["models"].items():
        print(k, mk, t[:80])
