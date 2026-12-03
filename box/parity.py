#!/usr/bin/env python
"""Parity check: NeMo transcribe() vs ONNX fp32 vs ONNX int8 on NepTel v0.2 (78 clips).

    python parity.py /home/rani_beat/small/s5_e1.nemo out/navya-5m

Runs on the GPU box (CPU only) with the venv python (NeMo from system site packages + onnxruntime).
Writes hyps_*.json into the out dir and prints WER from the official scorer.

Variants:
  nemo        model.transcribe(), batch 1
  onnx_fp32   NeMo's audio loader (librosa resample) -> numpy features -> ONNX fp32 -> greedy CTC
  onnx_int8   same, quantize_dynamic int8 model
  onnx_w8     same, weight-only int8 model
  onnx_fp32_nemofeat  ONNX fp32 fed NeMo's own preprocessor output (checks the export alone)
  web_*       soundfile + the browser's windowed-sinc resampler (navya_fe.resample)
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import navya_fe  # noqa: E402

AUDIO = "/home/kriti/neptel02/neptel/v0.2/audio"
RANI = "/home/kriti/neptel02/rani-asr"


def main(nemo_path: str, out_dir: str) -> None:
    import onnxruntime as ort
    import soundfile as sf
    import torch
    import nemo.collections.asr as nemo_asr
    from nemo.collections.asr.parts.preprocessing.segment import AudioSegment

    torch.set_num_threads(8)
    files = sorted(glob.glob(os.path.join(AUDIO, "*.wav")))
    model = nemo_asr.models.ASRModel.restore_from(nemo_path, map_location="cpu").eval()
    vocab = json.load(open(os.path.join(out_dir, "vocab.json")))

    # 1. features: NeMo preprocessor vs numpy on the first 3 clips
    feat_report: list[dict[str, Any]] = []
    for f in files[:3]:
        a = AudioSegment.from_file(f, target_sr=16000).samples.astype(np.float32)
        with torch.no_grad():
            nf, nl = model.preprocessor(input_signal=torch.tensor(a)[None], length=torch.tensor([len(a)]))
        nf = nf[0, :, : int(nl[0])].numpy()
        mf = navya_fe.features(a)
        # the numpy filterbank against the one NeMo built
        feat_report.append({"clip": os.path.basename(f), "frames": [nf.shape[1], mf.shape[1]],
                            "max_abs_diff": float(np.abs(nf - mf).max()), "mean_abs_diff": float(np.abs(nf - mf).mean())})
    fb = np.load(os.path.join(out_dir, "melfb.npy"))
    feat_report.append({"melfb_max_abs_diff": float(np.abs(fb - navya_fe.mel_filterbank()).max())})
    print(json.dumps(feat_report, indent=1))

    # 2. NeMo transcribe
    t = time.time()
    with torch.no_grad():
        out = model.transcribe(files, batch_size=1, verbose=False)
    if isinstance(out, tuple):
        out = out[0]
    nemo_txt = [o.text if hasattr(o, "text") else o for o in out]
    print("nemo transcribe %.1fs" % (time.time() - t))

    hyps = {"nemo": nemo_txt}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so_w8 = ort.SessionOptions()
    so_w8.intra_op_num_threads = 8
    so_w8.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # as the web page runs it
    sessions = {k: ort.InferenceSession(os.path.join(out_dir, f"model.{k}.onnx"), so_w8 if k == "w8" else so,
                                        providers=["CPUExecutionProvider"])
                for k in ("fp32", "int8", "w8")}
    audio_nemo = [AudioSegment.from_file(f, target_sr=16000).samples.astype(np.float64) for f in files]
    audio_web = []
    for f in files:
        x, sr = sf.read(f, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        audio_web.append(navya_fe.resample(x, sr))
    # export exactness: ONNX fed NeMo's own features (isolates the graph from the numpy front end)
    t = time.time()
    txt = []
    for a in audio_nemo:
        with torch.no_grad():
            nf, nl = model.preprocessor(input_signal=torch.tensor(a, dtype=torch.float32)[None], length=torch.tensor([len(a)]))
        lp, ln = sessions["fp32"].run(None, {"audio_signal": nf.numpy(), "length": nl.numpy()})
        txt.append(navya_fe.detok(navya_fe.greedy_ctc(lp[0], int(ln[0]), len(vocab)), vocab))
    hyps["onnx_fp32_nemofeat"] = txt
    print("onnx_fp32_nemofeat %.1fs" % (time.time() - t))
    for k, s in sessions.items():
        for tag, audios in (("onnx", audio_nemo), ("web", audio_web)):
            t = time.time()
            hyps[f"{tag}_{k}"] = [navya_fe.transcribe(s, a, vocab)[0] for a in audios]
            print(f"{tag}_{k} %.1fs" % (time.time() - t))

    results: dict[str, Any] = {"features": feat_report}
    for name, txt in hyps.items():
        path = os.path.join(out_dir, f"hyps_{name}.json")
        json.dump([{"seg": os.path.basename(f), "text": t} for f, t in zip(files, txt)],
                  open(path, "w"), ensure_ascii=False, indent=0)
        r = subprocess.run([sys.executable, os.path.join(RANI, "eval/score_v02.py"), "--hyp", path],
                           capture_output=True, text=True)
        same = sum(a.split() == b.split() for a, b in zip(txt, hyps["nemo"]))
        results[name] = {"score": r.stdout.strip() or r.stderr.strip()[-300:], "identical_to_nemo": f"{same}/{len(files)}"}
        print(name, results[name])
    json.dump(results, open(os.path.join(out_dir, "parity.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
