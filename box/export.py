#!/usr/bin/env python
"""Export a NeMo EncDecCTCModelBPE checkpoint to ONNX (fp32 + int8) plus web assets.

    python export.py /home/rani_beat/small/s5_e1.nemo out/navya-5m

Writes to the output directory:
    model.fp32.onnx   encoder + CTC head, inputs (audio_signal[B,80,T], length[B]) -> logprobs[B,T',V+1]
    model.int8.onnx   onnxruntime quantize_dynamic copy (int8 MatMul weights, activations quantised at run time)
    model.w8.onnx     weight-only int8 (int8 MatMul + Conv weights, fp32 compute); what the web page serves as "int8"
    tokenizer.model   SentencePiece model (for the Python parity check)
    vocab.json        list of pieces, index = token id; blank id = len(vocab)
    meta.json         preprocessor settings + model facts the front end needs
Run with the system NeMo python for the export, then the venv python for quantisation
(build.sh does both).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def export(nemo_path: str, out_dir: str, max_seconds: float = 64) -> None:
    import torch
    import nemo.collections.asr as nemo_asr

    os.makedirs(out_dir, exist_ok=True)
    model = nemo_asr.models.ASRModel.restore_from(nemo_path, map_location="cpu")
    model.eval()
    model.preprocessor.featurizer.dither = 0.0
    cfg = model.cfg

    class Wrapper(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.encoder = m.encoder
            self.decoder = m.decoder

        def forward(self, audio_signal: Any, length: Any) -> Any:
            enc, enc_len = self.encoder(audio_signal=audio_signal, length=length)
            logits = self.decoder.decoder_layers(enc).transpose(1, 2)
            return torch.log_softmax(logits, dim=-1), enc_len

    model.encoder.freeze()
    model.decoder.freeze()
    try:
        from nemo.core.classes import typecheck
        typecheck.set_typecheck_enabled(False)
    except Exception:
        pass
    from nemo.utils.export_utils import replace_for_export
    try:
        replace_for_export(model)
    except Exception as e:
        print("replace_for_export skipped:", e)
    # Relative positional table baked into the graph. NeMo sizes it from mel frames (2*5000-1 rows, 5 MB);
    # it only needs to cover encoder frames, so size it for max_seconds of audio. Longer audio must be
    # chunked by the caller (the web page and parity script chunk at 60 s).
    mel_frames = int(max_seconds * cfg.preprocessor.sample_rate / int(cfg.preprocessor.window_stride * cfg.preprocessor.sample_rate)) + 1
    enc_frames = mel_frames // cfg.encoder.subsampling_factor + 2
    if hasattr(model.encoder.pos_enc, "pe"):
        del model.encoder.pos_enc.pe
    model.encoder.pos_enc.extend_pe(enc_frames, "cpu")
    model.encoder.max_audio_length = mel_frames

    w = Wrapper(model).eval()
    T = 800
    x = torch.randn(1, cfg.preprocessor.features, T)
    L = torch.tensor([T], dtype=torch.int64)
    fp32 = os.path.join(out_dir, "model.fp32.onnx")
    with torch.no_grad():
        ref, _ = w(x, L)
        kwargs = dict(
            input_names=["audio_signal", "length"],
            output_names=["logprobs", "encoded_lengths"],
            dynamic_axes={"audio_signal": {0: "B", 2: "T"}, "length": {0: "B"},
                          "logprobs": {0: "B", 1: "T_out"}, "encoded_lengths": {0: "B"}},
            opset_version=17,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(w, (x, L), fp32, dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(w, (x, L), fp32, **kwargs)
    # inline any external data so the file is self contained
    import onnx
    m = onnx.load(fp32)
    onnx.save(m, fp32)
    np_ref = ref.numpy()

    # tokenizer + vocab
    tok = model.tokenizer
    sp = tok.tokenizer  # sentencepiece.SentencePieceProcessor
    with open(os.path.join(out_dir, "tokenizer.model"), "wb") as f:
        f.write(sp.serialized_model_proto())
    vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    assert vocab == list(cfg.decoder.vocabulary), "decoder vocabulary differs from tokenizer"
    json.dump(vocab, open(os.path.join(out_dir, "vocab.json"), "w"), ensure_ascii=False)

    p = cfg.preprocessor
    n_params = sum(t.numel() for t in model.encoder.parameters()) + sum(t.numel() for t in model.decoder.parameters())
    meta = {
        "source": os.path.abspath(nemo_path),
        "params": n_params,
        "d_model": cfg.encoder.d_model,
        "n_layers": cfg.encoder.n_layers,
        "subsampling_factor": cfg.encoder.subsampling_factor,
        "vocab_size": len(vocab),
        "blank_id": len(vocab),
        "sample_rate": p.sample_rate,
        "n_mels": p.features,
        "n_fft": p.n_fft,
        "win_length": int(p.window_size * p.sample_rate),
        "hop_length": int(p.window_stride * p.sample_rate),
        "preemph": 0.97,
        "log_zero_guard": 2 ** -24,
        "normalize": p.normalize,
        "std_eps": 1e-5,
        "mel_norm": "slaney",
        "max_seconds": max_seconds,
    }
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)

    # save mel filterbank exactly as NeMo built it, so numpy/JS reuse the same matrix
    import numpy as np
    fb = model.preprocessor.featurizer.fb.squeeze(0).numpy().astype(np.float32)  # [80, 257]
    np.save(os.path.join(out_dir, "melfb.npy"), fb)
    np.savez(os.path.join(out_dir, "export_check.npz"), x=x.numpy(), ref=np_ref)
    print("exported", fp32, "params", n_params)


def weight_only_int8(src: str, dst: str, min_size: int = 4096) -> None:
    """int8 weights + per-channel fp32 scales, DequantizeLinear in front of each MatMul/Conv.
    Activations and arithmetic stay fp32, so every runtime (ORT CPU, ORT Web WASM) computes the same thing
    and accuracy stays at fp32 level; the download is ~4x smaller than fp32."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    uses: dict[str, int] = {}
    for n in g.node:
        for i in n.input:
            uses[i] = uses.get(i, 0) + 1
    dq_nodes: list[Any] = []
    count = 0
    for n in g.node:
        if n.op_type == "MatMul":
            wname, axis = n.input[1], 1        # [in, out]: one scale per output column
        elif n.op_type == "Conv":
            wname, axis = n.input[1], 0        # [out, in/groups, k]: one scale per output channel
        else:
            continue
        if wname not in inits or uses.get(wname) != 1:
            continue
        w = numpy_helper.to_array(inits[wname])
        if w.size < min_size or (n.op_type == "MatMul" and w.ndim != 2):
            continue
        red = tuple(i for i in range(w.ndim) if i != axis)
        scale = (np.abs(w).max(axis=red) / 127.0).astype(np.float32)
        scale[scale == 0] = 1.0
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        g.initializer.remove(inits[wname])
        g.initializer.extend([numpy_helper.from_array(q, wname + "_q"), numpy_helper.from_array(scale, wname + "_s")])
        dq_nodes.append(helper.make_node("DequantizeLinear", [wname + "_q", wname + "_s"], [wname], axis=axis,
                                         name=wname + "_dq"))
        count += 1
    old = list(g.node)
    del g.node[:]
    g.node.extend(dq_nodes + old)
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print(f"weight-only int8: {count} weight tensors quantised")


def quantize(out_dir: str) -> None:
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import quantize_dynamic, QuantType
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32 = os.path.join(out_dir, "model.fp32.onnx")
    pre = os.path.join(out_dir, "model.pre.onnx")
    int8 = os.path.join(out_dir, "model.int8.onnx")
    try:
        quant_pre_process(fp32, pre, skip_symbolic_shape=True)
        src = pre
    except Exception as e:
        print("pre-process skipped:", e)
        src = fp32
    quantize_dynamic(src, int8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"],
                     extra_options={"MatMulConstBOnly": True})
    if os.path.exists(pre):
        os.remove(pre)
    w8 = os.path.join(out_dir, "model.w8.onnx")
    weight_only_int8(fp32, w8)
    chk = np.load(os.path.join(out_dir, "export_check.npz"))
    feeds = {"audio_signal": chk["x"], "length": np.array([chk["x"].shape[2]], dtype=np.int64)}
    for path in (fp32, int8, w8):
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        out = s.run(None, feeds)[0]
        print(os.path.basename(path), "%.2f MB" % (os.path.getsize(path) / 1e6),
              "max|diff| vs torch", float(np.abs(out - chk["ref"]).max()),
              "argmax agree", float((out.argmax(-1) == chk["ref"].argmax(-1)).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["export", "quantize"])
    ap.add_argument("out_dir")
    ap.add_argument("--nemo")
    ap.add_argument("--max-seconds", type=float, default=64)
    a = ap.parse_args()
    if a.stage == "export":
        export(a.nemo, a.out_dir, a.max_seconds)
    else:
        quantize(a.out_dir)
