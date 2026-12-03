"""Tests for the small build scripts: scripts/index_models.py, lm/pack_lm.py and serve.py."""
import json
import os
import struct
import subprocess
import sys
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

import index_models
import pack_lm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- scripts/index_models.py ---------------------------------------------------------------------
def make_model(root: Path, name: str, params: int, files: tuple[str, ...] = ("w8", "fp32"),
               lm: Optional[dict[str, Any]] = None) -> None:
    d = root / name
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"params": params, "d_model": 128, "n_layers": 12,
                                             "source": f"/home/x/{name}.nemo"}))
    for i, p in enumerate(files):
        (d / f"model.{p}.onnx").write_bytes(b"\0" * (100 + i))
    if lm:
        (d / "lm.bin").write_bytes(b"\0" * 42)
        (d / "lm.json").write_text(json.dumps({"file": "lm.bin", **lm}))


def test_build_index_sorts_labels_and_sizes(tmp_path: Path) -> None:
    make_model(tmp_path, "navya-30m", 30_000_000)
    make_model(tmp_path, "navya-5m", 5_000_000, files=("w8", "int8", "fp32"), lm={"alpha": 0.5})
    (tmp_path / "notes").mkdir()  # no meta.json: skipped
    models = index_models.build_index(str(tmp_path))
    assert [m["id"] for m in models] == ["navya-5m", "navya-30m"]
    small = models[0]
    assert small["label"] == "Navya-5M"
    assert small["checkpoint"] == "navya-5m.nemo"
    assert small["files"] == {"w8": 100, "int8": 101, "fp32": 102}
    assert small["lm"] == {"file": "lm.bin", "alpha": 0.5, "bytes": 42}
    assert "lm" not in models[1]


def test_label_without_dash(tmp_path: Path) -> None:
    make_model(tmp_path, "custom", 1)
    assert index_models.build_index(str(tmp_path))[0]["label"] == "custom"


def test_committed_index_matches_model_folder() -> None:
    with open(os.path.join(ROOT, "site/models/index.json")) as f:
        committed = json.load(f)["models"]
    assert index_models.build_index(os.path.join(ROOT, "site/models")) == committed


# --- lm/pack_lm.py -------------------------------------------------------------------------------
ARPA = """\\data\\
ngram 1=4
ngram 2=2

\\1-grams:
-1.0\t<s>\t-0.3
-0.5\t</s>
-0.7\td\t-0.2
-0.9\te\t-0.1

\\2-grams:
-0.25\t<s> d
-0.4\td e

\\end\\
"""


def test_tok_maps_specials_and_offsets_ids() -> None:
    assert pack_lm.tok("<s>") == 60001
    assert pack_lm.tok("</s>") == 60002
    assert pack_lm.tok("<unk>") == 60000
    assert pack_lm.tok(chr(100 + 7)) == 7


def test_pack_writes_documented_layout(tmp_path: Path) -> None:
    src, dst = tmp_path / "t.arpa", tmp_path / "t.bin"
    src.write_text(ARPA, encoding="utf-8")
    order, counts = pack_lm.pack(str(src), str(dst))
    assert order == 2 and counts == {1: 4, 2: 2}
    b = dst.read_bytes()
    assert b[:4] == b"NLM1"
    assert struct.unpack_from("<I", b, 4)[0] == 2
    off = 8
    # unigrams: sorted keys, probs, backoffs (log10 * 1000)
    n = struct.unpack_from("<I", b, off)[0]; off += 4
    assert n == 4
    keys = np.frombuffer(b, "<u2", n, off); off += 2 * n
    probs = np.frombuffer(b, "<i2", n, off); off += 2 * n
    bos = np.frombuffer(b, "<i2", n, off); off += 2 * n
    assert keys.tolist() == [0, 1, 60001, 60002]  # d=0, e=1, <s>, </s>
    assert probs.tolist() == [-700, -900, -1000, -500]
    assert bos.tolist() == [-200, -100, -300, 0]
    # bigrams (top order): keys in pairs, probs, no backoffs
    n = struct.unpack_from("<I", b, off)[0]; off += 4
    assert n == 2
    keys = np.frombuffer(b, "<u2", 2 * n, off); off += 4 * n
    probs = np.frombuffer(b, "<i2", n, off); off += 2 * n
    assert keys.tolist() == [0, 1, 60001, 0]
    assert probs.tolist() == [-400, -250]
    assert off == len(b)


def test_pack_cli(tmp_path: Path) -> None:
    src, dst = tmp_path / "t.arpa", tmp_path / "t.bin"
    src.write_text(ARPA, encoding="utf-8")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "lm/pack_lm.py"), str(src), str(dst)],
                       capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "PACKED 2 {1: 4, 2: 2}"
    assert dst.stat().st_size == 8 + (4 + 4 * 2 * 3) + (4 + 2 * 2 * 2 + 2 * 2)


# --- serve.py ------------------------------------------------------------------------------------
@pytest.fixture
def server() -> Iterator[str]:
    p = subprocess.Popen([sys.executable, os.path.join(ROOT, "serve.py"), "0"], stdout=subprocess.PIPE, text=True)
    try:
        assert p.stdout is not None
        line = p.stdout.readline()
        yield "http://localhost:" + line.rsplit(":", 1)[1].strip()
    finally:
        p.terminate()
        p.wait(10)


def test_serve_sends_isolation_headers_and_types(server: str) -> None:
    with urllib.request.urlopen(server + "/index.html", timeout=10) as r:
        assert r.status == 200
        assert r.headers["Cross-Origin-Opener-Policy"] == "same-origin"
        assert r.headers["Cross-Origin-Embedder-Policy"] == "require-corp"
        assert r.headers["Cache-Control"] == "no-cache"
    with urllib.request.urlopen(server + "/vendor/ort-wasm-simd-threaded.wasm", timeout=10) as r:
        assert r.headers["Content-Type"] == "application/wasm"
    with urllib.request.urlopen(server + "/navya.js", timeout=10) as r:
        assert r.headers["Content-Type"].startswith("text/javascript")
