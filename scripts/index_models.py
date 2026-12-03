#!/usr/bin/env python3
"""Rebuild site/models/index.json from the model folders (each holds meta.json + ONNX files)."""
import json
import os
import sys
from typing import Any


def build_index(root: str) -> list[dict[str, Any]]:
    """Read every <root>/<name>/meta.json and return the model list, sorted by parameter count."""
    models: list[dict[str, Any]] = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        meta_path = os.path.join(d, "meta.json")
        if not os.path.isfile(meta_path):
            continue
        meta = json.load(open(meta_path))
        label = "Navya-" + name.split("-", 1)[1].upper() if "-" in name else name
        models.append({
            "id": name,
            "label": label,
            "params": meta["params"],
            "d_model": meta["d_model"],
            "n_layers": meta["n_layers"],
            "checkpoint": os.path.basename(meta["source"]),
            "files": {p: os.path.getsize(os.path.join(d, f"model.{p}.onnx")) for p in ("w8", "int8", "fp32")
                      if os.path.exists(os.path.join(d, f"model.{p}.onnx"))},
        })
        # optional Nepali n-gram LM next to the model (lm.json holds file name and decoding weights)
        lmj = os.path.join(d, "lm.json")
        if os.path.isfile(lmj):
            lm = json.load(open(lmj))
            lm["bytes"] = os.path.getsize(os.path.join(d, lm["file"]))
            models[-1]["lm"] = lm
    models.sort(key=lambda m: m["params"])
    return models


def main(root: str) -> None:
    models = build_index(root)
    json.dump({"models": models}, open(os.path.join(root, "index.json"), "w"), indent=1)
    print("index.json:", ", ".join(f"{m['label']} ({m['checkpoint']})" for m in models))


if __name__ == "__main__":
    main(sys.argv[1])
