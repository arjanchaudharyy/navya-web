# ARPA (token LM, tokens = chr(id+100)) -> compact binary for the browser.
# Layout: "NLM1", u32 order, then per order n: u32 count, u16 keys[count*n] (sorted), i16 prob[count] (log10*1000), i16 bo[count] if n<order
import struct
import sys

import numpy as np

SPECIAL = {"<unk>": 60000, "<s>": 60001, "</s>": 60002}


def tok(s: str) -> int:
    return SPECIAL[s] if s in SPECIAL else ord(s) - 100


Gram = tuple[tuple[int, ...], float, float]


def read_arpa(src: str) -> tuple[int, dict[int, list[Gram]]]:
    """Parse an ARPA file into (order, {n: [(token ids, log10 prob, log10 backoff)]})."""
    grams: dict[int, list[Gram]] = {}
    order = 0
    cur = 0
    for line in open(src, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("\\") and line.endswith("-grams:"):
            cur = int(line[1:line.index("-")]); order = max(order, cur); grams[cur] = []; continue
        if not cur or not line or line.startswith("\\"):
            continue
        f = line.split("\t"); p = float(f[0]); ws = f[1].split(" "); bo = float(f[2]) if len(f) > 2 else 0.0
        grams[cur].append((tuple(tok(w) for w in ws), p, bo))
    return order, grams


def pack(src: str, dst: str) -> tuple[int, dict[int, int]]:
    """Write the binary LM to dst. Returns the order and the n-gram count for each order."""
    order, grams = read_arpa(src)
    with open(dst, "wb") as out:
        out.write(b"NLM1" + struct.pack("<I", order))
        for n in range(1, order + 1):
            g = sorted(grams[n]); out.write(struct.pack("<I", len(g)))
            out.write(np.array([k for x in g for k in x[0]], dtype="<u2").tobytes())
            out.write(np.clip(np.round(np.array([x[1] for x in g]) * 1000), -32768, 32767).astype("<i2").tobytes())
            if n < order:
                out.write(np.clip(np.round(np.array([x[2] for x in g]) * 1000), -32768, 32767).astype("<i2").tobytes())
    return order, {n: len(grams[n]) for n in grams}


if __name__ == "__main__":
    order, counts = pack(sys.argv[1], sys.argv[2])
    print("PACKED", order, counts)
