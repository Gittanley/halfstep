"""Base-3 radix packing vs the exporter's 4-codes-per-byte: what the ternary payload really costs.

The exporter spends 2 bits per ternary weight (4 codes per uint8) and then zlib-9's the lot. A trit only
needs log2(3) = 1.585 bits, so 5 trits fit in one uint8 (3**5 = 243 states). This tool prices that:

  * 4-per-byte   -- what trainer/export.py writes today
  * 5-per-byte   -- base-3 radix packing, same trits, no zlib change
  * entropy      -- H(p) of the code distribution, the floor ANS/rANS would reach (Duda 2009)

Measured on the real checkpoint codes, zlib-9 applied to both packings, so the comparison is apples to
apples and the last column is the remaining gap to information theory.
"""

from __future__ import annotations

import math
import zlib

import numpy as np
import torch

BITS_PER_TRIT = math.log2(3.0)


def ternarise(w):
    """Exactly the exporter's rule: row gamma = mean|w|, code = round(w/gamma) clipped to {-1,0,1}."""
    gamma = np.abs(w).mean(axis=1, keepdims=True)
    return np.clip(np.round(w / gamma), -1, 1).astype(np.int8)


def pack4(code):
    q = (code[:, 0::4] + 1).astype(np.uint8)
    for i in range(1, 4):
        q |= (code[:, i::4] + 1).astype(np.uint8) << (2 * i)
    return q.tobytes()


def pack5(code):
    """5 trits per byte, base-3 radix, row-major over the flat code stream."""
    flat = (code.ravel() + 1).astype(np.uint32)  # 0,1,2
    pad = (-flat.size) % 5
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint32)])
    f = flat.reshape(-1, 5)
    out = f[:, 0] + 3 * f[:, 1] + 9 * f[:, 2] + 27 * f[:, 3] + 81 * f[:, 4]
    return out.astype(np.uint8).tobytes()


def entropy_bytes(code):
    """H(p) in bytes per weight from the measured trit histogram."""
    p = np.array([np.mean(code == v) for v in (-1, 0, 1)])
    h = -sum(pi * math.log2(pi) for pi in p if pi > 0)
    return h / 8.0, p


def measure(w, label):
    code = ternarise(w)
    z4 = len(zlib.compress(pack4(code), 9))
    z5 = len(zlib.compress(pack5(code), 9))
    e, p = entropy_bytes(code)
    n = code.size
    rows = {
        "weights": n,
        "entropy MiB": e * n / 2**20,
        "5-per-byte MiB": n * 0.2 / 2**20,
        "zlib4 MiB": z4 / 2**20,
        "zlib5 MiB": z5 / 2**20,
        "zlib5 vs zlib4": z5 / z4,
        "zlib5 vs entropy": (z5 / 2**20) / (e * n / 2**20),
        "p0": float(p[1]),
    }
    print(
        "%s %r p0=%.3f  entropy %.2f MiB | 5/byte %.2f | zlib4 %.2f | zlib5 %.2f  (=%.3fx zlib4, %.2fx entropy)"
        % (
            label,
            tuple(w.shape),
            rows["p0"],
            rows["entropy MiB"],
            rows["5-per-byte MiB"],
            rows["zlib4 MiB"],
            rows["zlib5 MiB"],
            rows["zlib5 vs zlib4"],
            rows["zlib5 vs entropy"],
        )
    )
    return rows


def main():
    sd = torch.load("ck.pt-090000.pt", map_location="cpu", weights_only=False)
    tot4 = tot5 = tote = 0.0
    nw = 0
    for k, v in sd["model"].items():
        if not (k.endswith(".weight") and v.ndim == 2 and k not in ("emb.weight", "pos.weight")):
            continue
        w = v.detach().cpu().numpy().astype(np.float64)
        r = measure(w, k)
        tot4 += r["zlib4 MiB"]
        tot5 += r["zlib5 MiB"]
        tote += r["entropy MiB"]
        nw += r["weights"]
    print(
        "\nblocks total: %d weights  zlib4 %.2f MiB | zlib5 %.2f MiB (-%.2f) | entropy %.2f MiB"
        % (nw, tot4, tot5, tot4 - tot5, tote)
    )
    print(
        "at 1.60 bits/weight the 29.6M payload would be %.2f MiB; base-3 spends %.2f bits/weight before zlib"
        % (nw * 1.60 / 8 / 2**20, 1.6)
    )
    ok = tot5 < tot4
    print(
        "VERDICT %s: base-3 packing %s"
        % ("PASS" if ok else "FAIL", "shrinks the payload" if ok else "does not shrink it")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
