"""M1: is the loss curvature aligned with weight magnitude? Four measurements say MSE-optimal scales lose.

`gamma* = sum|w|/n_nonzero` is 15% better in reconstruction MSE and worse in validation (1.5042 -> 3.7277).
If H_ii tracked w^2, a magnitude-weighted quantiser would be right and these would agree; they do not, so
measure the alignment directly on the recorded gradient dump.

    python -m bench.quant_law --dump data/ste_dump.npz
"""

from __future__ import annotations

import argparse
import json

import numpy as np

OUT = "logs/quant_law.json"


def corr_rows(path="data/ste_dump.npz"):
    d = np.load(path)
    w, g, tid = d["w"], d["g"], d["tensor"]
    rows = []
    for t in np.unique(tid):
        m = tid == t
        ww, gg = w[m].astype(float), g[m].astype(float)
        if ww.std() == 0 or gg.std() == 0:
            continue
        rows.append(
            {
                "tensor": int(t),
                "corr_w2_g2": float(np.corrcoef(ww**2, gg**2)[0, 1]),
                "corr_abs": float(np.corrcoef(np.abs(ww), np.abs(gg))[0, 1]),
                "mean_w2": float(np.mean(ww**2)),
                "mean_g2": float(np.mean(gg**2)),
                "n": int(m.sum()),
            }
        )
    return rows


def summary(rows):
    a = np.array([r["corr_w2_g2"] for r in rows])
    b = np.array([r["corr_abs"] for r in rows])
    return {
        "tensors": len(rows),
        "mean_corr_w2_g2": float(a.mean()),
        "median_corr_w2_g2": float(np.median(a)),
        "min_corr_w2_g2": float(a.min()),
        "max_corr_w2_g2": float(a.max()),
        "mean_corr_abs": float(b.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="data/ste_dump.npz")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rows = corr_rows(a.dump)
    s = summary(rows)
    print(
        "corr(w^2, g^2): mean %+.3f  median %+.3f  range %+.3f..%+.3f  (gate mean >= +0.300)"
        % (s["mean_corr_w2_g2"], s["median_corr_w2_g2"], s["min_corr_w2_g2"], s["max_corr_w2_g2"])
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"summary": s, "rows": rows}, f)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
