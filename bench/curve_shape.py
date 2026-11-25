"""A4: does the curve's shape, fitted on a prefix, beat "assume the last value persists"?

The screening harness already predicts a run's tail from its first K steps with a ridge on curve
features (bench/trajectory.py, MAE 0.032 at K=200). A parametric law is the stronger claim: the whole
curve is `L(t) = a + b*t**-p` (the power form beat the exponential 0.1892 vs 0.3354 rmse in
bench/decay_law.py), so a prefix fixes (a, b, p) and the tail follows by extrapolation.

    python -m bench.curve_shape --out logs/curve_shape.json
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib

import numpy as np

from bench.decay_law import SKIP, power_fit

TAIL = 25
CUTS = (25, 50, 100, 200, 400)
OUT = "logs/curve_shape.json"


def prefix_pred(curve, k, total=None):
    """Fit the power law on the first k steps and read it at the end of the run."""
    y = np.asarray(curve[:k], dtype=float)
    if y.size < 8:
        return float("nan")
    fit = power_fit(np.arange(1, y.size + 1), y)
    return float(fit["a"] + fit["b"] * (total or len(curve)) ** -fit["p"])


def curves(paths=None):
    out = []
    for path in paths or sorted(glob.glob("logs/rule_*.json")):
        if pathlib.Path(path).stem in SKIP:
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        for label, runs in d.get("runs", {}).items():
            for r in runs:
                c = r.get("curve") or []
                if len(c) >= CUTS[-1]:
                    out.append({"file": pathlib.Path(path).stem, "label": label, "curve": c})
    return out


def table(rows, cuts=CUTS):
    """MAE of the shape law against the persistence baseline, per prefix length."""
    out = []
    for k in cuts:
        law, persist = [], []
        for r in rows:
            c = np.asarray(r["curve"], dtype=float)
            target = float(c[-TAIL:].mean())
            law.append(prefix_pred(c, k, len(c)) - target)
            persist.append(float(c[:k].mean()) - target)
        law = np.asarray(law)
        persist = np.asarray(persist)
        out.append(
            {
                "k": k,
                "n": int(law.size),
                "law_mae": float(np.mean(np.abs(law))),
                "persist_mae": float(np.mean(np.abs(persist))),
                "law_bias": float(law.mean()),
            }
        )
    return out


def paired_delta(rows, k):
    """The screened quantity is a delta, and a shared bias cancels in it."""
    by = {}
    for r in rows:
        by.setdefault((r["file"], r["label"]), []).append(r)
    out = []
    for (f, lab), rs in by.items():
        ctrl = by.get((f, "adam"))
        if not ctrl or lab == "adam":
            continue
        law, true = [], []
        for a, b in zip(rs, ctrl, strict=False):
            law.append(prefix_pred(a["curve"], k, len(a["curve"])) - prefix_pred(b["curve"], k, len(b["curve"])))
            true.append(np.mean(a["curve"][-TAIL:]) - np.mean(b["curve"][-TAIL:]))
        if law:
            out.append(float(np.mean(law)) - float(np.mean(true)))
    d = np.asarray(out)
    return {"k": k, "n": int(d.size), "paired_mae": float(np.mean(np.abs(d))), "paired_bias": float(d.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rows = curves()
    t = table(rows)
    print("runs %d" % len(rows))
    for r in t:
        print(
            "k=%-4d n=%-4d shape law %.4f | persistence %.4f | bias %+.4f"
            % (r["k"], r["n"], r["law_mae"], r["persist_mae"], r["law_bias"])
        )
    pr = [paired_delta(rows, k) for k in CUTS]
    for r in pr:
        print(
            "k=%-4d paired delta n=%-3d shape law %.4f | bias %+.4f"
            % (r["k"], r["n"], r["paired_mae"], r["paired_bias"])
        )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"rows": t, "paired": pr}, f)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
