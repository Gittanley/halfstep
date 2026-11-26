"""Does an additive model's blind spot hide a telemetry interaction? (T23.3 follow-up)

The positive-control suite measured ridge/gam power at 0.00 on an interaction shape while ridge2
(pairwise products) scores 0.88. Every telemetry null in this repo was read with an additive model.
This asks the same leave-one-ARM-out question with explicit pairwise products over a fixed, pre-declared
set of physical aggregates, so the answer is not contaminated by target peeking.

    PYTHONPATH=. python -m bench.tel_pairs --db logs/diag_gym_all.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

# Pre-declared before looking at any target: the aggregates the write-ups quote, one per physical story.
AGG = (
    "x_hi",  # early trust-ratio tail
    "sr",  # ||m||/||sqrt(v)||
    "gtail",  # clip reach
    "p_ent",  # prediction entropy
    "fb",  # signed ternary flip balance
    "flip",  # mean flip rate
    "dw_spread",  # widest update spread over groups
    "h_std0",  # residual stream width at block 0
)


def load(path: str) -> list[dict]:
    runs = json.loads(Path(path).read_text(encoding="utf-8"))["runs"]
    out = []
    for r in runs:
        rows = r["diag"]
        rec = {"label": r["label"], "val": float(r["val"])}
        vals = []
        for name in AGG:
            keys = [k for k in rows[0] if k.startswith(name)]
            col = np.array([np.nanmean([row[k] for k in keys]) for row in rows], dtype=float)
            tail = np.nanmean(col[-3:])
            vals.append(tail)
        rec["x"] = np.array(vals, dtype=float)
        out.append(rec)
    ctrl = float(np.mean([r["val"] for r in out if r["label"] == "adam"]))
    for r in out:
        r["y"] = r["val"] - ctrl
    return out


def expand(X: np.ndarray, pairs: bool) -> np.ndarray:
    if not pairs:
        return X
    P = np.stack([X[:, i] * X[:, j] for i, j in itertools.combinations(range(X.shape[1]), 2)], axis=1)
    return np.concatenate([X, P], axis=1)


def ridge_fit(Z: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    return np.linalg.solve(A, Z.T @ y)


def arm_loo(runs: list[dict], pairs: bool, lam: float = 1.0) -> float:
    X = np.stack([r["x"] for r in runs])
    y = np.array([r["y"] for r in runs])
    labels = np.array([r["label"] for r in runs])
    errs = []
    for lab in sorted(set(labels)):
        hold = labels == lab
        keep = ~hold
        mu, sd = X[keep].mean(0), X[keep].std(0) + 1e-12
        Zk = expand((X[keep] - mu) / sd, pairs)
        Zh = expand((X[hold] - mu) / sd, pairs)
        w = ridge_fit(Zk, y[keep], lam)
        errs += list(np.abs(Zh @ w - y[hold]))
    return float(np.mean(errs))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="logs/diag_gym_all.json")
    ap.add_argument("--out", default="logs/tel_pairs.json")
    args = ap.parse_args(argv)
    runs = load(args.db)
    res = {"n": len(runs), "arms": len({r["label"] for r in runs}), "by_lam": {}}
    print(f"n={res['n']} arms={res['arms']} features={len(AGG)} pairs={len(AGG) * (len(AGG) - 1) // 2}")
    print(f"{'lam':>6} {'additive':>9} {'+pairs':>9}  (leave-one-ARM-out MAE, lower is better)")
    for lam in (0.1, 1.0, 10.0, 100.0):
        a = arm_loo(runs, False, lam)
        b = arm_loo(runs, True, lam)
        res["by_lam"][str(lam)] = {"additive": a, "pairs": b}
        print(f"{lam:6.1f} {a:9.4f} {b:9.4f}")
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
