"""Three-window screening: does the SHAPE of the gap beat its last value?

The current screen reads one number at step K -- the mean loss over the last TAIL
steps -- and predicts the full-run paired delta to 0.032 nats. The proposal here is
to read three windows inside those first K steps and let their pattern carry the
signal: a gap that is already widening at K/3 is a different arm from one that only
appeared at the end.

Measured on the banked runs (bench/trajectory.py::runs/pairs), leave-one-pair-out.

CLI: python -m bench.windows
"""

from __future__ import annotations

import collections
import itertools
import json
import pathlib

import numpy as np

from bench.trajectory import TAIL, pairs, runs, target

KS = (200, 300, 400)


def window_means(curve, k, n=3):
    """Mean loss in each of n equal windows of the first k steps."""
    w = np.asarray(curve[:k], dtype=float)
    edges = np.linspace(0, len(w), n + 1).astype(int)
    return [float(w[lo:hi].mean()) for lo, hi in zip(edges[:-1], edges[1:], strict=True)]


def tail_mean(curve, k):
    w = np.asarray(curve[:k], dtype=float)
    return float(w[-TAIL:].mean())


def feats_single(a, c, k):
    return [1.0, tail_mean(a["curve"], k) - tail_mean(c["curve"], k)]


def feats_windows(a, c, k):
    wa, wc = window_means(a["curve"], k), window_means(c["curve"], k)
    d = [x - y for x, y in zip(wa, wc, strict=True)]
    return [1.0, *d]


def loo(X, y, lam=1e-3):
    """Ridge leave-one-out. Column 0 is the intercept and is left unscaled, because a constant
    column has sd 0 and standardising it amplifies float noise into the design."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    pred = []
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        mu, sd = X[keep, 1:].mean(0), X[keep, 1:].std(0) + 1e-12
        Xs = np.column_stack([np.ones(len(y)), (X[:, 1:] - mu) / sd])
        w = np.linalg.solve(Xs[keep].T @ Xs[keep] + lam * np.eye(X.shape[1]), Xs[keep].T @ y[keep])
        pred.append(float(Xs[i] @ w))
    return np.array(pred)


def gap_curve(ps, n=7):
    """Mean paired gap in n equal windows of a full run, over the pairs with a real gap."""
    rows = []
    for idx in range(n):
        vals = []
        for _, _, a, c in ps:
            true = target(a) - target(c)
            if true > -0.03:  # only arms the gate would keep
                continue
            wa, wc = window_means(a["curve"], len(a["curve"]), n), window_means(c["curve"], len(c["curve"]), n)
            vals.append(wa[idx] - wc[idx])
        rows.append({"window": idx, "n": len(vals), "mean_gap": float(np.mean(vals)) if vals else float("nan")})
    return rows


def seed_sensitivity(rs=None, gate=0.05, band=0.05):
    """How many seeds does the gate actually need?

    For every arm with three paired seeds, take each 1- and 2-seed subset, and ask
    whether it would make the same keep/kill call as the three-seed mean. The
    headline number is the subset of arms whose true delta is inside one gate width
    of the threshold, because those are the arms a screen can get wrong.
    """
    rs = rs or runs()
    by = collections.defaultdict(dict)
    for r in rs:
        by[(r["file"], r["label"])][r["seed"]] = target(r)
    out = {"gate": gate, "n_arms": 0, "within_gate": 0, "rows": []}
    buckets = {1: [0, 0, []], 2: [0, 0, []], 3: [0, 0, []]}
    marg = {1: [0, 0, []], 2: [0, 0, []]}
    for f in sorted({r["file"] for r in rs}):
        ctrl = [lab for lab in {r["label"] for r in rs if r["file"] == f}
                if "adam" in lab and "bnd" not in lab]
        if not ctrl:
            continue
        cl = sorted(ctrl)[0]
        for lab in sorted({r["label"] for r in rs if r["file"] == f}):
            if lab == cl:
                continue
            A, C = by[(f, lab)], by[(f, cl)]
            seeds = sorted(set(A) & set(C))
            if len(seeds) < 3:
                continue
            d = [A[s] - C[s] for s in seeds]
            full = float(np.mean(d))
            out["n_arms"] += 1
            near = abs(full) < band
            out["within_gate"] += int(near)
            for n in (1, 2, 3):
                for comb in itertools.combinations(range(len(d)), n):
                    est = float(np.mean([d[i] for i in comb]))
                    ok = int((est <= -gate) == (full <= -gate))
                    buckets[n][0] += ok
                    buckets[n][1] += 1
                    buckets[n][2].append(abs(est - full))
                    if near and n < 3:
                        marg[n][0] += ok
                        marg[n][1] += 1
                        marg[n][2].append(abs(est - full))
    for n in (1, 2, 3):
        out["rows"].append({"n": n, "agree": buckets[n][0] / buckets[n][1],
                            "trials": buckets[n][1], "err": float(np.mean(buckets[n][2]))})
    out["near_gate"] = [{"n": n, "agree": marg[n][0] / marg[n][1], "trials": marg[n][1],
                         "err": float(np.mean(marg[n][2]))} for n in (1, 2) if marg[n][1]]
    return out


def main():
    ps = pairs()
    y = np.array([target(a) - target(c) for _, _, a, c in ps])
    out = {"pairs": len(ps), "target_sd": float(np.std(y)), "protocols": [], "gap_curve": gap_curve(ps)}
    for k in KS:
        # Window slopes are exact linear combinations of the three means and were measured
        # to add nothing (identical MAE and p90), so they are not carried.
        for name, fn in (("single", feats_single), ("windows", feats_windows)):
            X = np.array([fn(a, c, k) for _, _, a, c in ps])
            pred = loo(X, y)
            out["protocols"].append(
                {
                    "k": k,
                    "protocol": name,
                    "features": X.shape[1],
                    "mae": float(np.mean(np.abs(pred - y))),
                    "p90": float(np.percentile(np.abs(pred - y), 90)),
                    "corr": float(np.corrcoef(pred, y)[0, 1]),
                }
            )
    out["seeds"] = seed_sensitivity()
    pathlib.Path("logs").mkdir(exist_ok=True)
    pathlib.Path("logs/windows.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"pairs {out['pairs']}  target sd {out['target_sd']:.4f}")
    for r in out["protocols"]:
        print(
            f"  K {r['k']:3d}  {r['protocol']:8s} feats {r['features']:2d}  mae {r['mae']:.4f}  "
            f"p90 {r['p90']:.4f}  corr {r['corr']:.3f}"
        )
    s = out["seeds"]
    print(f"seeds: {s['n_arms']} arms, {s['within_gate']} with |delta| < {s['gate']}")
    for r in s["rows"]:
        print(f"  n {r['n']}  wrong call {1 - r['agree']:.3f}  mean |est-full| {r['err']:.4f}  "
              f"trials {r['trials']}")
    for r in s["near_gate"]:
        print(f"  near gate  n {r['n']}  wrong call {1 - r['agree']:.3f}  err {r['err']:.4f}  "
              f"trials {r['trials']}")
    print("gap curve over kept arms (window mean of arm minus control):")
    for r in out["gap_curve"]:
        print(f"  w{r['window']}  n {r['n']:3d}  gap {r['mean_gap']:+.4f}")


if __name__ == "__main__":
    main()
