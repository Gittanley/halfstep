"""Can an arm be stopped early and still be scored?

Every screening arm already logs its full loss curve, so the dataset is 75 runs
x 700 steps rather than 75 numbers. This asks the question a cheap screen needs:
at step K, how well does the curve so far predict the run's own final value, and
does it preserve the decision the gate would make?

Target: tail mean of the last 25 steps. Prediction: ridge on early-window
statistics, leave-one-run-out. Baselines: persistence (the tail mean at K) and
zero delta (assume the arm changes nothing).

CLI: python -m bench.trajectory
"""

from __future__ import annotations

import glob
import json
import math
import pathlib

import numpy as np

CUTS = (25, 50, 100, 200, 400, 600)
TAIL = 25


# Runs from a different corpus or rung land at a different loss level (TinyStories small sits ~0.12
# nats below wikitext-2 micro), and the predictor's feature is the curve's own level, so pooling them
# teaches corpus identity. They are separate pools until a normalised version is built.
SKIP = {"rule_ts_small"}

# The predictor's features are windows of the curve, so a run's length changes what "the first 400
# steps" means: in a 700-step run that is most of the run, in a 3000-step run it is the fast phase.
# Only one horizon is pooled, and the confirmations at 1335/3000 steps are excluded by it.
HORIZON = 700


def runs(pattern="logs/rule_*.json", horizon=HORIZON):
    out = []
    for f in sorted(glob.glob(pattern)):
        if pathlib.Path(f).stem in SKIP:
            continue
        d = json.load(open(f, encoding="utf-8"))  # noqa: SIM115
        for label, seeds in d["runs"].items():
            for r in seeds:
                curve = [float(x) for x in r["curve"]]
                if len(curve) != horizon:
                    continue
                out.append({"file": f, "label": label, "seed": r["seed"], "val": r.get("val"), "curve": curve})
    return out


def target(r):
    return float(np.mean(r["curve"][-TAIL:]))


def features(curve, k):
    w = np.array(curve[:k], dtype=float)
    tail = float(np.mean(w[-TAIL:]))
    slope = (float(np.mean(w[-TAIL:]) - np.mean(w[-2 * TAIL : -TAIL])) / TAIL
             if k > 2 * TAIL else 0.0)
    spread = float(np.std(w[-TAIL:]))
    return [1.0, tail, slope, spread, math.log(k)]


def ridge_loo(X, y, lam=1.0):
    preds = []
    for i in range(len(y)):
        keep = np.ones(len(y), dtype=bool)
        keep[i] = False
        w = np.linalg.solve(X[keep].T @ X[keep] + lam * np.eye(X.shape[1]), X[keep].T @ y[keep])
        preds.append(float(X[i] @ w))
    return np.array(preds)


def table(rs=None):
    rs = rs or runs()
    y = np.array([target(r) for r in rs])
    rows = []
    for k in CUTS:
        X = np.array([features(r["curve"], k) for r in rs])
        pred = ridge_loo(X, y)
        persist = np.array([float(np.mean(r["curve"][:k][-TAIL:])) for r in rs])
        rows.append(
            {
                "k": k,
                "ridge_mae": float(np.mean(np.abs(pred - y))),
                "persist_mae": float(np.mean(np.abs(persist - y))),
                "p90": float(np.percentile(np.abs(pred - y), 90)),
            }
        )
    return rows, y


def pairs(rs=None):
    """(file, label, arm run, control run) for every arm with an adam control."""
    rs = rs or runs()
    out = []
    for f in sorted({r["file"] for r in rs}):
        block = [r for r in rs if r["file"] == f]
        ctrl = sorted([r for r in block if "adam" in r["label"] and "bnd" not in r["label"]],
                      key=lambda r: r["seed"])
        if not ctrl:
            continue
        for label in sorted({r["label"] for r in block}):
            if label == ctrl[0]["label"]:
                continue
            arms = sorted([r for r in block if r["label"] == label], key=lambda r: r["seed"])
            out.extend((f, label, a, c) for a, c in zip(arms, ctrl, strict=False))
    return out


def delta_table(rs=None, k=200, gate=0.05):
    """Paired-delta error from the first k steps, which is what a gate reads."""
    ps = pairs(rs)
    trues, earlies = [], []
    for _, _, a, c in ps:
        trues.append(target(a) - target(c))
        earlies.append(float(np.mean(a["curve"][:k][-TAIL:])
                             - np.mean(c["curve"][:k][-TAIL:])))
    trues, earlies = np.array(trues), np.array(earlies)
    ok = int(np.sum((earlies <= -gate) == (trues <= -gate)))
    return {"n": len(ps), "mae": float(np.mean(np.abs(earlies - trues))),
            "p90": float(np.percentile(np.abs(earlies - trues), 90)),
            "kept": ok, "wins": int(np.sum(trues <= -gate))}


def decisions(rs=None, k=100, gate=0.05):
    """Does the early window keep the paired verdict each file's gate produced?"""
    rs = rs or runs()
    hits = total = 0
    for f in sorted({r["file"] for r in rs}):
        block = [r for r in rs if r["file"] == f]
        ctrl = [r for r in block if "adam" in r["label"] and "bnd" not in r["label"]]
        if not ctrl:
            continue
        for label in {r["label"] for r in block}:
            if label == ctrl[0]["label"]:
                continue
            arms = [r for r in block if r["label"] == label]
            for a, c in zip(sorted(arms, key=lambda r: r["seed"]), sorted(ctrl, key=lambda r: r["seed"]), strict=False):
                true = target(a) - target(c)
                early = float(np.mean(a["curve"][:k][-TAIL:])) - float(np.mean(c["curve"][:k][-TAIL:]))
                ok = (early <= -gate) == (true <= -gate)
                hits += ok
                total += 1
    return hits, total


def main():
    rs = runs()
    rows, y = table(rs)
    print(f"runs {len(rs)}  target spread (sd of tail mean) {float(np.std(y)):.4f}")
    for r in rows:
        print(
            f"  K {r['k']:4d}  ridge mae {r['ridge_mae']:.4f}  p90 {r['p90']:.4f}  persistence {r['persist_mae']:.4f}"
        )
    for k in (50, 100, 200, 400):
        d = delta_table(rs, k)
        print(f"  K {k:4d}  paired delta mae {d['mae']:.4f} p90 {d['p90']:.4f}  "
              f"decisions kept {d['kept']}/{d['n']} (true wins {d['wins']})")


if __name__ == "__main__":
    main()
