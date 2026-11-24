"""A gymnasium for the run-outcome predictor.

Two questions, both asked because the metadata surrogate in bench/surrogate.py came back null while the
curve surrogate in bench/trajectory.py worked:

  1. Does the WEIGHT STATE (flip rate, mass near the +-0.5 gamma threshold, master norm, relative update)
     predict a run's endpoint better than the loss curve does, or does it add to it?
  2. Mechanism: does the mass near the threshold at step K order the gain the boundary surrogate produces?

Every arm is trained once, diagnostics sampled every 25 steps, so one gymnasium pass is ~22 min for 6 arms
x 3 seeds x 700 steps at the micro rung. Features are scalar aggregates (trainer/diag.py), so a 200-row
predictor is fitted by ridge, not by a neural net: a net needs more runs than one pass produces, and the
gymnasium is what makes those runs cheap to accumulate.

CLI: python -m bench.diag_gym collect | fit
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from bench.rule_screen import RUNGS, run
from trainer.diag import feature_names
from trainer.eval import heldout_batches

OUT = "logs/diag_gym.json"
ARMS = {
    "adam": {},
    "grad": {"rule": "grad"},
    "bnd0.05": {"boundary": (0.5, 0.05)},
    "bnd0.10": {"boundary": (0.5, 0.10)},
    "bnd0.25": {"boundary": (0.5, 0.25)},
    "grad_bnd0.05": {"rule": "grad", "boundary": (0.5, 0.05)},
}
TAIL = 25


def collect(
    arms=None,
    seeds=3,
    steps=700,
    diag_every=25,
    band=0.25,
    rung="micro",
    train="data/shards_wt2",
    val="data/shards_wt2_valid",
    device=None,
):
    import torch  # noqa: PLC0415

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    r = RUNGS[rung]
    batches = heldout_batches(val, 32, r.train.batch_size, r.model.ctx)
    runs = []
    for label in arms or list(ARMS):
        spec = ARMS[label]
        for seed in range(seeds):
            res = run(
                r,
                seed,
                steps,
                spec.get("rule", "adam"),
                train,
                batches,
                device,
                boundary=spec.get("boundary"),
                diag_every=diag_every,
                band=band,
            )
            res["label"] = label
            runs.append(res)
            print(f"  {label:14s} seed {seed} val {res['val']:.4f} {res['sec']:.0f}s", flush=True)
    pathlib.Path(OUT).write_text(json.dumps({"rung": rung, "runs": runs}), encoding="utf-8")
    return runs


def load(path=OUT):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["runs"]


def target(r):
    return float(np.mean(r["curve"][-TAIL:]))


def curve_feats(curve, k):
    w = np.array(curve[:k], dtype=float)
    tail = float(np.mean(w[-TAIL:]))
    slope = float(np.mean(w[-TAIL:]) - np.mean(w[-2 * TAIL : -TAIL])) / TAIL if k > 2 * TAIL else 0.0
    return [1.0, tail, slope, float(np.std(w[-TAIL:])), float(np.log(k))]


def diag_feats(r, k):
    rows = [d for d in r["diag"] if d["step"] < k]
    if not rows:
        rows = [r["diag"][0]]
    last = rows[-1]
    first = rows[0]
    span = max(last["step"] - first["step"], 1)
    f = [last[n] for n in feature_names()]
    f += [last.get("gn", 0.0), last["loss"]]
    f += [(last[n] - first[n]) / span for n in feature_names()]  # per-step drift
    return [1.0, *f]


def ridge_loo(X, y, lam=1.0, groups=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    pred = np.zeros_like(y)
    groups = groups if groups is not None else np.arange(len(y))
    for g in np.unique(groups):
        test = groups == g
        keep = ~test
        w = np.linalg.solve(X[keep].T @ X[keep] + lam * np.eye(X.shape[1]), X[keep].T @ y[keep])
        pred[test] = X[test] @ w
    return pred


def fit(path=OUT, ks=(50, 100, 200), lam=1.0):
    runs = load(path)
    labels = np.array([r["label"] for r in runs])
    y = np.array([target(r) for r in runs])
    print(f"runs {len(runs)}  arms {len(set(labels))}  target sd {np.std(y):.4f}")
    rows = []
    for k in ks:
        feats = {"curve": [curve_feats(r["curve"], k) for r in runs], "diag": [diag_feats(r, k) for r in runs]}
        feats["both"] = [a + b[1:] for a, b in zip(feats["curve"], feats["diag"], strict=True)]
        for name, rows_x in feats.items():
            X = np.array(rows_x, dtype=float)
            for how, groups in (("leave-run-out", None), ("leave-arm-out", labels)):
                p = ridge_loo(X, y, lam=lam, groups=groups)
                rows.append(
                    {
                        "k": k,
                        "model": name,
                        "cv": how,
                        "mae": float(np.mean(np.abs(p - y))),
                        "p90": float(np.percentile(np.abs(p - y), 90)),
                    }
                )
    for r in rows:
        print(f"  K {r['k']:3d} {r['model']:6s} {r['cv']:14s} mae {r['mae']:.4f} p90 {r['p90']:.4f}")
    return rows


def mechanism(path=OUT, k=100):
    """Does near-threshold mass at step k order the gain each arm produces?"""
    runs = load(path)
    ctrl = [target(r) for r in runs if r["label"] == "adam"]
    print(f"  control mean {np.mean(ctrl):.4f}  (n={len(ctrl)})")
    for label in dict.fromkeys(r["label"] for r in runs):
        arm = [r for r in runs if r["label"] == label]
        gain = float(np.mean([target(r) for r in arm]) - np.mean(ctrl))
        rows = [d for d in arm[0]["diag"] if d["step"] < k]
        near = float(np.mean([d["near"] for d in rows[-1:]] or [0.0]))
        flip = float(np.mean([d["flip"] for d in arm[0]["diag"][1:6]] or [0.0]))
        print(f"  {label:14s} gain {gain:+.4f}  near@{k} {near:.4f}  early flip {flip:.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "fit", "mechanism"])
    ap.add_argument("--arms", nargs="+", default=None, choices=sorted(ARMS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--diag-every", type=int, default=25)
    ap.add_argument("--band", type=float, default=0.25)
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--path", default=OUT)
    ap.add_argument("--k", type=int, default=100)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.arms, a.seeds, a.steps, a.diag_every, a.band, a.rung)
    elif a.cmd == "fit":
        fit(a.path)
    else:
        mechanism(a.path, a.k)


if __name__ == "__main__":
    main()
