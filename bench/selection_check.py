"""M6: is arm selection overfitted to the held-out set every screen has been judged on?

Over a hundred arms have been compared on the same 329k-token wt2 valid set. This check splits that set in
half: a delta measured on half A decides keep/kill, the same arm's delta on half B confirms it. The
statistic is the fraction of verdicts that flip, plus the correlation between the two half-deltas.

    python -m bench.selection_check --arms ctrl grad aug_c0.25 bnd_a0.5 --seeds 2 --steps 200
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from bench.rule_screen import RUNGS, run
from trainer.eval import heldout_batches

POLICIES = {
    "ctrl": {},
    "grad": {"rule": "grad"},
    "aug_c0.06": {"rule": "aug", "grad_c": 0.06},
    "aug_c0.25": {"rule": "aug", "grad_c": 0.25},
    "bnd_a0.5": {"boundary": (0.5, 0.25, "gauss")},
    "bnd_a1.0": {"boundary": (1.0, 0.25, "gauss")},
}

OUT = "logs/selection_check.json"


def verdicts(rows, key="val"):
    """Per-policy mean delta against ctrl on one half; keep = beats ctrl by more than the gate."""
    ctrl = [r for r in rows if r["policy"] == "ctrl"]
    out = {}
    for r in rows:
        pol = r["policy"]
        if pol == "ctrl":
            continue
        base = np.mean([c[key] for c in ctrl if c["seed"] == r["seed"]] or [c[key] for c in ctrl])
        out.setdefault(pol, []).append(r[key] - base)
    return {p: float(np.mean(d)) for p, d in out.items()}


def check(rows, gate=0.05):
    va, vb = verdicts(rows, "val_a"), verdicts(rows, "val_b")
    full = verdicts(rows, "val")
    pols = sorted(va)
    a = [va[p] for p in pols]
    b = [vb[p] for p in pols]
    flips = [p for p in pols if (va[p] < -gate) != (vb[p] < -gate)]
    r = float(np.corrcoef(a, b)[0, 1]) if len(pols) > 2 and np.std(a) and np.std(b) else float("nan")
    return {
        "policies": pols,
        "delta_a": a,
        "delta_b": b,
        "delta_full": [full[p] for p in pols],
        "gate": gate,
        "flips": flips,
        "flip_rate": len(flips) / len(pols),
        "r_half": r,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(POLICIES), choices=sorted(POLICIES))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    ap.add_argument("--gate", type=float, default=0.05)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rung = RUNGS[a.rung]
    batches = heldout_batches(a.val, 32, rung.train.batch_size, rung.model.ctx)
    rows = []
    for pol in a.arms:
        spec = POLICIES[pol]
        for seed in range(a.seeds):
            res = run(
                rung,
                seed,
                a.steps,
                spec.get("rule", "adam"),
                a.train,
                batches,
                dev,
                grad_c=spec.get("grad_c"),
                boundary=spec.get("boundary"),
                split=True,
            )
            rows.append({"policy": pol, **{k: res[k] for k in ("seed", "val", "val_a", "val_b", "sec")}})
            print(
                "%-10s seed %d  full %.4f  a %.4f  b %.4f  %.0fs"
                % (pol, seed, res["val"], res["val_a"], res["val_b"], res["sec"]),
                flush=True,
            )
    res = check(rows, a.gate)
    print("r_half %.3f   flip_rate %.2f   flips %s" % (res["r_half"], res["flip_rate"], res["flips"]))
    print("policy      delta_full   delta_a   delta_b")
    for i, pol in enumerate(res["policies"]):
        print("%-11s %+9.4f %+9.4f %+9.4f" % (pol, res["delta_full"][i], res["delta_a"][i], res["delta_b"][i]))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, **res}, f)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
