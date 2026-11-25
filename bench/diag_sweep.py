"""A diag sweep designed for variance: the knobs the telemetry channels respond to, 2 seeds, 200 steps.

The 18-run diag_gym set varies the RULE, so a channel like x_hi (fraction of coordinates above the
searched rule's crossover) barely moves between arms and nothing can be correlated with it. This sweep
varies c, a and s instead -- the three settings the census and flip channels are sensitive to -- so a
mechanism test has variance to read. Cost: 10 policies x 2 seeds x 200 steps, ~12 min on the 4 GB card.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from bench import control_cache
from bench.rule_screen import RUNGS, run
from trainer import determinism
from trainer.eval import heldout_batches

OUT = "logs/diag_sweep.json"

POLICIES = [
    ("ctrl", {"rule": "adam"}),
    ("grad", {"rule": "grad"}),
    ("aug_c0.06", {"rule": "aug", "grad_c": 0.06}),
    ("aug_c0.25", {"rule": "aug", "grad_c": 0.25}),
    ("aug_c0.5", {"rule": "aug", "grad_c": 0.5}),
    ("bnd_a0.25", {"rule": "adam", "boundary": (0.25, 0.05, "gauss")}),
    ("bnd_a0.5", {"rule": "adam", "boundary": (0.5, 0.05, "gauss")}),
    ("bnd_a1.0", {"rule": "adam", "boundary": (1.0, 0.05, "gauss")}),
    ("bnd_wide", {"rule": "adam", "boundary": (0.5, 0.25, "gauss")}),
    ("grad_bnd_a0.5", {"rule": "grad", "boundary": (0.5, 0.05, "gauss")}),
]


def sweep(args, cache, rung, eval_batches):
    rows = []
    for name, kw in POLICIES:
        t0 = time.perf_counter()
        vals = []
        for seed in range(args.seeds):
            sig = control_cache.signature(
                rung=args.rung,
                train=args.train,
                steps=args.steps,
                seed=seed,
                rule=kw["rule"],
                qat_on=True,
                thresh=0.5,
                lr_scale=1.0,
                grad_c=kw.get("grad_c"),
                grad_b=None,
                boundary=kw.get("boundary"),
                diag_every=args.diag_every,
                band=0.25,
                deterministic=args.deterministic,
                sketch_k=args.sketch,
                acts=True,
            )
            if sig in cache:
                row = cache[sig]
            else:
                row = run(
                    rung,
                    seed,
                    args.steps,
                    kw["rule"],
                    args.train,
                    eval_batches,
                    args.device,
                    grad_c=kw.get("grad_c"),
                    boundary=kw.get("boundary"),
                    diag_every=args.diag_every,
                    sketch_k=args.sketch,
                    acts=True,
                )
                if args.cache:
                    control_cache.put(cache, sig, row, args.cache)
            vals.append(row["val"])
            rows.append({"policy": name, "seed": seed, **row})
        print("%-14s val %.4f  (%.0f s)" % (name, float(np.mean(vals)), time.perf_counter() - t0), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", choices=sorted(RUNGS))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--diag-every", type=int, default=25)
    ap.add_argument("--sketch", type=int, default=32)
    ap.add_argument("--cache", default="logs/controls.json")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    print(determinism.enable())
    cache = control_cache.load(args.cache) if args.cache else {}
    rung = RUNGS[args.rung]
    eval_batches = heldout_batches("data/shards_wt2_valid", 32, rung.train.batch_size, rung.model.ctx)
    rows = sweep(args, cache, rung, eval_batches)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"policies": POLICIES, "rows": rows}, f)
    print("wrote %s (%d rows)" % (args.out, len(rows)))


if __name__ == "__main__":
    main()
