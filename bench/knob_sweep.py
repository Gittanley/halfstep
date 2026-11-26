"""A designed 2-knob Latin-hypercube sweep: the dense table the inverse problem needs.

The banked rows hold 2 rows on each varied knob value while a 0.008-nat read needs 11
(`bench/knob_fit.py`). This module buys the missing rows on purpose: `n` points spread evenly over
two knobs of ONE rule, so every point is a real grid cell rather than a by-product of a rule screen.

    python -u -m bench.knob_sweep --tag grad_bnd --points 16 --seeds 2 --steps 500

Each point is recorded into `logs/arms.jsonl` with its full knob vector, and the raw rows into
`logs/knob_sweep_<tag>.json`. Cache first: a setting already paid for is reused, never re-bought.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from bench import control_cache
from bench.knob_table import record
from bench.noise_floor import heldout_batches
from bench.qat_guard import boundary_ok
from bench.rule_screen import RUNGS, run

# Ranges are (lo, hi) in the knob's own units. Anchors are chosen so that lo or hi is a setting the
# repo has already measured alone: a sweep whose endpoints are unknown quantities cannot be checked.
PAIRS = {
    "grad_bnd": {"grad_c": (0.0, 0.50), "bnd_a": (0.10, 1.00)},
    "bnd_hi": {"bnd_a": (0.50, 2.00), "bnd_s": (0.02, 0.30)},
    "bnd_s": {"bnd_a": (0.10, 1.00), "bnd_s": (0.01, 0.30)},
    "lr_c": {"lr_scale": (0.50, 2.00), "grad_c": (0.0, 0.50)},
}
FIXED_A = 0.5
FIXED_S = 0.05


def lhs(n: int, k: int, seed: int = 0) -> np.ndarray:
    """n points in the unit cube, one stratified coordinate per column (Latin hypercube)."""
    gen = np.random.default_rng(seed)
    out = np.empty((n, k))
    for j in range(k):
        out[:, j] = (gen.permutation(n) + gen.random(n)) / n
    return out


def points(tag: str, n: int, seed: int = 0) -> list[dict]:
    """Knob dicts for one table: the two swept knobs, everything else at the shipped default."""
    names = list(PAIRS[tag])
    u = lhs(n, len(names), seed)
    out = []
    for row in u:
        kw = {}
        for j, name in enumerate(names):
            lo, hi = PAIRS[tag][name]
            kw[name] = float(lo + (hi - lo) * row[j])
        out.append(kw)
    return out


def knobs_for(kw: dict, args) -> dict:
    """The full knob vector of one swept point, in the shape `record` wants."""
    a = kw.get("bnd_a", FIXED_A)
    s = kw.get("bnd_s", FIXED_S)
    return {
        "rung": args.rung,
        "train": args.train,
        "steps": args.steps,
        "batch": RUNGS[args.rung].train.batch_size,
        "seq": RUNGS[args.rung].model.ctx,
        "rule": args.rule,
        "qat_on": True,
        "thresh": 0.5,
        "lr_scale": kw.get("lr_scale", 1.0),
        "grad_c": kw.get("grad_c"),
        "grad_b": None,
        "boundary": [round(a, 4), round(s, 4), "gauss"],
        "diag_every": 0,
        "band": 0.25,
        "deterministic": args.deterministic,
        "sketch_k": 0,
        "acts": False,
    }


DEAD_KNOBS = {"grad_c": ("grad", "aug")}  # RuleAdamW ignores c unless the rule reads g


def check_live(tag: str, rule: str) -> None:
    """A swept knob the active rule never reads measures noise: refuse before paying for the table."""
    dead = [k for k in PAIRS[tag] if k in DEAD_KNOBS and rule not in DEAD_KNOBS[k]]
    if dead:
        raise ValueError(
            "sweeping %s under rule=%s is a dead knob: %s reads only %s"
            % (", ".join(dead), rule, ", ".join(dead), "/".join(DEAD_KNOBS[dead[0]]))
        )


def sweep(args, cache, rung, eval_batches) -> list[dict]:
    rows = []
    # `--at` re-measures explicit points (the confirmation arm of a located optimum), LHS otherwise
    pts = json.loads(args.at) if args.at else points(args.tag, args.points, args.seed)
    if not args.at:
        check_live(args.tag, args.rule)
    bad = [q for q in pts if not boundary_ok(q.get("bnd_a", 0.5))]
    if bad:
        # trainer/qat.py::ternary_boundary raises above 1, and the points are paid for one at a time
        raise ValueError("bnd_a must be in [0, 1] (the boundary multiplier turns negative above 1): %r" % (bad,))
    for i, kw in enumerate(pts):
        knobs = knobs_for(kw, args)
        t0 = time.perf_counter()
        vals = []
        for seed in range(args.seeds):
            sig = control_cache.signature(
                **{**{k: knobs[k] for k in control_cache.KEY_FIELDS if k in knobs}, "seed": seed}
            )
            if sig in cache:
                row = cache[sig]
            else:
                row = run(
                    rung,
                    seed,
                    args.steps,
                    args.rule,
                    args.train,
                    eval_batches,
                    args.device,
                    grad_c=knobs["grad_c"],
                    boundary=tuple(knobs["boundary"]),
                    lr_scale=knobs["lr_scale"],
                    acts=False,
                )
                if args.cache:
                    control_cache.put(cache, sig, row, args.cache)
            vals.append(row["val"])
            rows.append(
                {
                    "point": i,
                    "seed": seed,
                    **{k: knobs[k] for k in knobs},
                    "val": row["val"],
                    "sec": row["sec"],
                    "tok_per_s": knobs["steps"] * knobs["batch"] * knobs["seq"] / max(row["sec"], 1e-9),
                }
            )
        print(
            "pt %2d %-28s val %.4f  (%.0f s)"
            % (i, json.dumps({k: round(v, 4) for k, v in kw.items()}), float(np.mean(vals)), time.perf_counter() - t0),
            flush=True,
        )
    return rows


def append(rows: list[dict], path: str = "logs/arms.jsonl") -> int:
    """Add the swept rows to the design matrix, one JSON object per line."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(record(**r), sort_keys=True) + "\n")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="grad_bnd", choices=sorted(PAIRS))
    ap.add_argument("--points", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="LHS design seed, not a training seed")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--rule", default="adam", choices=["adam", "grad", "aug"])
    ap.add_argument("--rung", default="micro", choices=sorted(RUNGS))
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--valid", default="data/shards_wt2_valid")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache", default="logs/controls.json")
    ap.add_argument("--at", default=None, help="explicit points as JSON; skips the LHS design")
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rung = RUNGS[a.rung]
    eval_batches = heldout_batches(a.valid, 32, rung.train.batch_size, rung.model.ctx)
    cache = control_cache.load(a.cache) if a.cache else {}
    t0 = time.perf_counter()
    rows = sweep(a, cache, rung, eval_batches)
    out = a.out or f"logs/knob_sweep_{a.tag}.json"
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_text(json.dumps({"tag": a.tag, "steps": a.steps, "rows": rows}, indent=1), encoding="utf-8")
    n = append(rows)
    print("wrote %s and %d rows to logs/arms.jsonl  (%.1f min)" % (out, n, (time.perf_counter() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
