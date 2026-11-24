"""bench/sensitivity.py -- what is the smallest effect this design can actually detect?

The noise floor (bench/noise_floor.py) measures seed spread between independent runs. That is
the wrong number for comparing two arms, because arms should be PAIRED: same initialisation, same
data order, one thing changed. Pairing removes most of the spread, and the paired standard
deviation is what sets the resolution.

This measures the resolution directly, using a perturbation whose size we choose:

    arm A: lr
    arm B: lr * (1 + delta)

with identical model seed and identical data seed. Reported per delta:
  paired_std    std of (B_loss - A_loss) across seeds
  unpaired_std  std of all runs pooled, for comparison
  ratio         paired_std / unpaired_std
  mdd_2sigma    the smallest mean difference distinguishable from zero at 2 sigma, n seeds

If mdd_2sigma <= delta for the smallest delta tried, the design resolves that size of effect.
"""
import argparse
import json
import statistics

import torch

from trainer import determinism
from trainer.configs import get
from trainer.data import Shards
from trainer.loop import make_optimizer, run
from trainer.model import TinyLM
from trainer.sources import ShardSource


def one(rung, shard_dir, steps, seed, lr_scale=1.0, tail=50):
    torch.manual_seed(seed)
    model = TinyLM(rung.model).cuda()
    shards = Shards(shard_dir)
    cfg = rung.train.__class__(**{**rung.train.__dict__,
                                  "total_steps": steps,
                                  "lr": rung.train.lr * lr_scale})
    opt = make_optimizer(model, cfg)
    hist, _, _ = run(model, shards, cfg, log_every=steps,
                     source=ShardSource(shards, seed=seed), opt=opt)
    losses = [r["loss"] for r in hist]
    return statistics.fmean(losses[-min(tail, len(losses)):])


def paired(rung, shard_dir, steps, seeds, delta, tail=50):
    a, b = [], []
    for seed in range(seeds):
        a.append(one(rung, shard_dir, steps, seed, 1.0, tail))
        b.append(one(rung, shard_dir, steps, seed, 1.0 + delta, tail))
        print("  seed %d  A %.4f  B %.4f  diff %+0.4f" % (seed, a[-1], b[-1], b[-1] - a[-1]))
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    pooled = a + b
    paired_std = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    unpaired_std = statistics.stdev(pooled)
    n = len(diffs)
    mdd = 2.0 * paired_std / (n ** 0.5)
    return {"delta": delta, "seeds": n, "steps": steps,
            "A": a, "B": b, "diffs": diffs,
            "mean_diff": statistics.fmean(diffs),
            "paired_std": paired_std, "unpaired_std": unpaired_std,
            "ratio": paired_std / unpaired_std if unpaired_std else 0.0,
            "mdd_2sigma": mdd,
            "resolves": abs(statistics.fmean(diffs)) > mdd}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--shards", default="data/shards_probe")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--deltas", default="-0.1,-0.01")
    ap.add_argument("--tail", type=int, default=50)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    determinism.enable()
    rung = get(args.rung)
    out = []
    for d in [float(x) for x in args.deltas.split(",")]:
        print("delta %+.3f (lr x%.3f), %d seeds, %d steps"
              % (d, 1.0 + d, args.seeds, args.steps))
        r = paired(rung, args.shards, args.steps, args.seeds, d, args.tail)
        out.append(r)
        if args.out:  # every finished delta survives a later crash
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=1)
        print("  mean diff %+0.4f  paired_std %.4f  unpaired_std %.4f  ratio %.2f"
              % (r["mean_diff"], r["paired_std"], r["unpaired_std"], r["ratio"]))
        print("  smallest detectable at 2 sigma (n=%d): %.4f  -> %s"
              % (r["seeds"], r["mdd_2sigma"],
                 "RESOLVED" if r["resolves"] else "NOT RESOLVED"))
    if args.out:
        print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
