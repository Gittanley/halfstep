"""bench/noise_floor.py -- how different are two runs that differ only in seed?

This is the instrument every later comparison is measured against. Determinism makes repeated
runs of the SAME seed bit-identical, so what remains here is genuine seed spread: different
initial weights and different data order.

Reported:
  final      the loss at the last step (a single batch, so it is a noisy estimator)
  last{k}    the mean of the last k step losses (the estimator to prefer)
  spread     max - min across seeds, in loss units
  std        sample standard deviation across seeds

An arm comparison is only worth running if the effect it is looking for is several times larger
than `std`. Otherwise the treatment is inside the seed noise.

    python -m bench.noise_floor --rung micro --shards data/shards_probe --steps 500 --seeds 5
"""
import argparse
import json
import statistics
import sys

import torch

from trainer import determinism
from trainer.configs import get
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import make_optimizer, run
from trainer.model import TinyLM
from trainer.sources import ShardSource


def one(rung, shard_dir, steps, seed, tail=50, device="cuda", eval_batches=None):
    torch.manual_seed(seed)
    model = TinyLM(rung.model).to(device)
    shards = Shards(shard_dir)
    cfg = rung.train.__class__(**{**rung.train.__dict__, "total_steps": steps})
    opt = make_optimizer(model, cfg)
    hist, _, _ = run(model, shards, cfg, log_every=steps, source=ShardSource(shards, seed=seed),
                     opt=opt)
    losses = [r["loss"] for r in hist]
    row = {"seed": seed,
           "final": losses[-1],
           "tail_mean": statistics.fmean(losses[-min(tail, len(losses)):]),
           "first": losses[0]}
    if eval_batches:
        row["eval"] = eval_loss(model, eval_batches)
    return row


def summarise(rows, tail):
    finals = [r[tail] for r in rows]
    return {"n": len(rows),
            "mean": statistics.fmean(finals),
            "std": statistics.stdev(finals) if len(finals) > 1 else 0.0,
            "min": min(finals),
            "max": max(finals),
            "spread": max(finals) - min(finals)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--shards", default="data/shards_probe")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--tail", type=int, default=50)
    ap.add_argument("--eval-shards", default=None,
                    help="held-out shard dir; adds an eval metric, which is the one to trust")
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("no GPU; this measurement is about GPU behaviour", file=sys.stderr)
        return 1
    determinism.enable()

    rung = get(args.rung)
    batches = (heldout_batches(args.eval_shards, args.eval_batches,
                                rung.train.batch_size, rung.train.seq_len)
               if args.eval_shards else None)
    rows = []
    for seed in range(args.seeds):
        r = one(rung, args.shards, args.steps, seed, tail=args.tail, eval_batches=batches)
        rows.append(r)
        print("seed %d  first %.4f  final %.4f  tail%d %.4f%s"
              % (seed, r["first"], r["final"], args.tail, r["tail_mean"],
                 "  eval %.4f" % r["eval"] if batches else ""))

    key = "tail_mean"
    s_final = summarise(rows, "final")
    s_tail = summarise(rows, key)
    s_eval = summarise(rows, "eval") if batches else None
    print("\n%d seeds x %d steps (rung %s)" % (len(rows), args.steps, rung.name))
    print("  final loss : mean %.4f  std %.4f  spread %.4f" %
          (s_final["mean"], s_final["std"], s_final["spread"]))
    print("  tail%-4d    : mean %.4f  std %.4f  spread %.4f" %
          (args.tail, s_tail["mean"], s_tail["std"], s_tail["spread"]))
    if s_eval:
        print("  HELD-OUT eval: mean %.4f  std %.4f  spread %.4f   <- the metric to use"
              % (s_eval["mean"], s_eval["std"], s_eval["spread"]))
        print("  variance reduction vs tail: %.1fx"
              % (s_tail["std"] / max(1e-9, s_eval["std"])))
    print("  tokens seen per run: %.2fM" % (args.steps * rung.train.batch_size
                                            * rung.train.seq_len / 1e6))

    blob = {"rung": rung.name, "steps": args.steps, "tail": args.tail,
            "rows": rows, "final": s_final, "tail_mean": s_tail, "eval": s_eval}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(blob, f, indent=1)
        print("  wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
