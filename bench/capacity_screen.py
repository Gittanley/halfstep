"""Capacity at a fixed token budget: does a bigger rung buy loss when the tokens are the same?

This is the plan's P4/P6 question, and it is the one that decides whether the 66M rung (22.5 h/epoch) is
worth running at all. Every arm sees the same number of tokens per seed, so the comparison is capacity,
not compute-per-token waste.

Steps per rung are derived from the budget, not hand-set, so a rung change cannot silently change the
token count. Paired seeds: every rung starts from the same seed and draws the same data order.

Run: python -m bench.capacity_screen --rungs micro small reference --tokens 8.6e6 --seeds 3 \\
         --train data/shards_wt2 --val data/shards_wt2_valid
"""
import argparse
import time

import numpy as np
import torch

from bench.qat_screen import paired
from bench.qat_screen import run_arm as qat_run_arm
from trainer.configs import LADDER, REFERENCE
from trainer.eval import heldout_batches

RUNGS = {r.name: r for r in LADDER}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", nargs="+", default=["micro", "small", "reference"],
                    choices=[*sorted(RUNGS), "wide66M"])
    ap.add_argument("--tokens", type=float, default=8.6e6)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    ap.add_argument("--wide", action="store_true",
                    help="also run a 66M rung (d=768, 12 heads, ffn 3072)")
    args = ap.parse_args()

    if args.wide:
        base = REFERENCE.model
        wide = type(base)(**{**base.__dict__, "d": 768, "heads": 12, "ffn": 3072})
        RUNGS["wide66M"] = type(REFERENCE)("wide66M", wide, REFERENCE.cost, REFERENCE.train,
                                   "capacity probe only")
        if "wide66M" not in args.rungs:
            args.rungs.append("wide66M")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    steps = {n: int(args.tokens // (RUNGS[n].train.batch_size * RUNGS[n].train.seq_len))
             for n in args.rungs}
    print("budget %.2fM tokens; %s" % (args.tokens / 1e6,
          "  ".join("%s %d steps (%d tok/step)" % (n, steps[n],
                    RUNGS[n].train.batch_size * RUNGS[n].train.seq_len) for n in args.rungs)), flush=True)

    results = {n: [] for n in args.rungs}
    for seed in range(args.seeds):
        for n in args.rungs:
            rung = RUNGS[n]
            ev = heldout_batches(args.val, 8, rung.train.batch_size, rung.train.seq_len)
            t = time.perf_counter()
            r = qat_run_arm(rung, seed, steps[n], "ternary+int8", args.train, ev, device)
            results[n].append(r["val"])
            print("  seed %d %-9s val %.4f  train_last %.4f  %6.0f tok/s  (%4.0fs)"
                  % (seed, n, r["val"], r["train_last"], r["tok_s"], time.perf_counter() - t),
                  flush=True)

    print("\nheld-out loss at a fixed %.2fM tokens:" % (args.tokens / 1e6), flush=True)
    for n in args.rungs:
        v = np.array(results[n])
        line = "  %-9s mean %.4f  min %.4f  max %.4f" % (n, v.mean(), v.min(), v.max())
        if n != args.rungs[0]:
            diffs, sd, se = paired(results[args.rungs[0]], results[n])
            line += "   paired vs %s: mean %+.4f sd %.4f se %.4f" % (args.rungs[0], diffs.mean(), sd, se)
        print(line, flush=True)
    print("\nHeld-out loss only. Equal tokens, equal seeds, equal data order.", flush=True)


if __name__ == "__main__":
    main()
