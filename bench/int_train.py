"""bench/int_train.py -- integer stack vs float reference, on identical real batches.

Both models see the same tokens in the same order. The float model is the same architecture, so the
difference isolates quantisation.

Read the result carefully:
  * single seeds, so the gap is ONE draw, not an estimate of a distribution. The measured seed
    spread at this scale (Task N) is far larger than any difference this will show, so no quality
    claim follows from a number here.
  * the integer path is SLOW on purpose right now: numpy plus host-side transfers per GEMM. Its
    purpose is to prove the arithmetic end to end on real data, not to hit the schedule. The
    projected 2.85 h/epoch assumes kernels driven from device memory, which is the next build.

    python -m bench.int_train --steps 200 --batch 8 --seq 64
"""
import argparse
import time

import numpy as np
import torch

from trainer.data import Shards
from trainer.intmlp import AdamW, IntMLP, model_torch, torch_step


def batches(shard_dir, n, batch, seq, seed=0):
    sh = Shards(shard_dir)
    gen = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y = sh.batch(batch, seq, gen)
        out.append((x.astype(np.int64), y.astype(np.int64)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="data/shards_probe")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=40)
    args = ap.parse_args(argv)

    data = batches(args.shards, args.steps, args.batch, args.seq)
    toks_per_step = args.batch * args.seq

    m = IntMLP(args.vocab, args.d, seed=0)
    opt = AdamW(m.params, lr=args.lr)
    int_hist = []
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(data):
        loss = m.loss_and_grad(x, y)
        opt.step()
        m.after_step()
        int_hist.append(loss)
        if i % args.log_every == 0:
            print("int   step %4d  loss %7.4f" % (i, loss))
    int_s = time.perf_counter() - t0

    mt = model_torch(args.vocab, args.d, seed=0)
    ot = torch.optim.AdamW(mt.parameters(), lr=args.lr)
    float_hist = []
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(data):
        loss = torch_step(mt, ot, x, y)
        float_hist.append(loss)
        if i % args.log_every == 0:
            print("float step %4d  loss %7.4f" % (i, loss))
    float_s = time.perf_counter() - t0

    n = len(data)
    print("\nlast-20 mean: integer %.4f   float %.4f   gap %+.4f"
          % (np.mean(int_hist[-20:]), np.mean(float_hist[-20:]) + 0.0,
             np.mean(int_hist[-20:]) - np.mean(float_hist[-20:])))
    print("first-5 mean : integer %.4f   float %.4f"
          % (np.mean(int_hist[:5]), np.mean(float_hist[:5])))
    print("throughput   : integer %6.0f tok/s (%.1f ms/step)   float %6.0f tok/s (%.1f ms/step)"
          % (n * toks_per_step / int_s, 1000 * int_s / n,
             n * toks_per_step / float_s, 1000 * float_s / n))
    print("tokens seen  : %.2fM per model" % (n * toks_per_step / 1e6))
    print("\nSingle seed each: the gap above is one draw. Seed spread measured at this scale is "
          "larger than the gap, so this is an arithmetic check, not a quality result.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
