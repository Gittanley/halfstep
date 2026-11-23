"""Falsifier F2: does a second pass over the same 12M tokens buy what the loss law predicts?

The loss law in bench/scaling.py has two candidate data exponents and they disagree about repetition by a
factor of two. At the reference rung on TinyStories the grid is 12.0M -> 24.0M tokens, i.e. one pass over a
fixed 12M-token subset against two passes over that same subset:

  beta 0.35 (fitted, pocket-chinchilla)  predicts  -0.066 nats
  log-linear (constant nats per doubling) predicts  -0.147 nats

Both arms get their own full cosine over their own step count, so this measures "more passes at the same
data" and not "a longer schedule". The second pass replays the SAME batches in the same order, which is what
a real multi-epoch run does; epochs are not shuffled here on purpose, because the question is the marginal
value of repeated tokens, not the best way to shuffle them.

One seed decides (seed spread is ~0.02, the readings are 0.081 apart). A second seed is only worth paying
for if the measurement lands within 0.03 of either prediction.

Run: python -u -m bench.repeat_probe --passes 1 2 --seeds 1
Cost at the reference rung, integer path, batch 8 x 512: ~17.5 min for pass 1, ~35 min for pass 2.
"""

import argparse
import time
from dataclasses import replace

import numpy as np
import torch

from bench.qat_screen import paired
from trainer.configs import LADDER
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import lr_at, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat

RUNGS = {r.name: r for r in LADDER}
VAL_BATCHES = None
PREDICTIONS = {1: 0.0, 2: -0.066, 4: -0.147}
BATCH, SEQ = 8, 512


def draw_pass(shards, steps, seed):
    """One pass of (steps x BATCH x SEQ) tokens. Same seed = same batches, so passes replay the stream."""
    gen = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(steps):
        x, y = shards.batch(BATCH, SEQ, gen)
        xs.append(np.asarray(x, dtype=np.uint16))
        ys.append(np.asarray(y, dtype=np.uint16))
    return np.concatenate(xs).reshape(-1), np.concatenate(ys).reshape(-1)


def run_arm(rung, seed, data, passes, device):
    x_all, y_all = data
    steps = data_steps(data) * passes
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = rung.train
    over = {"checkpoint": True, "int_gemm": True, "int_dw": True, "int_head": True}
    model = TinyLM(replace(rung.model, **over)).to(device)
    apply_qat(model, "token")
    cfg = type(cfg)(**{**cfg.__dict__, "batch_size": BATCH, "total_steps": steps})
    opt = make_optimizer(model, cfg)
    flat = BATCH * SEQ
    t0 = time.perf_counter()
    losses = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        k = (step % (steps // passes)) * flat
        xb = torch.from_numpy(x_all[k : k + flat].reshape(BATCH, SEQ).astype(np.int64))
        yb = torch.from_numpy(y_all[k : k + flat].reshape(BATCH, SEQ).astype(np.int64))
        losses.append(train_step(model, opt, (xb, yb), cfg)["loss"])
    dt = time.perf_counter() - t0
    val = eval_loss(model, VAL_BATCHES, device)
    return {"val": val, "tok_s": steps * flat / dt, "loss": float(np.mean(losses[-50:]))}


def data_steps(data):
    return data[0].size // (BATCH * SEQ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="reference", choices=sorted(RUNGS))
    ap.add_argument("--passes", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--steps-per-pass", type=int, default=2929)
    ap.add_argument("--train", default="data/shards_full")
    ap.add_argument("--val", default="data/shards_valid")
    args = ap.parse_args()

    global VAL_BATCHES  # noqa: PLW0603  (built once from argv; each arm scores the same tokens)
    VAL_BATCHES = heldout_batches(args.val, 8, BATCH, SEQ)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rung = RUNGS[args.rung]
    print(
        "%s: %d steps per pass (%.1fM tokens), passes %s, %d seed(s), int path batch %d x %d"
        % (
            args.rung,
            args.steps_per_pass,
            args.steps_per_pass * BATCH * SEQ / 1e6,
            args.passes,
            args.seeds,
            BATCH,
            SEQ,
        ),
        flush=True,
    )
    data = draw_pass(Shards(args.train), args.steps_per_pass, seed=0)
    print("  drew %.1fM tokens once; passes replay this stream" % (data[0].size / 1e6), flush=True)

    results = {p: [] for p in args.passes}
    for seed in range(args.seeds):
        for passes in args.passes:
            t = time.perf_counter()
            r = run_arm(rung, seed, data, passes, device)
            results[passes].append(r["val"])
            print(
                "  seed %d %d pass(es) val %.4f  train_last %.4f  %5.0f tok/s  (%4.1f min)"
                % (seed, passes, r["val"], r["loss"], r["tok_s"], (time.perf_counter() - t) / 60),
                flush=True,
            )

    one = results[args.passes[0]]
    print("\nheld-out loss:", flush=True)
    for passes in args.passes:
        v = np.array(results[passes])
        print("  %d pass(es) mean %.4f  min %.4f  max %.4f" % (passes, v.mean(), v.min(), v.max()))
    for passes in args.passes[1:]:
        diffs, sd, se = paired(one, results[passes])
        print(
            "  %d pass(es) paired vs %d: mean %+.4f sd %.4f se %.4f   (law predicts %+.3f,"
            " log-linear %+.3f)"
            % (passes, args.passes[0], diffs.mean(), sd, se, PREDICTIONS.get(passes, float("nan")), -0.147),
            flush=True,
        )


if __name__ == "__main__":
    main()
