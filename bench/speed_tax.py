"""How much of the speed gap is host tax rather than CUDA kernels?

The integer stack measured 1.42-1.86x against torch eager on a 3-layer MLP, which is the argument for
writing fused kernels. Before that cost is paid, measure what torch itself gives away: torch.compile,
CUDA graphs, and the fused AdamW. If compile or graphs recover a large share, the fused kernel is
worth much less than the earlier ratio suggests.

Method: same model, same batches, median of REPS timed runs after WARM warmups. Ratios only; the host
is noisy, so a change under 5% is called noise.

Run: python -m bench.speed_tax [--rung reference] [--batch 8]
"""
import argparse
import statistics
import time

import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.loop import TrainCfg, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat
from trainer.sources import ShardSource

WARM, TIMED, REPS = 2, 5, 3


def timeit(model, opt, cfg, source, batch, seq, label):
    """Median of REPS timed runs of TIMED steps, both ends synchronised (trap 42)."""
    for _ in range(WARM):
        train_step(model, opt, source.next_batch(batch, seq), cfg)
    torch.cuda.synchronize()
    runs = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        for _ in range(TIMED):
            train_step(model, opt, source.next_batch(batch, seq), cfg)
        torch.cuda.synchronize()
        runs.append((time.perf_counter() - t0) / TIMED)
    ms = statistics.median(runs)
    print("%-22s %8.1f ms  %8.0f tok/s" % (label, ms * 1e3, batch * seq / ms), flush=True)
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    cfgm = get(args.rung).model
    tcfg = get(args.rung).train
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = TinyLM(cfgm).to(device)
    apply_qat(model, "token")
    cfg = TrainCfg(**{**tcfg.__dict__, "device": device})
    source = ShardSource(Shards("data/shards_full"), seed=1)

    eager = timeit(model, make_optimizer(model, cfg), cfg, source, args.batch, cfg.seq_len, "eager AdamW")

    fused = timeit(model, make_optimizer(model, TrainCfg(**{**cfg.__dict__, "opt": "adamw_fused"})),
                   cfg, source, args.batch, cfg.seq_len, "fused AdamW")

    try:
        compiled = torch.compile(model, mode="reduce-overhead")
        comp = timeit(compiled, make_optimizer(model, cfg), cfg, source, args.batch, cfg.seq_len,
                      "torch.compile")
    except Exception as exc:
        print("torch.compile failed: %s: %s" % (type(exc).__name__, exc), flush=True)
        comp = None

    for label, ms in (("fused AdamW", fused), ("torch.compile", comp)):
        if ms is not None and ms > 0:
            print("  %s / eager = %.3fx" % (label, eager / ms))


if __name__ == "__main__":
    main()
