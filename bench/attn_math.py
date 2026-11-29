"""A step-level A/B of torch's SDPA backends: the attention kernel is 14-22% of a step, so a faster
backend is free wall clock (law 1.29) with no new CUDA.

`bench/attn_backend.py` times the op alone; this runs the real trainer step with each backend forced,
so the answer is in ms/step and nats, on the arm's own shapes.

    python -m bench.attn_math --device cuda --steps 40 --seeds 2
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from trainer.configs import get
from trainer.data import Shards
from trainer.determinism import enable
from trainer.loop import run as train_run
from trainer.model import TinyLM

SDP = torch.nn.attention.SDPBackend
BACKENDS = {"efficient": SDP.EFFICIENT_ATTENTION, "math": SDP.MATH}


def patch(backend):
    """Every `scaled_dot_product_attention` call in the step runs on `backend`."""
    orig = F.scaled_dot_product_attention

    def wrapper(*a, **kw):
        with torch.nn.attention.sdpa_kernel([backend]):
            return orig(*a, **kw)

    F.scaled_dot_product_attention = wrapper
    torch.nn.functional.scaled_dot_product_attention = wrapper
    return orig


def unpatch(orig):
    F.scaled_dot_product_attention = orig
    torch.nn.functional.scaled_dot_product_attention = orig


def one(backend, dev, steps, seed, train_dir="data/shards_wt2"):
    rung = get("reference")
    cfg = rung.train.__class__(
        **{
            **rung.train.__dict__,
            "batch_size": 8,
            "seq_len": 512,
            "total_steps": steps,
            "seed": seed,
            "device": dev,
            "accum": 1,
        }
    )
    model = TinyLM(rung.model).to(dev)
    src = Shards(train_dir)
    orig = patch(BACKENDS[backend])
    try:
        torch.cuda.synchronize() if dev == "cuda" else None
        t0 = time.perf_counter()
        hist, _, _ = train_run(model, src, cfg, steps=steps)
        torch.cuda.synchronize() if dev == "cuda" else None
    finally:
        unpatch(orig)
    ms = 1e3 * (time.perf_counter() - t0) / len(hist)
    return ms, statistics.fmean(h["loss"] for h in hist[-5:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    if args.device != "cuda":
        raise SystemExit("GPU-only: the sdpa backend choice does not exist on CPU")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA")
    enable()
    rows = {}
    for name in ("efficient", "math"):
        for seed in range(args.seeds):
            ms, loss = one(name, args.device, args.steps, seed)
            rows.setdefault(name, []).append((ms, loss))
            print("%-10s seed %d  %7.1f ms/step  loss %.6f" % (name, seed, ms, loss))
    base = statistics.fmean(m for m, _ in rows["efficient"])
    for name, items in rows.items():
        ms = statistics.fmean(m for m, _ in items)
        loss = statistics.fmean(loss for _, loss in items)
        print("%-10s mean %7.1f ms/step  loss %.6f  (%+.1f%% step)" % (name, ms, loss, 100 * (ms / base - 1)))
    print("note: same seed, same data order; a loss difference is the backend's arithmetic, not the data")


if __name__ == "__main__":
    main()
