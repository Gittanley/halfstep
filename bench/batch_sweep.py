"""Batch-size sweep on the reference rung: tokens/s and peak VRAM per batch.

Batch was inherited from the config (8 x 512 = 4096 tokens/step) to fit 4 GB and never measured against
larger tiles. Bigger batches mean more work per kernel launch, which is what this shape is short of.

Each batch runs in its own subprocess under a hard timeout, because on Windows an allocation that nearly
fits does not fail fast: WDDM spills to system RAM and the arm thrashes for minutes while looking alive.
An earlier in-process version did exactly that and had to be killed at 3846 MiB of 4096 MiB.

Run: python -m bench.batch_sweep                        # driver, all arms
     python -m bench.batch_sweep --batch 32 --int --ckpt  # one measured config
"""
import argparse
import dataclasses
import statistics
import subprocess
import sys
import time

import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.loop import TrainCfg, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat
from trainer.sources import ShardSource

BATCHES = (8, 12, 16, 20, 24)
SEQ = 512
WARM, TIMED, REPS = 3, 20, 3
TIMEOUT = 240


def _model_cfg(int_path, ckpt, layers=0, depth=0, chunk=0, chunk8=False):
    rung = get("reference")
    extra = {"int_gemm": int_path, "int_dw": int_path, "int_head": int_path, "checkpoint": ckpt,
             "chunked_ce": chunk, "chunked_ce8": chunk8}
    if layers:
        extra.update(layers=layers, depth=depth or layers)
    return dataclasses.replace(rung.model, **extra) if extra else rung.model


def one_arm(batch, int_path=False, ckpt=False, layers=0, depth=0, chunk=0, chunk8=False):
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = TinyLM(_model_cfg(int_path, ckpt, layers, depth, chunk, chunk8)).to(dev)
    apply_qat(model, "token")
    cfg = TrainCfg(batch_size=batch, seq_len=SEQ, lr=1e-3, warmup=10, total_steps=1000, device=str(dev))
    opt = make_optimizer(model, cfg)
    source = ShardSource(Shards("data/shards_full"), seed=1)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    runs = []
    for _ in range(REPS):
        for _ in range(WARM):
            train_step(model, opt, source.next_batch(batch, SEQ), cfg)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(TIMED):
            train_step(model, opt, source.next_batch(batch, SEQ), cfg)
        torch.cuda.synchronize()
        runs.append((time.perf_counter() - t0) / TIMED)
    ms = statistics.median(runs)
    print("RESULT %d %.1f %.0f %.0f" % (batch, ms * 1e3, batch * SEQ / ms,
                                        torch.cuda.max_memory_allocated() / 2 ** 20))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, help="time only this batch and exit")
    ap.add_argument("--int", action="store_true", help="integer GEMM, dW and int8 head")
    ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing")
    ap.add_argument("--layers", type=int, default=0, help="unique blocks (0 = rung depth)")
    ap.add_argument("--depth", type=int, default=0, help="block applications (0 = layers)")
    ap.add_argument("--chunk", type=int, default=0, help="chunked cross entropy (vocab chunk, 0 = flat logits)")
    ap.add_argument("--chunk8", action="store_true", help="chunked cross entropy on the int8 dp4a head (T9.2)")
    args = ap.parse_args(argv)
    if args.batch:
        one_arm(args.batch, args.int, args.ckpt, args.layers, args.depth, args.chunk, args.chunk8)
        return

    print("%6s %10s %12s %12s" % ("batch", "ms/step", "tok/s", "peak MiB"), flush=True)
    for batch in BATCHES:
        print("batch %-3d running..." % batch, flush=True)
        try:
            r = subprocess.run([sys.executable, "-u", "-m", "bench.batch_sweep", "--batch", str(batch)],
                               capture_output=True, text=True, timeout=TIMEOUT, check=False)
        except subprocess.TimeoutExpired:
            print("%6d %10s %12s %12s" % (batch, "timeout", "-", "> budget"), flush=True)
            break
        line = next((ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")), None)
        if line is None:
            print("%6d %10s %12s %12s" % (batch, "fail", "-", (r.stderr or "").strip().splitlines()[-1:] or "-"),
                  flush=True)
            break
        _, b, ms, tps, peak = line.split()
        print("%6s %10s %12s %12s" % (b, ms, tps, peak), flush=True)


if __name__ == "__main__":
    main()
