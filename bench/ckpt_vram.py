"""Training VRAM: what activation checkpointing costs, and whether it buys a bigger rung in 4 GB.

Batch tuning is exhausted (batch 8 = 9,588 tok/s, 12 no gain, 16 thrashes at 3,697 of 4,096 MiB), so the
only remaining way to fit more model on this card is to not store every block's activations. This measures
the trade at the reference rung, then tries d=768 - the rung that does not otherwise fit.

Run: python -m bench.ckpt_vram [batch]
"""
import statistics
import sys
import time

import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.loop import TrainCfg, make_optimizer, train_step
from trainer.model import ModelCfg, TinyLM
from trainer.qat import apply_qat
from trainer.sources import ShardSource

DEV = torch.device("cuda")
WARM, TIMED, REPS = 2, 6, 2


def measure(model_cfg, batch, seq=512, label=""):
    torch.manual_seed(0)
    model = TinyLM(model_cfg).to(DEV)
    apply_qat(model, "token")
    cfg = TrainCfg(batch_size=batch, seq_len=seq, lr=1e-3, warmup=5, total_steps=100, device=str(DEV))
    opt = make_optimizer(model, cfg)
    source = ShardSource(Shards("data/shards_full"), seed=1)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    runs = []
    try:
        for _ in range(REPS):
            for _ in range(WARM):
                train_step(model, opt, source.next_batch(batch, seq), cfg)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(TIMED):
                train_step(model, opt, source.next_batch(batch, seq), cfg)
            torch.cuda.synchronize()
            runs.append((time.perf_counter() - t0) / TIMED)
    except torch.OutOfMemoryError:
        print("%-28s batch %-3d OOM" % (label, batch), flush=True)
        del model
        torch.cuda.empty_cache()
        return
    ms = statistics.median(runs)
    print("%-28s batch %-3d %8.1f ms  %8.0f tok/s  %6.0f MiB"
          % (label, batch, ms * 1e3, batch * seq / ms, torch.cuda.max_memory_allocated() / 2 ** 20),
          flush=True)
    del model, opt
    torch.cuda.empty_cache()


def main():
    batch = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    base = get("reference").model
    measure(base, batch, label="reference 29.6M")
    measure(ModelCfg(**{**base.__dict__, "checkpoint": True}), batch, label="reference + checkpoint")
    big = ModelCfg(**{**base.__dict__, "d": 768, "heads": 12, "ffn": 3072})
    measure(big, batch, label="d=768 66M")
    measure(ModelCfg(**{**big.__dict__, "checkpoint": True}), batch, label="d=768 66M + checkpoint")


if __name__ == "__main__":
    main()
