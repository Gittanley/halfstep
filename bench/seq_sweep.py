"""Sequence length at fixed tokens per step: does context length cost speed or VRAM on this card?

Tokens per step is held at 4096 across arms, so tok/s is comparable and any difference is context length
itself. Quality is NOT measured here - a loss comparison needs training runs; this is the speed/VRAM half.

Run: python -m bench.seq_sweep
"""
import statistics
import time

import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.loop import TrainCfg, make_optimizer, train_step
from trainer.model import ModelCfg, TinyLM
from trainer.qat import apply_qat
from trainer.sources import ShardSource

DEV = torch.device("cuda")
TOKENS = 4096
WARM, TIMED, REPS = 2, 6, 2


def measure(model_cfg, batch, seq):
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
        print("ctx %-5d batch %-3d OOM" % (seq, batch), flush=True)
        del model
        torch.cuda.empty_cache()
        return
    ms = statistics.median(runs)
    print("ctx %-5d batch %-3d %8.1f ms %8.0f tok/s %6.0f MiB"
          % (seq, batch, ms * 1e3, batch * seq / ms, torch.cuda.max_memory_allocated() / 2 ** 20),
          flush=True)
    del model, opt
    torch.cuda.empty_cache()


def main():
    base = get("reference").model
    for seq, batch in ((128, 32), (256, 16), (512, 8), (1024, 4)):
        cfg = ModelCfg(**{**base.__dict__, "ctx": seq})
        measure(cfg, batch, seq)


if __name__ == "__main__":
    main()
