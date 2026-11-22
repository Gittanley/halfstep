"""The data-parallel path, exercised with two real processes on CPU (gloo).

Kaggle gives two T4s and the second one is wasted without this. A single-process test cannot prove
it: gradient averaging and the broadcast that gives each rank a different slice of the batch only
happen between processes.
"""

import dataclasses
import os

import pytest
import torch
import torch.multiprocessing as mp

from trainer.configs import get
from trainer.loop import run
from trainer.model import TinyLM
from trainer.sources import TensorSource, WorldSource

WORLD = 2
PORT = "29533"


def _worker(rank, out):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = PORT
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(WORLD)
    torch.distributed.init_process_group("gloo")
    try:
        cfg = get("tiny")
        torch.manual_seed(0)
        model = torch.nn.parallel.DistributedDataParallel(TinyLM(cfg.model))
        src = WorldSource(TensorSource(torch.randint(0, 64, (8192,))), rank, WORLD)
        train = dataclasses.replace(cfg.train, batch_size=4, total_steps=3, device="cpu", lr=1e-3)
        x, _ = src.next_batch(4, cfg.model.ctx)
        hist, _, _ = run(model, None, train, log_every=1, source=src, steps=3)
        out[rank] = {
            "loss": float(hist[-1]["loss"]),
            "w": float(next(model.parameters()).detach().sum()),
            "row": x[0, :8].tolist(),
        }
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() > 1, reason="gloo on CPU here; a real box has nccl")
def test_two_ranks_share_weights_and_split_the_batch():
    mgr = mp.Manager()
    out = mgr.dict()
    mp.spawn(_worker, args=(out,), nprocs=WORLD, join=True)

    assert 0 in out and 1 in out, "a rank died before reporting"
    # the loss is computed per rank on its own slice, so it must DIFFER; the weights must not
    assert out[0]["loss"] != pytest.approx(out[1]["loss"], abs=1e-6), "both ranks scored the same batch"
    assert out[0]["w"] == pytest.approx(out[1]["w"], abs=1e-4), "gradients were not averaged"
    assert out[0]["row"] != out[1]["row"], "both ranks trained on the same rows"
