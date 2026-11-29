"""How many nats does a rank-r embedding cost? The artifact's dominant bytes are the embedding at 8 bits
(4 MiB of 9.1), so the only way to shrink it much is to store a factorisation instead of codes. That is only
worth building if truncating the trained embedding is nearly free - this measures the quality side alone,
in memory, on the shipped-checkpoint protocol (no format work, no retrain).

Run: python -m bench.emb_rank artifacts/kaggle_hero_v32_r4.npz --ranks 16 32 64 128 --batches 32
"""

import argparse
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from trainer.configs import get  # noqa: E402
from trainer.eval import heldout_batches  # noqa: E402
from trainer.export import load_compressed  # noqa: E402
from trainer.model import TinyLM  # noqa: E402


def embed(path):
    """(state_dict key, dense emb) for an artifact, via the same loader the repo ships."""
    cfg = get("reference")
    model = TinyLM(cfg.model)
    load_compressed(path, model)
    return model, model.emb.weight.detach().to(torch.float64)


def truncate(w, rank, row_scale=None):
    """Best rank-r approximation (Eckart-Young): one SVD, no training.

    With `row_scale`, the SVD runs on the rows divided by their own scale, which is the error the model can
    actually see: a row stored small is a row whose absolute error matters proportionally less.
    """
    a = w.numpy()
    if row_scale is not None:
        a = a / row_scale[:, None]
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    r = min(rank, s.size)
    out = (u[:, :r] * s[:r]) @ vt[:r]
    if row_scale is not None:
        out = out * row_scale[:, None]
    return torch.from_numpy(out).to(w.dtype)


def losses(path, ranks, batches=32, dev="cpu", weighted=True):
    """{rank: nats} with rank 0 meaning the file as shipped."""
    model, dense = embed(path)
    model.eval()
    rows_scale = dense.abs().amax(dim=1).clamp_min(1e-8).numpy() if weighted else None
    out = {}
    rows = list(heldout_batches("data/shards_valid", batches, 8, 512))
    for rank in [0, *ranks]:
        w = dense if rank == 0 else truncate(dense, rank, rows_scale)
        model.emb.weight.data = w.to(model.emb.weight.dtype)
        with torch.no_grad():
            vals = [float(model.loss(model(x.to(dev)), y.to(dev)).item()) for x, y in rows]
        out[rank] = sum(vals) / len(vals)
        print("rank %4s: %.4f nats" % (rank or "full", out[rank]), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--batches", type=int, default=32)
    ap.add_argument("--unweighted", action="store_true", help="plain Frobenius truncation instead of per-row")
    a = ap.parse_args(argv)
    out = losses(a.path, a.ranks, a.batches, weighted=not a.unweighted)
    base = out[0]
    for rank in a.ranks:
        rows = 25_600  # vocab rows in the reference rung
        mib = (rows * rank + rank * 256) * 2 / 2**20  # fp16 factors
        print(
            "rank %3d: %+0.4f nats, %.2f MiB as fp16 factors vs 4.00 MiB of 8-bit codes" % (rank, out[rank] - base, mib)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
