"""Additive codebook embedding: replace emb[V, d] with K codebooks C_k[M, d] + an index table.

The tied embedding is 4.23 MB of the 10.98 MB shipped payload, so it is the largest file lever left.
This measures the quality cost at zero training: k-means residual quantisation of the shipped
embedding, then the same held-out batches before and after. If the cost is small the arm graduates to
training with a learned codebook; if it is large, no amount of training rescues it.

    python -m bench.aqe_emb --k 2 --m 256
"""

import argparse

import torch

from trainer import configs, export
from trainer.eval import eval_loss, heldout_batches
from trainer.model import TinyLM


def kmeans(x, m, iters=25, seed=0):
    """Residual k-means: returns centroids (M, d) and assignments (n,)."""
    g = torch.Generator(device=x.device).manual_seed(seed)
    cent = x[torch.randperm(x.shape[0], device=x.device, generator=g)[:m]].clone()
    a = None
    for _ in range(iters):
        a = torch.cdist(x, cent).argmin(1)
        new = torch.zeros_like(cent)
        new.index_add_(0, a, x)
        cent = new / torch.bincount(a, minlength=m).clamp_min(1).unsqueeze(1).to(x.dtype)
    return cent, a


def quantise(e, k, m):
    res, cents, idxs = e.clone(), [], []
    for i in range(k):
        c, a = kmeans(res, m, seed=i)
        cents.append(c)
        idxs.append(a)
        res = res - c[a]
    return sum(c[a] for c, a in zip(cents, idxs, strict=True)), cents, idxs


def main(args):
    rung = configs.get(args.rung)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLM(rung.model).to(dev)
    export.load_compressed(args.ckpt, model)
    model.eval()
    batches = heldout_batches(args.shards, args.batches, 8, rung.model.ctx)
    print("%d batches = %.1fM tokens" % (len(batches), len(batches) * 8 * rung.model.ctx / 1e6))

    base = eval_loss(model, batches, dev)
    e = model.emb.weight.detach().clone()
    v, d = e.shape
    print("as shipped                           val %.4f" % base)
    print("  emb int8 (what ships)              %8d B" % (v * d))

    for k, m in args.grid:
        e2, cents, idxs = quantise(e, k, m)
        with torch.no_grad():
            model.emb.weight.copy_(e2)
        val = eval_loss(model, batches, dev)
        with torch.no_grad():
            model.emb.weight.copy_(e)
        nbytes = k * m * d + v * k  # int8 codebooks, uint8 index table
        rel = ((e2 - e).norm() / e.norm()).item()
        print(
            "K=%d M=%-5d val %.4f  %+.4f   relerr %.3f   %7d B  (%.1fx smaller)"
            % (k, m, val, val - base, rel, nbytes, v * d / nbytes)
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--ckpt", default="model_ref_codes.npz")
    ap.add_argument("--shards", default="data/shards_valid")
    ap.add_argument("--batches", type=int, default=128)
    ap.add_argument("--grid", default="2:256,4:256,2:1024,8:256", help="comma-separated k:m pairs")
    a = ap.parse_args()
    a.grid = [tuple(int(x) for x in p.split(":")) for p in a.grid.split(",")]
    main(a)
