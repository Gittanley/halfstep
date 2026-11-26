"""A9: is the KV cache low-rank? Singular-value decay of cached K and V on real sequences.

Quantisation is not the only KV lever. If the cached keys and values live near a subspace of
dimension r << head_dim, the cache can be stored as a rank-r factor pair and bytes fall without
touching precision. The gate is r <= head_dim/2 at 99% retained energy; the second half reports
what truncation actually does to the attention output, so a decay number is never quoted alone.

    python -u -m bench.kv_rank --batches 2
"""

from __future__ import annotations

import argparse
import statistics

import numpy as np
import torch

from bench.score import model_cfg
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM

ART = "model_ref_codes.npz"


def rank_for(sv: torch.Tensor, energy: float) -> torch.Tensor:
    """Smallest r whose cumulative squared singular value fraction reaches `energy`, per matrix."""
    sq = sv.double() ** 2
    e = sq.cumsum(-1) / sq.sum(-1, keepdim=True)
    # +1 for the direction that crosses the threshold, clamped: numerically zero directions never
    # reach exactly energy = 1.0, so the raw count can exceed the number of directions there are.
    return ((e < energy).sum(-1) + 1).clamp(max=sv.shape[-1])


def truncate(x: torch.Tensor, r: int) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(x.float(), full_matrices=False)
    return ((u[..., :, :r] * s[..., None, :r]) @ vh[..., :r, :]).to(x.dtype)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--fidelity", default="16,32")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = model_cfg(ART, argparse.Namespace(layers=0, depth=0, share_attn=False, n_kv=0))
    model = TinyLM(cfg).to(dev).eval()
    load_compressed(ART, model)
    hd = cfg.d // cfg.heads
    kvh = cfg.n_kv or cfg.heads
    print(f"d {cfg.d} heads {cfg.heads} kv_heads {kvh} head_dim {hd} layers {cfg.layers}")

    batches = heldout_batches("data/shards_valid", args.batches, 8, cfg.ctx)
    r99: dict[str, list[int]] = {"k": [], "v": []}
    r95: dict[str, list[int]] = {"k": [], "v": []}
    errs = {int(r): [] for r in args.fidelity.split(",")}
    with torch.no_grad():
        for x, _ in batches:
            idx = x.to(dev)
            cache = None
            for pos in range(idx.shape[1]):  # cached attention takes one position at a time
                _, cache = model.forward_cached(idx[:, pos : pos + 1], cache)
            for li, (k, v) in enumerate(cache):
                for name, t in (("k", k), ("v", v)):
                    # (B, kv, T, hd) -> one (T, hd) matrix per batch and kv head
                    m = t.reshape(-1, t.shape[-2], t.shape[-1]).float()
                    sv = torch.linalg.svdvals(m)
                    r99[name].extend(rank_for(sv, 0.99).tolist())
                    r95[name].extend(rank_for(sv, 0.95).tolist())
                    if li == 0 and name == "k":
                        for r, store in errs.items():
                            tm = truncate(m[:1], r)
                            ref = m[:1] @ m[:1].transpose(-1, -2)
                            got = tm @ tm.transpose(-1, -2)
                            store.append(float((ref - got).norm() / ref.norm()))
    for tag, rs in (("99%", r99), ("95%", r95)):
        for name in ("k", "v"):
            med = statistics.median(rs[name])
            print(f"rank for {tag} energy, {name}: median {med:.1f} of {hd} ({med / hd:.0%}), max {max(rs[name])}")
    for r, e in errs.items():
        print(f"layer0 K truncated to r={r}: attention-score rel err median {np.median(e):.4f} max {max(e):.4f}")
    ok = statistics.median(r99["k"]) <= hd / 2 and statistics.median(r99["v"]) <= hd / 2
    print(f"GATE r99 <= {hd / 2:.0f}: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
