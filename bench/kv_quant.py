"""nats cost of storing K/V compressed: k, v are rounded to BITS-bit integers per (head, token) and
dequantised before the attention matmul, which is what a compressed KV cache does. q stays exact.

    python -m bench.kv_quant 8 48      # int8 KV, 48 held-out batches: +0.0000 nats
    python -m bench.kv_quant 4 48      # +0.0073, under the 0.02 gate
    python -m bench.kv_quant 2 48      # +0.9717 -- the cache argues back
"""

import argparse
import math
import statistics

import torch

from bench.artifact_metrics import BATCH, SEQ, SHARDS
from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM


def quantise(x, bits):
    """Per (head, token) symmetric scale: the scale is what a real cache stores beside the codes."""
    qmax = 2 ** (bits - 1) - 1
    s = x.abs().amax(dim=3, keepdim=True).clamp_min(1e-8) / qmax
    return (torch.round(x / s).clamp(-qmax - 1, qmax) * s).to(x.dtype)


def held_out_nats(model, batches):
    per, acc = [], 0.0
    with torch.no_grad():
        for x, y in batches:
            lo = model(x)
            flat = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), y.reshape(-1), reduction="sum")
            per.append(flat.item() / y.numel())
            acc += (lo.argmax(-1) == y).float().mean().item()
    return per, acc / len(batches)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("bits", type=int, nargs="?", default=8)
    ap.add_argument("batches", type=int, nargs="?", default=48)
    ap.add_argument("--artifact", default="model_ref_codes.npz")
    args = ap.parse_args(argv)

    model = load_compressed(args.artifact, TinyLM(get("reference").model)).eval()
    batches = heldout_batches(SHARDS, args.batches, BATCH, SEQ)

    def wrap(fn):
        def f(x, offset=0):
            q, k, v = fn(x, offset)
            return q, quantise(k, args.bits), quantise(v, args.bits)

        return f

    exact, a0 = held_out_nats(model, batches)
    original = [b._qkv for b in model.blocks]
    for block in model.blocks:
        block._qkv = wrap(block._qkv)
    quantised, a1 = held_out_nats(model, batches)
    for block, fn in zip(model.blocks, original, strict=True):
        block._qkv = fn

    delta = [q - e for q, e in zip(quantised, exact, strict=True)]
    se = statistics.stdev(delta) / math.sqrt(len(delta))
    print(
        f"int{args.bits} KV  exact {statistics.fmean(exact):.4f}  quantised {statistics.fmean(quantised):.4f}  "
        f"delta {statistics.fmean(delta):+.4f} +-{se:.4f}  top1 {a0:.4%} -> {a1:.4%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
