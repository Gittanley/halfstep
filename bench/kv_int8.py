"""K3: does an int8 KV cache cost quality at 512 context?

Quantise K and/or V after the projection with a per-token (per head, per position) absmax scale, then
read the paired nats difference against the unquantised forward on identical batches. Gate: `<= +0.01`
nats paired AND at least -50% KV bytes.

    python -u -m bench.kv_int8 --batches 8
"""

from __future__ import annotations

import argparse
import dataclasses

import numpy as np
import torch

from bench.paired_power import pair, power
from bench.score import model_cfg
from trainer.configs import get
from trainer.data import Shards
from trainer.export import load_compressed
from trainer.loop import load_ckpt
from trainer.model import TinyLM

ART = "model_ref_codes.npz"
GATE = 0.01


def q_absmax(t: torch.Tensor, levels: int = 127) -> torch.Tensor:
    """Per-token symmetric quantisation: one scale per (batch, head, position), applied over head_dim."""
    s = (t.abs().amax(dim=-1, keepdim=True) / levels).clamp_min(1e-8)
    return (t / s).round().clamp(-levels, levels) * s


class QuantKV(torch.nn.Module):
    """The same weights, with K and/or V snapped to a grid on the way out of every block's projection."""

    def __init__(self, model: TinyLM, k: bool = True, v: bool = True, levels: int = 127):
        super().__init__()
        self.model, self.k, self.v, self.levels = model, k, v, levels
        self.blocks = [b for b in model.blocks if b is not None]

    def forward(self, idx):
        saved = [(b, b._qkv) for b in self.blocks]

        def wrap(orig):
            def run(x, offset=0):  # Block calls its projection with the cache offset
                q, k, v = orig(x, offset)
                if self.k:
                    k = q_absmax(k, self.levels)
                if self.v:
                    v = q_absmax(v, self.levels)
                return q, k, v

            return run

        for b in self.blocks:
            b._qkv = wrap(dict(saved)[b])
        try:
            return self.model(idx)
        finally:
            for b, orig in saved:
                b._qkv = orig


def kv_bytes(heads: int, hd: int, bytes_per: float) -> int:
    """Bytes per token per layer for K plus V at `bytes_per` per element, plus one 4-byte scale per token."""
    return int(2 * heads * (hd * bytes_per + 4))


def _rel_err(model, idx, levels):
    """Relative L2 of the quantiser on this model's own K and V, over every block."""
    out = []

    def wrap(orig):
        def run(x):
            _, k, v = orig(x)
            for t in (k, v):
                out.append((float((q_absmax(t, levels) - t).norm()), float(t.norm())))
            return orig(x)

        return run

    blocks = [b for b in model.blocks if b is not None]
    saved = [(b, b._qkv) for b in blocks]
    for b in blocks:
        b._qkv = wrap(dict(saved)[b])
    try:
        with torch.no_grad():
            model(idx)
    finally:
        for b, orig in saved:
            b._qkv = orig
    return sum(a * a for a, _ in out) ** 0.5 / sum(b * b for _, b in out) ** 0.5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt", default=None, help="training checkpoint to test instead of the shipped artifact")
    ap.add_argument("--n-kv", type=int, default=2, help="KV heads for --ckpt (n_kv=2 is GQA)")
    ap.add_argument("--rung", default="reference", help="rung of --ckpt with no n_kv override")
    ap.add_argument("--stats", action="store_true", help="also print quantiser relative L2 on the real K/V")
    args = ap.parse_args()

    if args.ckpt:
        rung = get(args.rung).model
        cfg = dataclasses.replace(rung, n_kv=min(args.n_kv, rung.heads) if rung.n_kv is None else rung.n_kv)
        model = TinyLM(cfg).to(args.device).eval()
        load_ckpt(args.ckpt, model)
        print(f"ckpt {args.ckpt} params {sum(p.numel() for p in model.parameters())}")
    else:
        cfg = model_cfg(ART, argparse.Namespace(layers=0, depth=0, share_attn=False, n_kv=0))
        model = TinyLM(cfg).to(args.device).eval()
        load_compressed(ART, model)
    src = Shards("data/shards_valid")
    hd, kv = cfg.d // cfg.heads, cfg.n_kv or cfg.heads

    arms = {
        "k8": QuantKV(model, k=True, v=False),
        "v8": QuantKV(model, k=False, v=True),
        "kv8": QuantKV(model, k=True, v=True),
        "kv4": QuantKV(model, k=True, v=True, levels=7),
        "kv3": QuantKV(model, k=True, v=True, levels=3),
        "kv1": QuantKV(model, k=True, v=True, levels=1),  # control: the harness must see this one move
    }
    base = kv_bytes(kv, hd, 4)
    print(f"baseline KV bytes/token/layer {base}")
    if args.stats:
        with torch.no_grad():
            xb = torch.from_numpy(src.batch(1, cfg.ctx, np.random.default_rng(7))[0].astype("int64"))
            xb = xb.to(args.device)
        print(
            "quantiser rel L2 on this model's K/V: "
            + "  ".join(f"{lv}:{_rel_err(model, xb, lv):.4%}" for lv in (127, 7, 3, 1))
        )
    for name, m in arms.items():
        b = {"kv8": 1, "k8": 1, "v8": 1, "kv4": 0.5, "kv3": 0.375, "kv1": 0.25}[name]
        n = kv_bytes(kv, hd, b)
        res = pair(src, m, model, args.device, args.batches, seq=cfg.ctx)
        p = power(res["delta_tok"], res["delta_batch"])
        saved = 1.0 - n / base
        verdict = "PASS" if p["delta_nats"] <= GATE and saved >= 0.5 else "FAIL"
        print(
            f"{name:4} delta {p['delta_nats']:+.6f} nats (se {p['se_batch_level']:.6f})  "
            f"bytes {n} (-{saved:.0%})  {verdict}"
        )


if __name__ == "__main__":
    main()
