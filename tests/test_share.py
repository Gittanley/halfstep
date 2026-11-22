"""Sharing one axis of the block instead of the whole block.

Depth sharing was measured on everything at once, so it could not say where the depth capacity sits.
These two arms split it: one FFN for every depth with distinct attention, and one attention for every
depth with distinct FFNs. The parameter arithmetic is pinned here; the quality numbers live in
docs/MEASURED.md.
"""

from dataclasses import replace

import torch

from trainer.configs import get
from trainer.model import TinyLM


def _n(m):
    return sum(p.numel() for p in m.parameters())


def test_share_mlp_keeps_attention_distinct_and_share_attn_keeps_the_ffn_distinct():
    rung = get("micro")
    cfg = rung.model
    base = TinyLM(cfg)
    mlp = TinyLM(replace(cfg, share_mlp=True))
    att = TinyLM(replace(cfg, share_attn=True))

    per_ffn = cfg.d * cfg.ffn * 2
    per_attn = 4 * cfg.d * cfg.d
    assert _n(base) - _n(mlp) == (cfg.layers - 1) * per_ffn
    assert _n(base) - _n(att) == (cfg.layers - 1) * per_attn
    # the aliases are the same parameter objects, not copies
    assert mlp.blocks[1].w1.weight is mlp.blocks[0].w1.weight
    assert att.blocks[1].qkv.weight is att.blocks[0].qkv.weight
    assert mlp.blocks[1].qkv.weight is not mlp.blocks[0].qkv.weight
    assert att.blocks[1].w1.weight is not att.blocks[0].w1.weight


def test_shared_parameters_get_gradients_from_every_depth():
    cfg = replace(get("tiny").model, share_mlp=True)
    model = TinyLM(cfg)
    idx = torch.randint(0, cfg.vocab, (2, 16))
    out = model(idx)
    model.loss(out, idx).backward()
    g1 = model.blocks[0].w1.weight.grad
    assert g1 is not None and torch.isfinite(g1).all() and g1.abs().sum() > 0
    # one tensor, so every depth's contribution is already summed into it
    assert model.blocks[cfg.layers - 1].w1.weight.grad is g1
