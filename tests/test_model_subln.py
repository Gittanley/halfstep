"""SubLN: an extra RMSNorm before `proj` and before `w2`. Two properties matter: it changes the output
(so it is not a silent no-op) and it changes the parameter count (so it can never be the hero arm by
accident -- the hero is pinned at 29,639,680 params)."""
import dataclasses

import pytest
import torch

from trainer.configs import get
from trainer.model import ModelCfg, TinyLM


def test_subln_changes_the_forward_and_adds_two_vectors_per_block():
    torch.manual_seed(0)
    plain = TinyLM(get("tiny").model).eval()
    cfg = dataclasses.replace(get("tiny").model, subln=True)
    torch.manual_seed(0)
    sub = TinyLM(cfg).eval()
    idx = torch.randint(0, 8192, (2, 8))
    with torch.no_grad():
        a, b = plain(idx), sub(idx)
    assert a.shape == b.shape
    assert not torch.allclose(a, b)
    added = sum(p.numel() for p in sub.parameters()) - sum(p.numel() for p in plain.parameters())
    blocks = cfg.depth or cfg.layers
    per_norm = 1 if cfg.norm == "rms" else 2  # LayerNorm carries a bias vector as well as a gain
    assert added == blocks * per_norm * (cfg.d + cfg.ffn)


def test_subln_refuses_the_moe_path():
    with pytest.raises(ValueError):
        ModelCfg(d=64, heads=4, ffn=128, n_experts=4, top_k=2, subln=True)
