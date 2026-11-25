"""The scale-only fit must move scales and leave every code where it was: that is the whole claim."""


import torch

from bench import fit_scales
from trainer.configs import TINY
from trainer.model import TinyLM

PROBE = "data/shards_probe"


def test_the_fit_moves_scales_and_keeps_the_codes_fixed():
    torch.manual_seed(0)
    model = TinyLM(TINY.model)
    pairs = [(p, p.detach().clone()) for _, p in fit_scales.scalable(model)]
    assert len(pairs) > 0
    assert fit_scales.rows(model) == sum(p.shape[0] for _, p in pairs)
    fit_scales.fit(model, PROBE, steps=3, lr=2e-2, dev=torch.device("cpu"), log_every=0,
                    batch=TINY.train.batch_size, seq=TINY.train.seq_len)
    moved = 0
    for _, p in fit_scales.scalable(model):
        base = next(b for (q, b) in pairs if q is p)
        live = base.abs().sum(1) > 0  # an all-zero row has no scale to fit
        s = (p.detach() * base).sum(1) / (base * base).sum(1).clamp_min(1e-30)
        # the shipped manifold: each row is exactly one scalar times the row it started as
        assert torch.allclose(p.detach(), s[:, None] * base, atol=1e-6), "a code moved"
        moved += int((s[live] - 1).abs().max() > 0)
    assert moved > 0, "no scale changed, the fit is a no-op"


def test_scalable_skips_the_norms():
    model = TinyLM(TINY.model)
    names = {n for n, _ in fit_scales.scalable(model)}
    assert not any("ln" in n for n in names)
    assert "emb.weight" in names and "pos.weight" in names
