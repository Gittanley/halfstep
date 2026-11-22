"""SwiGLU MLP: equal parameter count to the GELU FFN, different shape."""

import torch

from trainer.configs import get
from trainer.model import TinyLM


def test_swiglu_at_two_thirds_width_keeps_the_parameter_count():
    base = get("small").model
    glu = get("small").model.__class__(**{**base.__dict__, "swiglu": True})
    n_base = sum(p.numel() for p in TinyLM(base).parameters())
    n_glu = sum(p.numel() for p in TinyLM(glu).parameters())
    assert abs(n_glu - n_base) <= 0.01 * n_base, (n_base, n_glu)


def test_swiglu_block_runs_and_backpropagates():
    cfg = get("tiny").model.__class__(**{**get("tiny").model.__dict__, "swiglu": True})
    model = TinyLM(cfg)
    idx = torch.randint(0, cfg.vocab, (2, 16))
    loss = model.loss(model(idx), idx)
    loss.backward()
    grad = model.blocks[0].wg.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
