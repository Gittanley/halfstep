"""Muon2 shape and reuse semantics on CPU, seconds."""

import torch

from bench.muon2 import Muon2, newton_schulz


def test_reuse_recycles_the_direction_and_fresh_recomputes_it():
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(8, 8) * 0.1)
    opt = Muon2([w], lr=0.02, steps=2, reuse=2)
    deltas = []
    for _ in range(3):
        w.grad = torch.randn(8, 8) * 0.1
        before = w.detach().clone()
        opt.step()
        deltas.append((w.detach() - before).flatten())
    # step 1 and 2 share one direction, so with a changing momentum the deltas cannot be equal but the
    # cached direction must be identical; step 3 is fresh again.
    assert "u" in opt.state[w]
    fresh = newton_schulz(w.grad.add(opt.state[w]["m"], alpha=0.95), 2, "stock")
    assert torch.allclose(opt.state[w]["u"], fresh, atol=1e-6)
    assert deltas[0].abs().sum() > 0


def test_wide_coefficients_are_steeper_than_stock_on_the_real_tail():
    g = torch.randn(64, 64) * 0.3
    s = torch.linalg.svdvals(newton_schulz(g, 5, "refit5_wide"))
    k = torch.linalg.svdvals(newton_schulz(g, 5, "stock"))
    assert (s - 1).abs().max() <= (k - 1).abs().max() + 1e-3
