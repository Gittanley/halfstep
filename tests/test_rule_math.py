"""The closed forms of the searched rule are checked against the rule itself, not trusted."""

import numpy as np
import torch

from bench.rule_math import B, C, cap, crossover, ratio
from trainer.steopt import _make_grad


def test_ratio_is_exactly_the_rule_over_adam():
    rng = torch.Generator().manual_seed(0)
    g = torch.randn(4096, generator=rng)
    vh = g.pow(2) * torch.exp(torch.randn(4096, generator=rng) * 0.5)
    mh = g * torch.rand(4096, generator=rng)
    rule = _make_grad(C, B)
    got = rule(g, mh, vh)
    x = (g / torch.sqrt(vh)).numpy()
    a = (mh / torch.sqrt(vh)).numpy()
    want = (a + C * x) / np.sqrt(1 + (x / B) ** 2)  # v cancels: u has the units of a
    assert np.allclose(got.numpy(), want, rtol=1e-5, atol=1e-6)


def test_the_limits_and_the_crossover_match_the_numerics():
    assert abs(float(ratio(0.0)) - 1.0) < 1e-12
    assert abs(float(ratio(1e9)) - cap()) < 1e-6
    xs = np.linspace(0.0, 100.0, 200001)
    below = xs[ratio(xs) < 1.0]
    assert abs(below[0] - crossover()) < 5e-3  # closed form 5.0723 vs numeric 5.0725
