"""The sketch is a measurement device, so it gets a known-positive check on both mechanisms."""

import numpy as np
import torch

from trainer import sketch


def test_the_sketch_recovers_a_single_cosine_coarsely_and_an_average_tightly():
    """Measured: one pair is good to ~0.04; the aggregate is what the harness will use."""
    g = torch.Generator().manual_seed(0)
    errs = []
    for _ in range(60):
        a = torch.randn(1 << 14, generator=g)
        b = a * 0.6 + torch.randn(1 << 14, generator=g) * 0.4
        errs.append(sketch.cos_est(sketch.fold(a), sketch.fold(b)) - sketch.exact(a, b)["cos"])
    errs = np.array(errs)
    assert float(np.median(abs(errs))) < 0.06, errs
    assert abs(float(errs.mean())) < 0.02, errs.mean()


def test_the_sketch_is_a_function_of_its_seed():
    a = torch.randn(1 << 12)
    assert torch.equal(sketch.fold(a, 16, 0), sketch.fold(a, 16, 0))
    assert not torch.equal(sketch.fold(a, 16, 0), sketch.fold(a, 16, 7))
    # k blocks of one wide sketch are independent estimates: their mean is the usable quantity
    g = torch.Generator().manual_seed(1)
    errs = []
    for _ in range(5):
        a = torch.randn(1 << 12, generator=g)
        b = torch.randn(1 << 12, generator=g)
        wide = sketch.fold(a, 1024), sketch.fold(b, 1024)
        blocks = [sketch.cos_est(wide[0][i:i + 32], wide[1][i:i + 32]) for i in range(0, 1024, 32)]
        errs.append(float(np.mean(blocks)) - sketch.exact(a, b)["cos"])
    assert abs(float(np.mean(errs))) < 0.02, errs


def test_normal_equations_recover_a_law_and_price_its_residual():
    rng = np.random.default_rng(0)
    w = np.array([1.5, -2.0, 0.25])
    xs = [np.array([1.0, rng.normal(), rng.normal()]) for _ in range(500)]
    ys = [float(x @ w) for x in xs]
    ne = sketch.Normal(3)
    for x, y in zip(xs, ys, strict=True):
        ne.add(x, y)
    assert ne.cost(ne.solve()) < 1e-12
    noisy = [y + 0.1 for y in ys]
    ne2 = sketch.Normal(3)
    xs_ = xs
    for x, y in zip(xs_, noisy, strict=True):
        ne2.add(x, y)
    direct = float(np.mean([(float(x @ ne2.solve()) - y) ** 2 for x, y in zip(xs_, noisy, strict=True)]))
    assert abs(ne2.cost(ne2.solve()) - direct) < 1e-12


def test_the_decay_fit_returns_the_true_tau_and_a_non_negative_floor():
    ts = list(range(400))
    ys = [1.0 + 4.0 * np.exp(-t / 100.0) for t in ts]
    r = sketch.fit_decay(ts, ys)
    assert r["tau"] == 100.0
    assert abs(r["a"] - 1.0) < 0.05 and abs(r["b"] - 4.0) < 0.1
    assert r["rmse"] < 0.01
    # a series with no decay must not buy its fit with a negative loss floor
    flat = [2.0 + 0.5 * np.sin(t / 30.0) for t in ts]
    r2 = sketch.fit_decay(ts, flat)
    assert r2["a"] >= min(flat) - 1e-9, r2
