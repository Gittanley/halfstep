"""The surface reader must recover a known optimum before its verdict on the real table is believed."""

from __future__ import annotations

import numpy as np

from bench.knob_sweep import PAIRS, lhs, points


def test_latin_hypercube_is_stratified_and_in_range():
    u = lhs(16, 2, seed=0)
    assert u.shape == (16, 2)
    assert u.min() >= 0.0 and u.max() < 1.0
    for j in range(2):
        bins = np.floor(u[:, j] * 16).astype(int)
        assert sorted(bins) == list(range(16)), "one point per stratum, per column"
    assert not np.allclose(u[:, 0], u[:, 1])


def test_points_stay_inside_the_declared_ranges():
    for tag, spec in PAIRS.items():
        kw = points(tag, 12, seed=1)
        for name, (lo, hi) in spec.items():
            vals = np.array([p[name] for p in kw])
            assert vals.min() >= lo and vals.max() <= hi
            assert len(np.unique(np.round(vals, 6))) > 6, "a swept knob must actually move"


def test_a_dead_knob_is_refused_before_the_table_is_paid_for():
    """rule=adam never reads c, so a grad_c sweep would measure noise for 32 arms."""
    import pytest

    from bench.knob_sweep import check_live

    with pytest.raises(ValueError, match="dead knob"):
        check_live("grad_bnd", "adam")
    check_live("grad_bnd", "grad")
    check_live("bnd_s", "adam")


def test_an_out_of_range_boundary_is_refused_before_the_points_are_paid_for():
    """ternary_boundary raises above a=1, so a table that asks for 1.5 would die after its good points."""
    from bench.qat_guard import boundary_ok

    assert boundary_ok(0.5) and boundary_ok(1.0)
    assert not boundary_ok(1.5)


def test_the_quadratic_surface_finds_a_known_optimum():
    from bench.knob_law import evaluate, synthetic

    x, y, ids, _ = synthetic(n_points=12, seeds=2, seed=0)
    res = evaluate(x, y, ids, with_pysr=False)
    assert res["mae"]["quad"] is not None
    assert res["mae"]["quad"] < res["baseline"]
    # A known positive: the located minimum must be near the true one (recomputed here, same grid).
    import bench.knob_law as kl

    _, _, _, f = synthetic(n_points=12, seeds=2, seed=0)
    grid = kl._grid(x)
    truth = grid[int(np.nanargmin(f(grid)))]
    got = np.asarray(res["optimum"]["quad"]["knobs"])
    assert np.abs(got - truth).max() < 0.10


def test_a_flat_target_does_not_produce_a_located_optimum():
    """Negative control: with no knob effect the surface must not claim a gain over the best point."""
    from bench.knob_law import evaluate

    gen = np.random.default_rng(0)
    x = gen.uniform(0.0, 1.0, size=(24, 2))
    ids = np.repeat(np.arange(12), 2)
    y = 5.4 + 0.0092 * gen.normal(size=24)
    res = evaluate(x, y, ids, with_pysr=False)
    assert res["mae"]["quad"] > 0.5 * res["baseline"], "no signal must not read as a good fit"
    assert abs(res["optimum"]["quad"]["gain_vs_best_measured"]) < 0.05

def test_boundary_gain_matches_the_arithmetic_internally_passed():
    """The closed form must equal what torch computes, or it is not explaining the lever."""
    import torch

    from bench.qat_guard import boundary_gain
    from trainer.qat import ternary_boundary

    torch.manual_seed(0)
    w = torch.randn(4, 4096, dtype=torch.float64)
    a, s = 0.9, 0.05
    r = torch.as_tensor(w.abs() / w.abs().mean(dim=1, keepdim=True))
    g = torch.exp(-(((r - 0.5) / s) ** 2))
    p = float(g.mean())
    k = 1.0 + a * (2.0 * g - 1.0)
    measured = float((k / k.mean()).max())
    assert abs(boundary_gain(a, p) - measured) < 0.25 * measured
    # A zero-sized bump is the limit where the multiplier is largest.
    assert boundary_gain(1.0, 0.05) > 10.0
    assert ternary_boundary(w.float(), a=a, s=s).shape == w.shape
