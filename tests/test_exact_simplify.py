"""Every exact simplification in `bench/exact_simplify.py` must hold on synthetic data, not just the dump."""

import numpy as np

from bench.exact_simplify import (
    case_bias,
    case_drop_q,
    case_gamma_reuse,
    case_linear_sqrt,
    case_normaliser,
    case_tri,
)


def _blocks(n=4096, rows=64, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n // rows, rows)) * 0.05
    g = rng.standard_normal(w.shape) * 1e-3
    m = rng.standard_normal(w.shape) * 1e-4
    v = np.abs(rng.standard_normal(w.shape)) * 1e-6
    return w, g, m, v


def test_the_identities_are_exact_on_synthetic_data():
    w, g, m, v = _blocks()
    name, rel, ulp = case_normaliser(w)
    assert ulp <= 2, (name, rel, ulp)
    name, rel, ulp = case_gamma_reuse(w)
    assert rel == 0.0, (name, rel)
    name, rel, ulp = case_bias(g, m, v)
    assert rel < 1e-10, (name, rel)


def test_the_priced_cases_report_a_fraction_not_a_verdict():
    w, g, m, v = _blocks()
    name, free, bad = case_drop_q(g, m, v)
    assert 0.0 <= free <= 1.0 and 0.0 <= bad <= 1.0
    assert free + bad <= 1.0, (name, free, bad)
    name, rel, _ = case_linear_sqrt(g, m, v)
    assert np.isfinite(rel), name
    name, mx, frac = case_tri(w)
    assert mx >= 0.0 and 0.0 <= frac <= 1.0
