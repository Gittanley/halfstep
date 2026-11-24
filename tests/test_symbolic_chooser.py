"""The LOO protocol behind the symbolic chooser: it must recover a known law, and it must not
recover a shuffled target. Both checks caught real bugs (a bool-array index, and constants that
were free symbols rather than literals being silently left un-refit)."""

import numpy as np
import sympy as sp

from bench.symbolic_chooser import loo_form, loo_ridge, mae


def _synthetic(seed=0, n=100):
    rng = np.random.default_rng(seed)
    t = rng.uniform(4.5, 6.0, n)
    sl = rng.normal(0, 0.002, n)
    spread = rng.uniform(0, 0.05, n)
    sett = rng.integers(0, 10, n)
    y = 1.2 * t + 70.0 * sl - 1.7 + rng.normal(0, 0.01, n)
    X = np.c_[
        t,
        sl,
        spread,
        sett.astype(float),
        sett.astype(float),
        sett.astype(float),
        sett.astype(float),
        sett.astype(float),
    ]
    return X, y, [int(s) for s in sett]


def test_it_recovers_a_law_written_with_free_symbols():
    X, y, g = _synthetic()
    pred = loo_form(X, y, g, sp.sympify("c1*t + c2*sl + c3"))
    assert mae(pred, y) < 0.02  # noise sd is 0.01


def test_it_refits_a_law_written_with_literals():
    X, y, g = _synthetic()
    pred = loo_form(X, y, g, sp.sympify("1.5*t + 3.0*sl - 1.0"))
    assert mae(pred, y) < 0.02


def test_a_shuffled_target_is_not_recovered():
    X, y, g = _synthetic()
    rng = np.random.default_rng(1)
    y2 = rng.permutation(y)
    law = sp.sympify("c1*t + c2*sl + c3")
    assert mae(loo_form(X, y2, g, law), y2) > 0.1
    assert mae(loo_ridge(X, y2, g), y2) > 0.1
