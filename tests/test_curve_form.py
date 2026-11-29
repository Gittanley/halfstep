"""The shape-selection harness must prefer the power law on data that IS a power law."""

from __future__ import annotations

import numpy as np

from bench.curve_form import trial


def _rows(n=6000, a=2.0, b=8.0, c=0.19, noise=0.0, seed=0):
    s = np.arange(1, n + 1, dtype=float)
    loss = a + b * s ** (-c)
    loss += np.random.default_rng(seed).normal(0.0, noise, n)
    return [("synthetic.json", "rule", loss)]


def test_power_law_wins_on_a_power_law():
    rows = _rows(noise=0.02)
    err = {name: float(np.median(trial(rows, 0.25, name))) for name in ("power", "log", "two", "hille")}
    assert err["power"] < 0.02, err
    # A richer form may DEGENERATE to the true shape (two-term with D -> 0), so it can tie; what it may
    # not do is beat the true shape by more than noise on data that IS that shape.
    best = min(v for k, v in err.items() if k != "power")
    assert err["power"] <= 1.5 * best, err


def test_report_is_a_fraction_of_the_curves_own_fall():
    # 10x the fall at the same relative error means 10x the absolute error: the metric is scale-free
    small = _rows(b=1.0)
    big = _rows(b=10.0)
    assert abs(float(np.median(trial(small, 0.25, "log"))) - float(np.median(trial(big, 0.25, "log")))) < 0.05
