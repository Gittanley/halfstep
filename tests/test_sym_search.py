"""Tests for the exhaustive enumerator: it must find a form that exists, and report the control."""

from __future__ import annotations

import numpy as np

from bench.sym_search import _fit, study


def test_fit_recovers_scale_and_offset():
    x = np.linspace(1.0, 7.0, 9)
    y = -0.25 * x + 3.0
    rmse, (a, b) = _fit(y, x)
    assert rmse < 1e-12
    assert abs(a + 0.25) < 1e-9
    assert abs(b - 3.0) < 1e-9


def test_the_enumerator_finds_an_exact_form():
    """A linear table must come back at machine precision, else an empty result means nothing."""
    x = np.array([1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0])
    row = study("linear", {"x": x}, 3.0 * x + 1.0, nodes=4, n_perm=2)
    assert row["best_rel"] < 1e-9
    assert "x" in row["best"][0]["form"]


def test_a_monotone_table_beats_its_own_permutation_control():
    """The control must be worse than the real relation, or the control is not doing its job."""
    x = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    y = -np.log(x)
    row = study("log", {"x": x}, y, nodes=5, n_perm=3)
    assert row["beats_null"] is True
    assert row["best_rel"] < row["null"]["null_rel_rmse_min"]
    assert row["null"]["n_perm"] == 3
