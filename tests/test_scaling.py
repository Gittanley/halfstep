"""The scaling form must recover its own parameters before it is believed on ours."""

from __future__ import annotations

import numpy as np

from bench.scaling import (
    BASE,
    CAP_L,
    CAP_N,
    beta_from_external,
    optimum,
    scan_alpha,
    solve_floor,
)


def test_ladder_fit_recovers_a_synthetic_alpha():
    truth = (0.5, 6.0, 1.7, 0.004)
    n = np.array([4.7, 13.0, 29.6, 66.0])
    curve = truth[1] + truth[2] * n ** (-truth[0]) + truth[3] * n
    alpha, c, a, s, rms = scan_alpha(n, curve)
    assert abs(alpha - truth[0]) < 0.03
    assert rms < 1e-4
    assert abs(c - truth[1]) < 0.01 and abs(s - truth[3]) < 1e-5


def test_floor_is_solved_exactly_on_the_base_pair():
    for beta in (0.30, 0.35, 0.50):
        e, b = solve_floor(beta)
        for d, measured in BASE:
            assert abs(e + b * (d / 1e9) ** -beta - measured) < 1e-9


def test_external_anchor_rejects_the_covering_number_beta():
    """A model we did not train says the data exponent is 0.3, not 0.5."""
    rows = {beta: res for beta, _e, _bpb, _p, res in beta_from_external()}
    assert abs(rows[0.30]) < 0.01
    assert rows[0.50] > 0.05


def test_the_interior_optimum_moves_with_the_token_budget():
    alpha, _c, a, s, _rms = scan_alpha(CAP_N, CAP_L)
    small = optimum(alpha, a, s, 2.15e6)
    big = optimum(alpha, a, s, 385.25e6)
    assert 20.0 < small < 24.0
    assert big > small
    assert abs(small - 21.8) < 1.0
