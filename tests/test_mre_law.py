"""Tests for the quantiser error law: 1/L rounding plus clipping, not a fitted square root."""

import math

from bench.mre_law import MEASURED, k_of, k_star, mre_closed, mre_theory


def test_the_grid_rule_is_the_deployed_one():
    assert k_of(2) < k_of(3) < k_of(8) < k_of(255)
    assert k_of(255) == 4.0
    assert abs(k_of(3) - (1.0 + 0.4 * math.log2(3))) < 1e-12


def test_the_closed_form_equals_the_quadrature_where_clipping_is_negligible():
    for levels in (64, 255):
        a, b = mre_closed(levels), mre_theory(levels)
        assert abs(a["total"] - b["total"]) < 0.02 * b["total"]
        assert a["clip"] < 0.02 * a["total"]


def test_the_in_range_term_is_one_over_levels():
    # pin the grid width: k itself grows with the level count, which is a separate effect
    a, b = mre_closed(64, k=4.0)["in_range"], mre_closed(256, k=4.0)["in_range"]
    assert abs(b * 256 - a * 64) < 1e-6


def test_the_measured_ladder_is_predicted_at_every_level():
    for levels, meas in MEASURED.items():
        pred = mre_closed(levels)["total"]
        assert abs(pred - meas) / meas < 0.15, (levels, pred, meas)


def test_clipping_is_what_makes_the_small_end_look_like_a_square_root():
    frac = {n: mre_closed(n)["clip"] / mre_closed(n)["total"] for n in MEASURED}
    assert frac[2] > 0.3 and frac[255] < 0.01
    assert frac[2] > frac[4] > frac[16] > frac[64]


def test_the_deployed_width_is_optimal_at_the_small_end_and_too_wide_at_the_large_one():
    for levels in (2, 3, 4):
        best, _ = k_star(levels)
        assert abs(k_of(levels) - best) <= 0.2, (levels, k_of(levels), best)
    best255, _ = k_star(255)
    assert k_of(255) - best255 > 0.5  # the cap at 4 sigma is wider than the error optimum
    assert mre_theory(255, k=best255)["total"] < 0.9 * mre_theory(255, k=k_of(255))["total"]
