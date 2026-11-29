"""The noise-scale estimator is arithmetic; these pin the algebra, not a model.

With per-sample gradient mean G and per-sample variance tr(Sigma), a mean over B samples has
E|G_B|^2 = |G|^2 + tr(Sigma)/B. `fit_noise` recovers (tr Sigma, |G|^2, B_noise) from that line.
"""

import pytest

from bench.gns import fit_noise


def _means(a, b, tr_sigma, g2):
    return {a: g2 + tr_sigma / a, b: g2 + tr_sigma / b}


def test_two_batch_sizes_recover_the_noise_scale():
    tr_sigma, g2 = 4.0, 1.0
    got_tr, got_g2, b_noise = fit_noise([8, 32], _means(8, 32, tr_sigma, g2))
    assert got_tr == pytest.approx(tr_sigma, rel=1e-9)
    assert got_g2 == pytest.approx(g2, rel=1e-9)
    assert b_noise == pytest.approx(4.0, rel=1e-9)


def test_the_estimate_scales_with_the_noise_it_is_given():
    _, _, small = fit_noise([8, 32], _means(8, 32, 1.0, 1.0))
    _, _, big = fit_noise([8, 32], _means(8, 32, 4.0, 1.0))
    assert big == pytest.approx(4 * small, rel=1e-9)


def test_an_unphysical_line_is_reported_as_no_finite_noise_scale():
    """The measured pathology (negative tr Sigma on 3 of 60 micro steps) must not come back as a number."""
    worst = {8: 1.0, 32: 2.0}  # "more samples, bigger norm": impossible for a noiseless mean, so slope < 0
    tr_sigma, g2, b_noise = fit_noise([8, 32], worst)
    assert tr_sigma < 0.0
    assert b_noise == float("inf")


def test_more_sizes_still_fit_one_line():
    tr_sigma, g2 = 2.5, 0.75
    points = {b: g2 + tr_sigma / b for b in (4, 8, 16, 32)}
    got_tr, got_g2, b_noise = fit_noise([4, 8, 16, 32], points)
    assert got_tr == pytest.approx(tr_sigma, rel=1e-6)
    assert b_noise == pytest.approx(tr_sigma / g2, rel=1e-6)
