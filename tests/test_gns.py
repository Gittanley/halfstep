"""The noise-scale estimator is arithmetic; these pin the algebra, not a model.

With per-sample gradient mean G and per-sample variance tr(Sigma), a mean over B samples has
E|G_B|^2 = |G|^2 + tr(Sigma)/B. Choosing tr(Sigma) = 4 and |G|^2 = 1 makes B_noise = 4 exactly.
"""

import pytest

from bench.gns import noise_scale


def _norms(a, b, tr_sigma, g2):
    return g2 + tr_sigma / a, g2 + tr_sigma / b


def test_two_batch_sizes_recover_the_noise_scale():
    tr_sigma, g2 = 4.0, 1.0
    na2, nb2 = _norms(8, 32, tr_sigma, g2)
    got_tr, got_g2, b_noise = noise_scale(na2, nb2, 8, 32)
    assert got_tr == pytest.approx(tr_sigma, rel=1e-9)
    assert got_g2 == pytest.approx(g2, rel=1e-9)
    assert b_noise == pytest.approx(4.0, rel=1e-9)


def test_the_estimate_scales_with_the_noise_it_is_given():
    _, _, small = noise_scale(*_norms(8, 32, 1.0, 1.0), 8, 32)
    _, _, big = noise_scale(*_norms(8, 32, 4.0, 1.0), 8, 32)
    assert big == pytest.approx(4 * small, rel=1e-9)


def test_a_bigger_batch_must_be_bigger():
    with pytest.raises(ValueError, match="bigger batch must be larger"):
        noise_scale(1.0, 1.0, 16, 16)
