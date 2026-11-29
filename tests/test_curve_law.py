"""The curve law is checked on data whose answer is known, not on the logs it was fitted to."""

import numpy as np

from bench.curve_law import bins, fit_power, fit_power_fixed_c, steps_to_target


def synth(a=2.0, b=3.0, c=0.13, n=20000, noise=0.0, seed=0):
    s = np.arange(1, n + 1, dtype=float)
    y = a + b * s ** (-c)
    if noise:
        y = y + np.random.default_rng(seed).normal(0.0, noise, n)
    return y


def test_fit_power_recovers_a_known_exponent():
    a, b, c = fit_power(*bins(synth(c=0.13)))
    assert abs(c - 0.13) < 0.002, c
    assert abs(a - 2.0) < 0.02 and abs(b - 3.0) < 0.05


def test_bins_are_inside_the_curve_and_ordered():
    y = synth(noise=0.5, n=20000)
    s, ls = bins(y, 64)
    assert s.size == ls.size > 10
    assert np.all(np.diff(s) > 0)  # log-spaced steps, strictly increasing
    assert s[0] >= 1 and s[-1] <= y.size


def test_steps_to_target_is_exact_on_a_clean_curve():
    """No noise: the fit sees the true shape, so the crossing step must be recovered."""
    y = synth(c=0.13)
    e, ratios = steps_to_target([("synthetic", "arm", y)])
    assert e.size == 1
    assert abs(float(np.log(ratios[0]))) < 0.02, ratios


def test_fixed_c_recovers_the_amplitude():
    """Holding c at a known value must recover B exactly, else the gap test proves nothing."""
    s = np.arange(1, 5001, dtype=float)
    y = -0.2 + 0.9 * s ** (-0.194)
    a, b = fit_power_fixed_c(s, y, 0.194)
    assert abs(a + 0.2) < 1e-9 and abs(b - 0.9) < 1e-9, (a, b)
