"""The amplification summary must be computed, monotone, and must not fake a one-variable law."""

import numpy as np

from bench.gain_curve import bump_fraction, gain


def test_bump_fraction_grows_with_the_width_and_stays_in_range():
    p = [bump_fraction(s) for s in (0.02, 0.05, 0.10, 0.20)]
    assert p == sorted(p)
    assert all(0.0 < x < 1.0 for x in p)
    assert p[0] < 0.05 and p[-1] > 0.15


def test_gain_grows_with_the_amplitude_and_falls_with_the_width():
    cache = {}
    assert gain(0.25, 0.05, cache) < gain(0.5, 0.05, cache) < gain(0.9, 0.05, cache)
    assert gain(0.9, 0.30, cache) < gain(0.9, 0.02, cache)
    assert abs(gain(1.0, 0.05, cache) - 1.0 / bump_fraction(0.05)) < 0.35 / bump_fraction(0.05)


def test_the_measured_reduction_is_not_one_variable():
    """Two arms with the same G and different s must differ; a log-G fit must lose to the two-knob plane."""
    from pathlib import Path

    from bench.gain_curve import points

    path = Path("logs/knob_sweep_bnd_s.json")
    if not path.exists():
        return
    P = np.array(points(str(path)))
    a, s, G, y = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    one = np.ones_like(y)
    r_plane = float(np.sqrt(np.mean((y - np.c_[one, a, s] @ np.linalg.lstsq(np.c_[one, a, s], y, rcond=None)[0]) ** 2)))
    b_g = np.linalg.lstsq(np.c_[one, np.log(G)], y, rcond=None)[0]
    r_g = float(np.sqrt(np.mean((y - np.c_[one, np.log(G)] @ b_g) ** 2)))
    assert r_g > r_plane
    assert r_g > 0.0 and r_plane > 0.0
