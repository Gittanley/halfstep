"""The b fit recovers a known slope, and the window control is reported, not hidden."""

from __future__ import annotations

import math

from bench.slope import fit_slope


def synthetic(b, steps=700, n=40, offset=1.0):
    """A curve that follows L = offset - b ln(step) exactly."""
    return [offset - b * math.log(max(1.0, steps * (i + 1) / n)) for i in range(n)]


def test_recovers_known_slope():
    for b in (0.3, 0.572, 0.9):
        assert abs(fit_slope(synthetic(b), 700) - b) < 1e-9


def test_short_curves_are_refused():
    assert fit_slope([1.0] * 5, 700) is None
