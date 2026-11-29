"""Segmentation on a smooth curve finds breakpoints anyway -- that is the control this tool needs."""

import numpy as np

from bench.curve_breaks import find_breaks, two_segment


def test_breakpoints_appear_in_a_pure_power_law():
    """A power law has no regime change; if PELT still reports one, a breakpoint alone proves nothing."""
    s = np.arange(1, 20001, dtype=float)
    y = 2.0 + 3.0 * s ** (-0.19)
    _, _, breaks = find_breaks(y, min_size=10)
    assert len(breaks) >= 2, breaks  # last element is always the end of the series


def test_splitting_a_power_law_makes_extrapolation_worse():
    s = np.arange(1, 20001, dtype=float)
    y = 2.0 + 3.0 * s ** (-0.19)
    one, two = two_segment([("synthetic", "arm", y)], frac=0.25)
    assert two[0] > one[0], (two[0], one[0])
