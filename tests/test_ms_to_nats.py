"""MATH 1.29 as a decision rule: the per-millisecond price is monotone and reproduces the Muon pair."""

from __future__ import annotations

import math

from bench.ms_to_nats import COMPONENTS, STEP_MS, check, gain


def test_gain_is_monotone_and_bounded():
    assert gain(0.0, 0.5) == 0.0
    assert gain(0.9, 0.5) > gain(0.5, 0.5) > gain(0.1, 0.5)
    assert math.isclose(gain(0.5, 0.572), 0.572 * math.log(2.0), rel_tol=1e-12)


def test_the_known_pair_is_bracketed():
    assert check()


def test_no_component_is_a_whole_step():
    assert all(0 < ms < STEP_MS for _, ms in COMPONENTS)
