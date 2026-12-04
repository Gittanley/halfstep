"""The pump: `tests/test_p_decay.py` pins the exponential-plus-floor fit used by bench/p_decay.py."""
import numpy as np
import pytest

from bench.p_decay import fit


def test_recovers_known_floor_and_rate():
    rate, p_inf, a = 0.03, 0.0042, 0.08
    t = np.arange(0, 400, 25.0)
    y = p_inf + a * np.exp(-rate * t)
    got_inf, got_a, got_rate, rms = fit(list(zip(t, y, strict=True)))
    assert abs(got_inf - p_inf) < 5e-4
    assert abs(got_a - a) / a < 0.25  # the amplitude was unpacked and never asserted
    assert abs(got_rate - rate) / rate < 0.15
    assert rms < 1e-3  # grid resolution on rate, not model error


def test_refuses_a_trace_too_short_to_fit():
    with pytest.raises(ValueError, match="at least 4 points"):
        fit([(0, 0.05), (25, 0.04), (50, 0.03)])
