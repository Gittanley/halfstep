"""The level fit must beat the ODE identification on the same curve, at the recorded noise level."""

import numpy as np

from bench.sindy_curve import attempt, level_fit_error


def test_level_fit_beats_ode_identification_under_eval_noise():
    rng = np.random.default_rng(0)
    s = np.arange(1, 30001.0)
    y = 2.0 + 2.0 * s ** (-0.190) + rng.normal(0.0, 0.2765, s.size)  # 0.2765 = recorded eval noise
    c_ode, _, _, _ = attempt(y)
    c_level, err = level_fit_error(y)
    assert abs(c_level - 0.190) < 0.02, c_level
    assert abs(c_ode - 0.190) > 2 * abs(c_level - 0.190), (c_ode, c_level)
    assert err < 0.15, err
