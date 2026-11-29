"""The synthetic sandbox: one self-check on its arithmetic, one on its determinism.

It is a geometry tool, not a ranking tool (MATH 1.45), so the tests pin what it can be trusted for: the
shipped mask shape is a suppressor away from the threshold, and a seeded run repeats exactly.
"""

import numpy as np

from bench.flip_law import A_MAX, S_BAND, _amp, _band, run


def test_the_shipped_shape_suppresses_far_weights_and_amplifies_the_threshold():
    r = np.array([0.0, 0.5, 1.0])
    k = 1.0 + A_MAX * (2.0 * _band(r, S_BAND) - 1.0)
    assert k[1] > 1.9  # at the threshold: 1 + a
    assert abs(k[0] - (1.0 - A_MAX)) < 1e-3  # far below: 1 - a, i.e. 7% of the step
    assert 1.0 - A_MAX <= k[2] <= 1.0  # r = 1 is far from the threshold, so it lands near the floor


def test_the_reach_solver_clips_at_the_cap_and_never_goes_negative():
    assert _amp(0.0, 1e-3) == 0.0
    assert abs(_amp(1e-3 * (1.0 + 0.5), 1e-3) - 0.5) < 1e-9  # exactly the amplitude for that reach
    assert _amp(10.0, 1e-6) == A_MAX


def test_two_runs_with_the_same_seed_agree_and_the_loss_is_finite():
    a = run("pinned", steps=40, n=400, seed=3)
    b = run("pinned", steps=40, n=400, seed=3)
    assert a["loss"] == b["loss"]
    assert np.isfinite(a["loss"])
    assert a["chatter"] <= 1.0
