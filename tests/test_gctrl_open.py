"""The open-loop amplitude schedule must land where the closed loop measured it.

`GOpenLoop` replaces the live bump-mass read with the two measured facts (`p_inf * G^0.87 = 0.0483`,
`p(t) = p_inf + A*exp(-rate*t)`). Its endpoint amplitude is therefore a prediction, and the four recorded
GCtrl arms are the check: they ended at a = 0.3468 / 0.6129 / 0.7874 / 0.8898 for G = 2 / 4 / 8 / 16
(docs/MEASURED.md 17:55). If the schedule drifts off those, it is not holding the same band.
"""

import math

import pytest

from trainer.gctrl import GOpenLoop, g_of

MEASURED_A_INF = {2.0: 0.3468, 4.0: 0.6129, 8.0: 0.7874, 16.0: 0.8898}
WARM_P0 = 0.0905


@pytest.mark.parametrize("target,expected", sorted(MEASURED_A_INF.items()))
def test_the_schedule_ends_at_the_measured_amplitude(target, expected):
    ctrl = GOpenLoop(target=target).start(WARM_P0)
    assert ctrl.amplitude(10**6) == pytest.approx(expected, abs=0.005)


def test_it_holds_the_target_exactly_on_its_own_predicted_mass():
    for g in (2.0, 4.0, 8.0, 16.0):
        ctrl = GOpenLoop(target=g).start(WARM_P0)
        for step in (0, 25, 200, 5000):
            a = ctrl.amplitude(step)
            assert 0.0 <= a <= ctrl.a_max
            if a < ctrl.a_max:
                assert g_of(a, ctrl.mass(step)) == pytest.approx(g, rel=1e-9)
            # else: the target is under the ceiling G_max(p) = (1+a_max)/(1-a_max+2*a_max*p), which is
            # unreachable at G = 16 for p > 0.0816 (MATH 1.20) -- the amplitude is capped, as in the
            # closed loop, rather than jumping to a pole.


def test_the_amplitude_only_falls_and_starts_above_the_warm_read():
    ctrl = GOpenLoop(target=16.0).start(WARM_P0)
    seq = [ctrl.amplitude(s) for s in (0, 10, 50, 250, 5000)]
    assert seq == sorted(seq, reverse=True)
    # p(0) is above p_inf, so the first amplitude is larger than the endpoint
    assert seq[0] > seq[-1]


def test_an_unstarted_schedule_refuses_rather_than_returning_garbage():
    with pytest.raises(RuntimeError, match="start"):
        GOpenLoop(target=16.0).amplitude(0)
    with pytest.raises(RuntimeError, match="non-finite"):
        GOpenLoop(target=16.0).start(math.nan)
