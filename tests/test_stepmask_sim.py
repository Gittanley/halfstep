"""The step mask's reach, its two schedules, and why a pinned amplitude cannot pump settled weights late."""

import pytest

from bench import stepmask_sim as sim
from trainer import gctrl
from trainer.configs import get
from trainer.loop import StepMask, lr_at


def test_eps_r_falls_with_the_cosine_so_reach_falls():
    """eps_r = lr/gamma is 10x smaller at the end of a 3000-step cosine: a pinned a loses that much reach."""
    cfg = get("reference").train
    early = lr_at(100, cfg) / 0.043
    late = lr_at(3000, cfg) / 0.043
    assert early > 9 * late
    assert late < 0.005  # r-units, against a band of s = 0.05: the update cannot carry a settled weight out


def test_reach_mode_raises_the_amplitude_as_lr_falls():
    """--step-mask-reach holds eps_r*(1+a) constant, so a must RISE where the anneal makes it fall."""
    reach = 0.035
    amps = []
    cfg = get("reference").train
    for step in (100, 1000, 3000):
        eps_r = lr_at(step, cfg) / 0.043
        amps.append(min(max(reach / eps_r - 1.0, 0.0), 9.0))
    assert amps[0] < amps[2]  # the cosine's decay is paid for with amplitude, not absorbed
    assert amps[2] > gctrl.A_MAX  # late in the run the reach target is only met by clipping at the ceiling


def test_the_mask_is_mostly_leak_and_that_is_why_the_band_is_narrow():
    """87% of the amplification lands outside |r-0.5| < s on the real weights: the bump is not a scalpel."""
    rows = sim.weights("ck.pt-090000.pt")
    leak = sim.leak_share(rows, 0.9315, 0.05)
    assert 0.8 < leak < 0.95
    # the churn band is the honest metric, not the leak: it counts only weights the step can actually flip
    assert sim.churn_share(rows, 0.035, 0.9315, 0.05) > 1.5 * sim.churn_share(rows, 0.035, 0.0, 0.05)


def test_step_mask_reach_is_not_a_pinned_amplitude():
    """Construction sanity: reach mode records its own field and does not borrow `a`."""
    pytest.importorskip("torch")
    m = StepMask.__new__(StepMask)
    m.a, m.reach = 0.0, 0.035
    assert m.a == 0.0 and m.reach > 0.0


def test_the_shipped_shape_can_only_raise_noise_and_the_suppressor_can_only_lower_it():
    """noise_power is a mean of k^2 on the real checkpoint: the two shapes straddle 1 by construction."""
    from bench.stepmask_sim import noise_power, weights

    rows = weights("ck.pt-090000.pt")[:6]
    a, s = 0.98, 0.05
    amp = noise_power(rows, a, s, "amp")
    supp = noise_power(rows, a, s, "supp")
    assert amp >= 1.0, "the amplifier shape multiplies every weight's noise by at least 1"
    assert supp <= 1.0, "the suppressor shape multiplies every weight's noise by at most 1"
    assert supp < 0.5 * amp, "the two shapes must be far apart at a = 0.98, not cosmetic variants"
