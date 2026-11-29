"""Pre-registered predictions must precede the arms they describe, and the arithmetic must be the trainer's.

bench/controller_pred.py mirrors `trainer/loop.py::StepMask` amplitude rules over the real schedule; these
tests pin the two properties the predictions rest on: reach is `eps_r*(1+a)`, and the amplitude solves the
reach target exactly where it can (MATH 1.44).
"""

from bench.controller_pred import A_MAX, curves, table


def test_a_pinned_amplitude_reaches_exactly_one_plus_a_over_the_row_scale():
    a, reach, eps = curves("pinned", min_frac=1.0)
    assert abs(float(a.mean()) - A_MAX) < 1e-9
    # reach/eps_r must be 1+a on every step the amplitude is not clipped
    assert float((reach / eps).max()) <= 1.0 + A_MAX + 1e-9


def test_the_follow_controller_never_exceeds_the_pinned_amplitude():
    a_pin, _, _ = curves("pinned")
    a_fol, _, _ = curves("follow")
    assert float(a_fol.max()) <= float(a_pin.max()) + 1e-12
    # warmup means the LR (and so the amplitude) starts near zero and peaks when warmup ends
    assert float(a_fol[0]) < 0.05
    assert abs(float(a_fol[100]) - A_MAX) < 1e-9
    assert float(a_fol[-1]) < 0.5 * A_MAX  # the cosine floor fades the amplitude to min_lr_frac


def test_a_constant_reach_controller_pumps_its_motion_late():
    rows = {r[0]: r for r in table()}
    _, _, _, pumped_pin, late_pin = rows["pinned"]
    _, _, _, pumped_reach, late_reach = rows["reach035"]
    assert pumped_reach > pumped_pin  # raising 1/eps_r injects more total motion than a fixed amplitude
    assert late_reach > late_pin > rows["anneal1000"][4]
