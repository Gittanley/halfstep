"""The boundary controller: the amplification round-trips, the caps bind, and the forward value is untouched."""

import torch

from trainer.configs import MICRO
from trainer.gctrl import A_MAX, G_MAX, GCtrl, bump_mass, g_of, solve_a
from trainer.model import TinyLM
from trainer.qat import apply_qat


def test_solve_a_inverts_the_amplification():
    for p in (0.005, 0.017, 0.043, 0.1, 0.2, 0.3, 0.45):
        a = solve_a(p, 13.0)
        assert a is not None
        assert abs(g_of(a, p) - 13.0) < 1e-9


def test_the_caps_bind_where_no_amplitude_reaches_the_target():
    ctrl = GCtrl()
    dominated = ctrl.amplitude(0.0005)  # p near 0 puts the pole at a=1: must stay capped
    assert dominated <= A_MAX
    assert g_of(dominated, 0.0005) <= G_MAX + 1e-9
    # a heavy bump cannot reach G=13 inside a <= 1: the controller must stay at the ceiling, not overshoot
    high = ctrl.amplitude(0.45)
    assert 0.0 <= high <= A_MAX
    assert g_of(high, 0.45) <= 13.0 + 1e-9


def test_update_moves_the_amplitude_and_not_the_forward_value():
    torch.manual_seed(0)
    model = TinyLM(MICRO.model)
    apply_qat(model, acts="token", boundary=(0.5, 0.05, "gauss"))
    idx = torch.randint(0, MICRO.model.vocab, (2, MICRO.model.ctx))
    before = model(idx).detach()
    ctrl = GCtrl(target=13.0)
    a, p, gg = ctrl.update(model)
    after = model(idx).detach()
    assert 0.0 <= a <= A_MAX
    assert gg == g_of(a, p)
    assert torch.equal(before, after), "the boundary only rescales the backward pass"
    amps = {m.boundary[0] for m in model.modules() if getattr(m, "boundary", None) is not None}
    assert amps == {a}, "every wrapped layer is set to the same amplitude"


def test_bump_mass_is_the_fraction_inside_the_bump():
    w = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 4.0]])
    # row 0: gamma 1, radii all 1 -> nothing inside (|r-0.5| = 0.5); row 1: gamma 1, radii 0,0,0,4
    assert bump_mass(w, s=0.05) == 0.0
    assert 0.0 < bump_mass(w, s=0.6) <= 1.0
