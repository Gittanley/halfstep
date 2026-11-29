"""The controller's switch-off must fire at its own equilibrium mass and must latch (docs/MATH.md 1.52)."""

import torch

from trainer import gctrl
from trainer.gctrl import P_EXP, P_INF_COEF, GCtrl


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4, 4))
        self.boundary = (0.5, 0.05)


def _model():
    return torch.nn.ModuleList([_Layer()])


def _mass(monkeypatch, value):
    monkeypatch.setattr(gctrl, "live_mass", lambda *_a, **_k: value)


def test_off_zero_never_stops_and_off_latches_below_equilibrium(monkeypatch):
    ctrl = GCtrl(target=16.0)
    p_eq = P_INF_COEF * ctrl.target**-P_EXP
    assert 0.0040 < p_eq < 0.0047  # 0.0483 * 16**-0.87
    model = _model()

    _mass(monkeypatch, 0.05)
    a_plain, _p, _g = GCtrl(target=16.0, off=0.0).update(model)
    assert a_plain > 0.0  # off=0 never stops the bump, however low the mass goes

    stopper = GCtrl(target=16.0, off=1.2)
    a_high, _p, _g = stopper.update(model)
    assert a_high == a_plain
    assert not stopper._stopped

    # A weight population at its own equilibrium mass stops the bump, and it stays stopped even when the
    # mass bounces back up: churn is what the switch exists to avoid, so re-engaging would undo the gain.
    _mass(monkeypatch, 0.9 * p_eq)
    a_stopped, _p, g_low = stopper.update(model)
    assert a_stopped == 0.0
    assert g_low == 1.0  # no amplification at all
    assert stopper._stopped

    _mass(monkeypatch, 0.05)
    assert stopper.update(model)[0] == 0.0
