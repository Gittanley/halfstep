"""Oscillation dampening (Nagel et al. 2022, arXiv:2203.11086) is a BACKWARD-only term.

Two things can go wrong and both are silent: the forward value drifts away from `ternary_ste`'s codes
(which would change the model the exporter ships), or the dampening term lands as a value instead of a
gradient (which would make the arm a no-op with a different loss printout). Both are pinned here.
"""

from __future__ import annotations

import torch

from trainer.qat import ternary_boundary, ternary_ste


def _grad(w, **kw):
    x = w.clone().requires_grad_(True)
    out = ternary_boundary(x, **kw)
    out.sum().backward()
    return out.detach(), x.grad.detach()


def test_dampening_leaves_the_forward_value_exactly_unchanged():
    torch.manual_seed(0)
    w = torch.randn(8, 16, dtype=torch.float64) * 0.4
    base = ternary_ste(w, t=0.5)
    for dampen in (0.0, 0.5, 4.0):
        out, _g = _grad(w, a=0.9315, s=0.05, dampen=dampen)
        assert torch.equal(out, base), "dampen=%g changed the quantised weights" % dampen


def test_dampening_adds_exactly_lambda_times_the_residual_to_the_gradient():
    torch.manual_seed(1)
    w = torch.randn(6, 8, dtype=torch.float64) * 0.5
    _o, g0 = _grad(w, a=0.9315, s=0.05)
    lam = 0.7
    _o, g1 = _grad(w, a=0.9315, s=0.05, dampen=lam)
    gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    resid = (w - ternary_ste(w, t=0.5)) / gamma
    # the pull is toward the grid point: same sign as the residual, so the step moves w back onto it
    err = (g1 - g0 - lam * resid).abs().max().item()
    assert err < 1e-9, "dampening did not add lambda*(w-Q(w))/gamma: max err %.3e" % err
    # resid exceeds half a grid step only where the code clipped at |code| = 1 (outlier rows), so bound
    # it on the weights that are actually inside the grid
    inner = (w.abs() <= gamma).squeeze(1)
    assert (resid[inner].abs() <= 0.5 + 1e-12).all(), "residual bound broken inside the grid, gamma is wrong"
