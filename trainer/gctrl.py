"""Hold the ternary boundary's gradient amplification `G` fixed while the bump mass drifts.

`trainer/qat.py::ternary_boundary` scales the straight-through gradient by `k = 1 + a*(2g-1)` and then
normalises each row by its own mean. With `p` the fraction of a row's weights inside the bump,
`mean(2g-1) = 2p-1`, so a row's mean multiplier is one scalar:

    G(a, p) = (1 + a) / (1 + a*(2p - 1))

Measured on 700-step micro/wt2 arms (`logs/knob_sweep_*`), the loss is a one-hump function of `G`:
flat to 0.010 over 11-21, a cliff above ~21, and the same `a` that wins on one corpus diverges on another
(`a=0.95` -0.1219 on wt2 small, +7.9958 on TinyStories small). So `a` is not a constant of the method;
`G` is the quantity that wants holding, and holding it means moving `a` as `p` drifts during training.

The forward value is exactly `ternary_ste`'s, so a controller changes the search direction only and can
never invalidate a deployed artifact.
"""

import math

import numpy as np
import torch

A_MAX = 0.98
G_TARGET = 13.0
G_MAX = 18.0
S_DEFAULT = 0.05
T = 0.5


def g_of(a, p):
    """Mean row multiplier for amplitude `a` and bump mass `p`."""
    return (1.0 + a) / (1.0 + a * (2.0 * p - 1.0))


def solve_a(p, target=G_TARGET):
    """Inverse of `g_of` in `a`; None when no non-negative `a` reaches `target`."""
    den = 1.0 - target * (2.0 * p - 1.0)
    if den <= 0.0:
        return None
    return (target - 1.0) / den


def bump_mass(w, s=S_DEFAULT, t=T):
    """`E[g]` for a weight matrix, with the same per-row gamma the surrogate uses.

    This is the GAUSSIAN mean `exp(-((|w|/gamma - t)/s)^2)`, not the hard fraction `|r - t| < s`: the
    surrogate's row normaliser is `mean(k) = 1 + a*(2*E[g] - 1)`, so `E[g]` is the quantity that
    predicts `G`. On `data/ste_dump.npz` at s = 0.05 the hard fraction is 1.13x larger.
    """
    gamma = w.detach().abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    r = w.detach().abs() / gamma
    return float(torch.exp(-(((r - t) / s) ** 2)).mean())


def live_mass(model, s=S_DEFAULT, t=T, rows=4):
    """Mean bump mass over every wrapped weight, with rows strided to keep the read cheap.

    Covering ALL tensors matters: per-tensor mass spans 0.052-0.099 on `ck.pt-090000.pt`, and reading
    only the first eight tensors measured 0.0786 against a true 0.0882 (-11%), which quietly retargets
    `G`. Rows inside a tensor are alike, so `w[::rows]` keeps the estimate honest at a quarter of the
    work (stride, not prefix).
    """
    masses = []
    for m in model.modules():
        b = getattr(m, "boundary", None)
        w = getattr(m, "weight", None)
        if b is None or not isinstance(w, torch.nn.Parameter) or w.dim() != 2:
            continue
        s_i = b[1] if len(b) > 1 else s
        masses.append(bump_mass(w[::rows], s=s_i, t=t))
    return float(np.mean(masses)) if masses else float("nan")


# The equilibrium bump mass of the CONTROLLED dynamics is a power of the target (four measured traces,
# G = 2/4/8/16: p_inf * G^0.87 = 0.0483, constant to 1.2%), and p(t) reaches it as
# p_inf + A*exp(-rate*t) with rate 0.0207-0.0402 per step. Both were measured, so `a(t)` can be written
# down instead of measured: the open loop keeps the same band and drops the per-update `live_mass` read,
# which is the controller's whole step cost (r = 1.079, worth 0.043 nats at equal wall clock).
P_INF_COEF = 0.0483
P_EXP = 0.87
P_RATE = 0.0355


class GOpenLoop:
    """Set the boundary amplitude from the measured `p(t)` law instead of from a live read of the weights."""

    def __init__(self, target=G_TARGET, s=S_DEFAULT, a_max=A_MAX, rate=P_RATE):
        self.target = float(target)
        self.s = s
        self.a_max = a_max
        self.rate = rate
        self.p0 = None
        self.p_inf = P_INF_COEF * self.target ** -P_EXP

    def start(self, p0):
        """Fix the one measurement the schedule needs: the bump mass at step 0."""
        self.p0 = float(p0)
        if not math.isfinite(self.p0):
            raise RuntimeError(
                "GOpenLoop.start got a non-finite bump mass (%r): no layer carries a boundary tuple, so "
                "the schedule has nothing to follow. Pass --boundary A S or --qat." % (p0,)
            )
        return self

    def mass(self, step):
        if self.p0 is None:
            raise RuntimeError("GOpenLoop.start(p0) must be called before mass()/amplitude()")
        return self.p_inf + (self.p0 - self.p_inf) * math.exp(-self.rate * float(step))

    def amplitude(self, step):
        p = self.mass(step)
        a = solve_a(p, self.target)
        if a is None:  # target unreachable at this mass: hold the ceiling rather than jump to a pole
            return float(self.a_max)
        return float(min(max(a, 0.0), self.a_max))

    def update(self, model, step=0):
        a = self.amplitude(step)
        for m in model.modules():
            b = getattr(m, "boundary", None)
            if b is not None:
                m.boundary = (a, *b[1:])  # keep the width and any explicit shape
        p = self.mass(step)
        return a, p, g_of(a, p)


class GCtrl:
    """Set every wrapped layer's boundary amplitude so the row-mean multiplier stays inside the band."""

    def __init__(self, s=S_DEFAULT, target=G_TARGET, g_max=G_MAX, a_max=A_MAX, every=25, off=0.0):
        self.s = s
        self.target = target
        self.g_max = g_max
        self.a_max = a_max
        self.every = every
        self.off = off  # stop the bump once the live mass reaches `off * p_inf` (MATH 1.52)
        self.p_inf = P_INF_COEF * target**-P_EXP
        self._stopped = False

    def amplitude(self, p):
        """Largest amplitude whose amplification is <= max(target, measured band) and <= a_max."""
        caps = [self.a_max]
        for g in (self.target, self.g_max):
            a = solve_a(p, g)
            if a is not None:
                caps.append(a)
        # an unreachable target means p is low: stay at the ceiling rather than jump to a pole
        return float(min(max(min(caps), 0.0), self.a_max))

    def update(self, model, step=None):  # noqa: ARG002 - parity with GOpenLoop.update
        """Rewrite the boundary tuples in place. Returns (a, p, G) for the caller to log.

        `step` is accepted for signature parity with `GOpenLoop`, which needs it; the closed loop reads
        the weights instead and ignores it."""
        p = live_mass(model, s=self.s)
        # A held target amplification is a finite-horizon lever (MATH 1.52): past its own equilibrium the
        # band has no population left to steer, so the same multiplier only flips codes. Latch off.
        if self.off > 0.0 and not self._stopped and p <= self.off * self.p_inf:
            self._stopped = True
        a = 0.0 if self._stopped else self.amplitude(p)
        for m in model.modules():
            b = getattr(m, "boundary", None)
            if b is not None:
                m.boundary = (a, *b[1:])  # keep the width and any explicit shape
        return a, p, g_of(a, p)
