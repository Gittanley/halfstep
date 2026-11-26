"""Hold the ternary boundary's gradient amplification `G` fixed while the bump mass drifts.

`trainer/qat.py::ternary_boundary` scales the straight-through gradient by `k = 1 + a*(2g-1)` and then
normalises each row by its own mean. With `p` the fraction of a row's weights inside the bump,
`mean(2g-1) = 2p-1`, so a row's mean multiplier is one scalar:

    G(a, p) = (1 + a) / (1 + a*(2p - 1))

Measured on 700-step micro/wt2 arms (`logs/knob_sweep_*`), the loss is a one-hump function of `G`:
best in 11-16, a cliff above ~21, and the same `a` that wins on one corpus diverges on another
(`a=0.95` -0.1219 on wt2 small, +7.9958 on TinyStories small). So `a` is not a constant of the method;
`G` is the quantity that wants holding, and holding it means moving `a` as `p` drifts during training.

The forward value is exactly `ternary_ste`'s, so a controller changes the search direction only and can
never invalidate a deployed artifact.
"""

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
    """Fraction of a weight matrix inside the bump, with the same per-row gamma the surrogate uses."""
    gamma = w.detach().abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    r = w.detach().abs() / gamma
    return float(((r - t).abs() < s).float().mean())


def live_mass(model, s=S_DEFAULT, t=T, limit=8):
    """Mean bump mass over the first `limit` wrapped weights: one estimate, not a full sweep."""
    masses = []
    for m in model.modules():
        b = getattr(m, "boundary", None)
        w = getattr(m, "weight", None)
        if b is None or not isinstance(w, torch.nn.Parameter):
            continue
        s_i = b[1] if len(b) > 1 else s
        masses.append(bump_mass(w, s=s_i, t=t))
        if len(masses) >= limit:
            break
    return float(np.mean(masses)) if masses else float("nan")


class GCtrl:
    """Set every wrapped layer's boundary amplitude so the row-mean multiplier stays inside the band."""

    def __init__(self, s=S_DEFAULT, target=G_TARGET, g_max=G_MAX, a_max=A_MAX, every=25):
        self.s = s
        self.target = target
        self.g_max = g_max
        self.a_max = a_max
        self.every = every

    def amplitude(self, p):
        """Largest amplitude whose amplification is <= max(target, measured band) and <= a_max."""
        caps = [self.a_max]
        for g in (self.target, self.g_max):
            a = solve_a(p, g)
            if a is not None:
                caps.append(a)
        # an unreachable target means p is low: stay at the ceiling rather than jump to a pole
        return float(min(max(min(caps), 0.0), self.a_max))

    def update(self, model):
        """Rewrite the boundary tuples in place. Returns (a, p, G) for the caller to log."""
        p = live_mass(model, s=self.s)
        a = self.amplitude(p)
        for m in model.modules():
            b = getattr(m, "boundary", None)
            if b is not None:
                m.boundary = (a, b[1], b[2])
        return a, p, g_of(a, p)
