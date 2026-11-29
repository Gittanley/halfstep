"""bench/controller_pred.py -- pre-registered predictions for the five step-mask controllers (CPU only).

The race is queued as GPU ids 88 (anneal), 89 (closed loop G=4), 90 (constant reach), 91 (fixed amplitude at
a flat LR), 92 (flat LR, no mask) and 93 (amplitude follows the LR). Recording what each controller PREDICTS
before the arms land is the only way to learn from the outcome instead of narrating it.

The model is the reach arithmetic of MATH 1.44, which is exact:

    eps_r(t) = lr(t) / gamma               (one step's weight motion in units of the row scale)
    reach(t) = eps_r(t) * (1 + a(t))       (how far the mask can move a settled weight in one step)
    pumped   = sum_t a(t) * reach(t)       (the amount of extra motion the mask injects, all steps)
    late     = the share of `pumped` that happens after step 1000

`pumped` is not a loss, but it orders the arms: two controllers that inject the same motion in the same window
cannot differ, and one that injects its motion early and one that injects it late differ exactly there.

    python -m bench.controller_pred
"""

from __future__ import annotations

import math

import numpy as np

STEPS = 3000
LR = 1.5e-3
WARMUP = 100
MIN_FRAC = 0.1
A_MAX = 0.9315
GAMMA = 0.04296  # mean row scale of ck.pt-090000.pt, measured in bench/stepmask_sim.py
P0 = 0.0905  # warm-start bump mass (measured)
TARGET_G = 4.0


def lr_sched(step, min_frac=MIN_FRAC, total=STEPS):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    p = min(1.0, (step - WARMUP) / max(1, total - WARMUP))
    return LR * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * p)))


def amp_controller(name, step, lr_now):
    """The amplitude each queued controller asks for at `step`; mirrors trainer/loop.py::StepMask."""
    if name == "pinned":
        return A_MAX
    if name == "anneal1000":
        return A_MAX * max(0.0, 1.0 - step / 1000.0)
    if name == "reach035":
        eps_r = lr_now / GAMMA
        return min(max(0.035 / eps_r - 1.0, 0.0), 9.0)
    if name == "follow":
        return A_MAX * min(1.0, lr_now / LR)
    if name == "gctrl4":
        # closed loop on the bump mass: a = a_max (G-1)/(G + 2p - 1) with p decaying toward its floor
        p = 0.005 + (P0 - 0.005) * math.exp(-0.03 * step)
        return min(A_MAX, A_MAX * (TARGET_G - 1.0) / (TARGET_G + 2.0 * p - 1.0) / 1.0)
    if name == "none":
        return 0.0
    raise ValueError(name)


def curves(name, min_frac=MIN_FRAC):
    amps, reaches, eps = [], [], []
    for step in range(STEPS):
        lr_now = lr_sched(step, min_frac)
        e = lr_now / GAMMA
        a = amp_controller(name, step, lr_now)
        amps.append(a)
        eps.append(e)
        reaches.append(e * (1.0 + a))
    return np.array(amps), np.array(reaches), np.array(eps)


CONTROLLERS = ("none", "pinned", "anneal1000", "reach035", "follow", "gctrl4")


def table(min_frac=MIN_FRAC):
    rows = []
    for name in CONTROLLERS:
        a, reach, eps = curves(name, min_frac)
        pumped = float((a * reach).sum())
        late = float((a * reach)[1000:].sum()) / pumped if pumped > 0 else 0.0
        rows.append((name, float(a.mean()), float(reach[1000:].mean()), pumped, late))
    return rows


def main(argv=None):
    del argv
    print("%-11s %8s %10s %10s %8s" % ("controller", "mean a", "reach late", "pumped", "late share"))
    for name, a, reach_late, pumped, late in table():
        print("%-11s %8.4f %10.4f %10.4f %8.3f" % (name, a, reach_late, pumped, late))
    print("\nflat LR (ids 91/92, --min-lr-frac 1.0):")
    for name, a, reach_late, pumped, late in table(min_frac=1.0):
        print("%-11s %8.4f %10.4f %10.4f %8.3f" % (name, a, reach_late, pumped, late))
    print(
        "\nPREDICTED order (most pumped motion first): "
        + " > ".join(n for n, *_ in sorted(table(), key=lambda r: -r[3]) if n != "none")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
