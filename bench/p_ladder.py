"""Does the bump mass keep emptying over a whole run? (CPU, seconds)

`bench/p_decay.py` fitted `p = p_inf + A exp(-rate t)` on 300-step controller traces, where the floor was
extrapolated rather than observed. The run wrote a checkpoint every 5,000 steps, so the same quantity can be
read directly along the whole 90k-step ladder: if the exponential-plus-floor form holds, p must flatten
near the fitted floor and the per-tensor spread must stay inside `G_MAX`.

    python -m bench.p_ladder
"""

from __future__ import annotations

import glob
import re

import numpy as np
import torch

from bench.mass_spread import load
from trainer import gctrl

CK_RE = re.compile(r"ck\.pt-(\d+)\.pt$")


def read(path):
    model = load(path)
    p = float(gctrl.live_mass(model))
    per = []
    for m in model.modules():
        b = getattr(m, "boundary", None)
        w = getattr(m, "weight", None)
        if b is None or not isinstance(w, torch.nn.Parameter) or w.dim() != 2:
            continue
        s_i = b[1] if len(b) > 1 else gctrl.S_DEFAULT
        per.append(gctrl.bump_mass(w[::4], s=s_i, t=gctrl.T))
    return p, (min(per), max(per)) if per else (0.0, 0.0)


def main():
    paths = sorted(glob.glob("ck.pt-*.pt"), key=lambda p: int(CK_RE.search(p).group(1)))
    if not paths:
        print("VERDICT NO RESULT: no checkpoints")
        return 2
    print("| step | p (all) | min tensor | max tensor | G_max(p) at a_max |")
    print("|---|---|---|---|---|")
    rows = []
    for path in paths:
        step = int(CK_RE.search(path).group(1))
        p, (lo, hi) = read(path)
        a = gctrl.A_MAX
        g = (1 + a) / (1 - a + 2 * a * p) if p else float("inf")
        rows.append((step, p))
        print("| %d | %.4f | %.4f | %.4f | %.2f | %.2f |" % (step, p, lo, hi, g, (1 + a) / (1 - a + 2 * a * p)))
    s = np.array([r[0] for r in rows], dtype=float)
    y = np.array([r[1] for r in rows])
    s = np.array([r[0] for r in rows], dtype=float)
    y = np.array([r[1] for r in rows])
    half = len(y) // 2
    for name, sl, yy in (("first half", s[: half + 1], y[: half + 1]), ("second half", s[half:], y[half:])):
        k, b = np.polyfit(sl, yy, 1)
        r2 = 1.0 - ((yy - (k * sl + b)) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
        print("%s: dp/dstep = %+.2e, R2 %.3f" % (name, k, r2))
    print("p(0) = %.5f, p(90k) = %.5f, ratio %.2f (a plain run GROWS the band)" % (y[0], y[-1], y[-1] / y[0]))
    tail = y[-5:]
    print("tail (last 5 ckpts) spread: %.2e  (a floor shows up as a flat tail)" % float(tail.max() - tail.min()))
    ok = float(tail.max() - tail.min()) < 0.002
    print(
        "VERDICT %s: %s"
        % (
            "PASS" if ok else "FAIL",
            "the mass flattens at a floor inside the run" if ok else "no flat tail: p grows for the whole run",
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
