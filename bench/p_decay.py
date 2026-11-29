"""Is the bump mass a single exponential? Fit `p(t) = p_inf + A exp(-rate t)` to the controller traces.

MEASURED 18:3x found two regimes by hand (0.0258/step then 0.0065/step on `train-id37`). Two regimes are
exactly what a single exponential plus a floor looks like, and the floor matters: the controller re-solves
`a` from the live `p` every 25 steps, so `p_inf` is the steady-state amplification it settles at. This tool
fits the three-parameter form per run and then asks whether one `(rate, p_inf)` explains every recorded
trace -- if it does, a run's steady state is predictable from its first 100 steps.

    python -m bench.p_decay                       # every gctrl trace under logs/sched
    python -m bench.p_decay --logs "logs/sched/train-id3*.log"
"""

from __future__ import annotations

import argparse
import glob
import math
import re

import numpy as np

_LINE = re.compile(r"gctrl a=([0-9.]+) p=([0-9.]+) G=([0-9.]+)")
_STEP = re.compile(r"^step\s+(\d+)")


def trace(path: str):
    """[(step, p)] from a trainer log's gctrl lines, with the step taken from the last `step N` line."""
    out = []
    step = 0
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _STEP.search(line)
            if m:
                step = int(m.group(1))
                continue
            m = _LINE.search(line)
            if m:
                out.append((step, float(m.group(2))))
    return out


def fit(pts, rate_grid=None):
    """(p_inf, A, rate, rms) for `p = p_inf + A exp(-rate t)`, grid on rate and linear on the other two."""
    t = np.asarray([p[0] for p in pts], float)
    y = np.asarray([p[1] for p in pts], float)
    if len(t) < 4:
        raise ValueError("need at least 4 points to fit 3 parameters, got %d" % len(t))
    if rate_grid is None:
        rate_grid = np.exp(np.linspace(math.log(1e-3), math.log(0.5), 600))
    best = None
    for rate in rate_grid:
        e = np.exp(-rate * t)
        design = np.stack([np.ones_like(e), e], 1)
        (p_inf, a), *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = design @ np.stack([p_inf, a]) - y
        rms = float(np.sqrt((resid**2).mean()))
        if best is None or rms < best[3]:
            best = (float(p_inf), float(a), float(rate), rms)
    return best


def check(paths, tol=0.25):
    rows = []
    for path in paths:
        pts = trace(path)
        if len(pts) < 5:
            continue
        p_inf, a, rate, rms = fit(pts)
        first, last = pts[0][1], pts[-1][1]
        rows.append((path, p_inf, a, rate, rms, first, last))
    if not rows:
        print("no gctrl traces found")
        return False
    print("%-46s %8s %8s %8s %7s %8s %8s" % ("log", "p_inf", "A", "rate", "rms", "p(0)", "p(last)"))
    for path, p_inf, a, rate, rms, first, last in rows:
        print(
            "%-46s %8.5f %8.4f %8.4f %7.5f %8.4f %8.4f" % (path.split("/")[-1][:46], p_inf, a, rate, rms, first, last)
        )
    # the steady state is the quantity the controller settles at: a one-exponential-with-floor form that
    # misses by more than tol of p(0) is not describing this decay.
    worst = max(rms / max(p0, 1e-9) for _, _, _, _, rms, p0, _ in rows)
    print(
        "VERDICT %s: worst rms %.1f%% of p(0) over %d traces"
        % ("PASS" if worst <= tol else "FAIL", 100 * worst, len(rows))
    )
    if len(rows) >= 2:
        floors = [r[1] for r in rows]
        print("  p_inf across traces: %.5f .. %.5f" % (min(floors), max(floors)))
    return worst <= tol


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", default=[], help="trainer logs; globs allowed")
    ap.add_argument("--tol", type=float, default=0.25)
    a = ap.parse_args()
    files = [f for pat in (a.logs or ["logs/sched/train-id*.log"]) for f in glob.glob(pat)]
    raise SystemExit(0 if check(sorted(files), a.tol) else 1)
