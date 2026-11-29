"""Rewrite the boundary surface in the ONE variable the lever really applies: local amplification.

`bench/qat_guard.py::boundary_gain` says `trainer/qat.py::ternary_boundary` multiplies the gradient of
a weight by `k/mean(k)`, peaking at `(1+a)/(1+a(2p-1))` where `p` is the fraction of the row inside the
bump. So an (a, s) arm is a point with a single scalar attached, and two arms with different (a, s) but
equal `G` should score the same if the lever is an amplification and nothing else.

`p(s)` is measured on real weights (`data/ste_dump.npz`, per-tensor `mean|w|`, t = 0.5), not assumed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from bench.qat_guard import boundary_gain

DUMP = "data/ste_dump.npz"
T = 0.5


def bump_fraction(s: float, dump: str = DUMP) -> float:
    """Mean over tensors of `exp(-((|w|/gamma - t)/s)^2)`, which is what `mean(k)` needs.

    This is the GAUSSIAN MEAN E[g], not the hard fraction |r - t| < s (that one is 1.13x larger at
    s = 0.05 and is what `trainer/gctrl.py::bump_mass` returns).
    """
    d = np.load(dump)
    w, ti = d["w"].astype(np.float64), d["tensor"]
    out = []
    for k in np.unique(ti):
        x = w[ti == k]
        r = np.abs(x) / max(float(np.mean(np.abs(x))), 1e-12)
        out.append(float(np.mean(np.exp(-(((r - T) / s) ** 2)))))
    return float(np.mean(out))


def p_closed_form(s: float, t: float = T, sigma: float = 1.0) -> float:
    """`E[exp(-((|x| - t)/s)^2)]` for `x ~ N(0, sigma^2)`, in closed form.

    This is the corpus law for the lever: `p` enters only through the weight-density at the threshold,
    `p ~ sqrt(pi) * s * f(t)` for `s << sigma`, so any corpus that rescales `|w|/gamma` by `sigma`
    moves `p` (and therefore `G`) without touching `(a, s)`. Derivation: complete the square in
    `-x^2/(2 sigma^2) - (x-t)^2/s^2` and use the half-line Gaussian integral.
    """
    a = 1.0 / (2.0 * sigma * sigma) + 1.0 / (s * s)
    b = 2.0 * t / (s * s)
    c = t * t / (s * s)
    z = b / (2.0 * np.sqrt(a))
    norm = np.sqrt(np.pi / a) * np.exp(b * b / (4.0 * a) - c) * (1.0 + math.erf(z))
    return float(norm / (np.sqrt(2.0 * np.pi) * sigma))


def gain(a: float, s: float, cache: dict[float, float]) -> float:
    if s not in cache:
        cache[s] = bump_fraction(s)
    return boundary_gain(a, cache[s])


def out_gain(a: float, s: float, cache: dict[float, float]) -> float:
    """Multiplier far from the threshold, `(1-a)/mean(k)`; it falls to zero as a -> 1.

    With `p = E[g]`, `mean(k) = 1 + a*(2p-1)`, so the lever is one mass-preserving redistribution:
    fraction `p` gets `G = (1+a)/mean(k)` and fraction `1-p` gets `D = (1-a)/mean(k)`, with
    `p*G + (1-p)*D = 1`. The gain RATIO is `G/D = (1+a)/(1-a)` alone; `s` only moves `p`.
    """
    return (1.0 - a) * gain(a, s, cache) / (1.0 + a)


G_CLIFF = 21.0


def p_crit(a: float, g_cliff: float = G_CLIFF) -> float:
    """Smallest bump mass that keeps `G <= g_cliff` at amplitude `a`: `p* = ((1+a)/g_cliff - (1-a)) / (2a)`.

    Inverting `G(a, p) = (1+a)/(1-a+2ap)` gives the corpus condition behind the measured collapse: the
    same `(a, s)` is safe on a corpus whose weight density keeps `p` above `p*` and diverges below it.
    At `a = 0.95` the threshold is `p* = 0.0226`; the wt2 dump measures 0.038, which is why `a = 0.95`
    measures -0.1219 there, and a peakier corpus that halves the bump mass crosses the cliff the same
    arm crossed at `a = 1` on wt2 (G = 26.3, +0.204 nats).
    """
    return ((1.0 + a) / g_cliff - (1.0 - a)) / (2.0 * a)


def steps_to_cliff(a: float, p0: float, rate: float, g_cliff: float = G_CLIFF) -> float:
    """Steps until a pinned amplitude pushes `G` past the cliff, for exponentially falling bump mass.

    `p(t) = p0 exp(-rate t)`, so `G` crosses `g_cliff` at `t = ln(p0 / p_crit(a)) / rate`. Measured on a
    trained state under a fresh LR schedule (`logs/sched/train-id32-*`): `p0 = 0.0907`, `rate = 0.0267`
    per step (0.0907 -> 0.0063 in 100 steps), which puts a pinned `a = 0.98` over the measured cliff
    `G_CLIFF = 21` at step **33** -- the arm keeps the lever for a few dozen steps and then pays for it
    for the remaining 667.
    """
    if rate <= 0:
        raise ValueError("rate must be positive, got %r" % (rate,))
    crit = p_crit(a, g_cliff)
    if crit <= 0.0:
        return math.inf  # the ceiling G_max(a) = (1+a)/(1-a) is below the cliff: this a can never cross it
    if p0 <= crit:
        return 0.0
    return math.log(p0 / crit) / rate


LAW_COEF = (5.3711037, -0.0664872, 0.00896981)


def law(G: float, coef: tuple[float, float, float] = LAW_COEF) -> float:
    """Fitted `val = 5.3711 - 0.06649 lnG + 0.008970 (lnG)^2` on the bnd_hi family (10 points).

    LOO MAE 0.0084, the same as the 0.008 same-arm repeatability floor, and better than the (a, s)
    plane on the same points (0.0102). It is monotone decreasing over the measured 1.6 <= G <= 21, so
    there is no interior optimum: the loss rises only where `out_gain` starves the far weights
    (a = 1.0, G = 26.3, D = 0). Do not apply it outside the family -- the LHS box `bnd_s` has a
    different baseline and the plane beats the law there, and the a = 1.0 point is a collapse the
    quadratic cannot follow.
    """
    x = np.log(G)
    return coef[0] + coef[1] * x + coef[2] * x * x


def fit_law(paths: list[str], g_max: float = 21.0) -> tuple[np.ndarray, float, int]:
    """Quadratic in ln G on the pooled unique (a, s) points of `paths`; returns (coef, LOO MAE, n).

    Points with `G > g_max` are excluded as the `D -> 0` collapse, not as lever readings.
    """
    uniq: dict[tuple[float, float], tuple[float, float]] = {}
    for path in paths:
        for a, s, g, v in points(path):
            if g <= g_max:
                uniq.setdefault((round(a, 3), round(s, 4)), (g, v))
    G = np.array([u[0] for u in uniq.values()])
    y = np.array([u[1] for u in uniq.values()])
    X = np.column_stack([np.ones_like(G), np.log(G), np.log(G) ** 2])
    err = np.empty_like(y)
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        err[i] = y[i] - X[i] @ np.linalg.lstsq(X[m], y[m], rcond=None)[0]
    return np.linalg.lstsq(X, y, rcond=None)[0], float(np.abs(err).mean()), len(y)


def lever_decay(path: str, base: str, bnd: str, lo: int = 250) -> tuple[float, float]:
    """How fast the lever's in-run train-loss gap shrinks: `-delta(s) = c * s**(-alpha)`.

    The gap is a SPEED effect, not a capacity one: it decays as a power law in the step count, so it
    vanishes as training runs longer. Fitted on the per-step mean-over-seeds curve of both arms.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = doc["runs"] if isinstance(doc, dict) else doc
    c0 = np.mean([np.asarray(r["curve"], dtype=float) for r in runs[base]], axis=0)
    c1 = np.mean([np.asarray(r["curve"], dtype=float) for r in runs[bnd]], axis=0)
    steps = np.arange(1, len(c0) + 1)
    m = steps >= lo
    slope, icept = np.polyfit(np.log(steps[m]), np.log(-(c1 - c0)[m]), 1)
    return float(np.exp(icept)), float(-slope)


def lever_horizon(path: str, base: str, bnd: str, lo: int = 100) -> tuple[float, float, float]:
    """The same gap as a log law: `gap(s) = p + q ln s`; returns (p, q, step where the gap reaches 0).

    Over a 3,000-step window the power law and this form fit equally well (MAE 0.022 vs 0.021), but only
    this one predicts a FINITE horizon: the lever's benefit is gone at `exp(-p / q)` steps.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = doc["runs"] if isinstance(doc, dict) else doc
    c0 = np.mean([np.asarray(r["curve"], dtype=float) for r in runs[base]], axis=0)
    c1 = np.mean([np.asarray(r["curve"], dtype=float) for r in runs[bnd]], axis=0)
    steps = np.arange(1, len(c0) + 1)
    m = steps >= lo
    X = np.column_stack([np.ones(int(m.sum())), np.log(steps[m])])
    (p, q), _, _, _ = np.linalg.lstsq(X, (c1 - c0)[m], rcond=None)
    return float(p), float(q), float(np.exp(-p / q))


def points(path: str) -> list[tuple[float, float, float, float]]:
    """(a, s, G, val) per point, `val` being the mean over that point's seeds."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = doc["rows"] if isinstance(doc, dict) else doc
    cache: dict[float, float] = {}
    by_point: dict[int, list[float]] = {}
    knobs: dict[int, tuple[float, float]] = {}
    for i, r in enumerate(rows):
        a, s = float(r["boundary"][0]), float(r["boundary"][1])
        key = int(r.get("point", i))
        by_point.setdefault(key, []).append(float(r["val"]))
        knobs[key] = (a, s)
    return [(a, s, gain(a, s, cache), float(np.mean(by_point[k]))) for k, (a, s) in knobs.items()]


def main() -> None:
    if "--law" in sys.argv:
        paths = [p for p in sys.argv[1:] if p != "--law"]
        coef, mae, n = fit_law(paths)
        print("law over %d points: val = %.4f %+.5f lnG %+.6f lnG^2, LOO MAE %.4f" % (n, *coef, mae))
        cache: dict[float, float] = {}
        print("   a     s      G      D     val    law    resid")
        for path in paths:
            for a, s, g, v in points(path):
                print(
                    "%5.2f %5.3f %6.2f %6.3f %7.4f %7.4f %+8.4f"
                    % (a, s, g, out_gain(a, s, cache), v, law(g), v - law(g))
                )
        return
    for path in sys.argv[1:]:
        print(f"== {path}")
        print("   a     s     p      G      val")
        for a, s, g, v in points(path):
            print(f"{a:5.2f} {s:5.3f} {bump_fraction(s):6.4f} {g:6.2f} {v:8.4f}")


if __name__ == "__main__":
    main()


# The optimizer exchange law (MATH 1.29): an equal-steps loss gain `gain` survives an equal-wall-clock
# comparison only if it beats the slope paid for the slower step, `b * ln(r)` with `r` the step-time ratio.
OPT_SLOPE = 0.422  # the tightest (Muon) endpoint slope; the pool median 0.572 is what MATH 1.32 quotes
POOL_SLOPE = 0.572  # the value MATH 1.32 tells you to quote; use it unless you have the arm's own fit


def exchange(gain_step: float, r: float, b: float) -> float:
    """Convert an equal-steps loss gain into the gain at equal wall clock (negative = better loss).

    `b` is required: it defaults to nothing because the wrong default silently moves every price in
    `bench/lever_time.py` by 0.04-0.08 nats (the 0.422 endpoint slope against the pooled 0.572).
    """
    if r <= 0:
        raise ValueError("step-time ratio must be positive, got %r" % (r,))
    return gain_step + b * math.log(r)  # a slower step buys fewer steps, so the gain shrinks toward 0
