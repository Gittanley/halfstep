"""Which curve shape extrapolates best? A model-selection test on every recorded loss curve.

`bench/curve_law.py` found that a power law L(s) = A + B s^-c beats a log law and "repeat the last point"
by 2.6x/3.4x when it extrapolates from the first quarter of a curve to its last recorded step. The power law
is not the only plausible shape, though, and the honest question is which FORM wins that same test:

    power    A + B s^-c                    (3 free numbers, the current law)
    log      A + B / ln(s+1)
    stretch  A + B exp(-(s/tau)^beta)      (a stretched exponential: plateau reached at a finite scale)
    hille    A + B / (1 + (s/tau)^c)       (a saturating hyperbola: same family as the gain(G) fit)
    two      A + B s^-c + D / s            (a fast transient on top of the power law - the shape the
                                            boundary lever's gap needed, MATH 1.22)

Every form is fitted by nonlinear least squares on log-spaced block means of the curve PREFIX only, then
judged at the last recorded step of the whole curve, with the error divided by that curve's own fall. Median
and p90 over the population decide. A form that cannot beat the power law has no reason to be preferred just
because it has more parameters, since the extra parameters are fitted on the prefix alone.

    python -m bench.curve_form
    python -m bench.curve_form --fit-frac 0.5 --min-pts 2000
"""

from __future__ import annotations

import argparse

import numpy as np
from scipy.optimize import least_squares

from bench.curve_law import bins, curves


def _ls(f, s, y, x0, lo, hi):
    r = least_squares(lambda p: f(p, s) - y, np.asarray(x0, float), bounds=(lo, hi), max_nfev=400)
    return r.x


def f_power(p, s):
    a, b, c = p
    return a + b * s ** (-c)


def f_log(p, s):
    a, b = p
    return a + b / np.log1p(s)


def f_stretch(p, s):
    a, b, tau, beta = p
    return a + b * np.exp(-((s / tau) ** beta))


def f_hille(p, s):
    a, b, tau, c = p
    return a + b / (1.0 + (s / tau) ** c)


def f_two(p, s):
    a, b, c, d = p
    return a + b * s ** (-c) + d / s


FORMS = {
    # name: (f, start, lower, upper)
    "power": (f_power, lambda y, _n: (y[-1] - 0.5, 2.0, 0.2), (0, 1e-6, 0.02), (np.inf, np.inf, 3.0)),
    "log": (f_log, lambda y, _n: (y[-1] - 0.5, 1.0), (-np.inf, 1e-6), (np.inf, np.inf)),
    "stretch": (
        f_stretch,
        lambda y, _n: (y[-1] - 0.5, 2.0, _n / 3.0, 0.6),
        (0, 1e-6, 1.0, 0.05),
        (np.inf, np.inf, 1e6, 3.0),
    ),
    "hille": (
        f_hille,
        lambda y, _n: (y[-1] - 0.5, 2.0, _n / 3.0, 0.6),
        (0, 1e-6, 1.0, 0.02),
        (np.inf, np.inf, 1e6, 3.0),
    ),
    "two": (f_two, lambda y, _n: (y[-1] - 0.5, 2.0, 0.2, 0.5), (0, 1e-6, 0.02, -np.inf), (np.inf, np.inf, 3.0, np.inf)),
}


def trial(rows, frac, name, verbose=False):
    """|error| / the curve's own fall, at the last recorded step, fitting the prefix only."""
    f, start, lo, hi = FORMS[name]
    out = []
    for path, rule, c in rows:
        n = max(20, int(c.size * frac))
        s, ls = bins(c[:n])
        if s.size < 6:
            continue
        try:
            p = _ls(f, s, ls, start(ls, s[-1]), lo, hi)
        except (ValueError, RuntimeError):
            continue
        truth = float(c[-1])
        drop = max(abs(float(c[0]) - truth), 1e-6)
        out.append(abs(float(f(p, np.array([c.size]))[0]) - truth) / drop)
        if verbose:
            print("  %-28s %-10s %8.3f" % (path.split("/")[-1], rule, out[-1]))
    return np.asarray(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-pts", type=int, default=2000)
    ap.add_argument("--fit-frac", type=float, nargs="+", default=[0.25, 0.5])
    args = ap.parse_args(argv)
    rows = curves(args.min_pts)
    print("curves with >= %d points: %d" % (args.min_pts, len(rows)))
    best = {k: 0 for k in FORMS}
    for frac in args.fit_frac:
        print("\nfit the first %.0f%% of each curve, predict its last recorded step" % (frac * 100))
        print("  %-8s %8s %8s %8s" % ("form", "median", "p90", "n"))
        res = {}
        for name in FORMS:
            e = trial(rows, frac, name)
            res[name] = float(np.median(e)) if e.size else float("nan")
            print("  %-8s %8.4f %8.4f %8d" % (name, res[name], np.percentile(e, 90), e.size))
        for name, v in res.items():
            if v == min(res.values()):
                best[name] += 1
        base = res["power"]
        print(
            "  vs power: "
            + ", ".join("%s %.2fx" % (k, v / base) for k, v in res.items() if k != "power" and not np.isnan(v))
        )
    print("\nwins: " + ", ".join("%s %d" % (k, v) for k, v in best.items() if v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
