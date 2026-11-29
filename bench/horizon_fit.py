"""Which decay law does the boundary lever follow: log, or power?

`bench/gain_curve.py::lever_horizon` fits `gap = p + q ln s` to a family of runs that each stopped at a
different step count; `lever_decay` fits `-delta = c s^-alpha`. Both reproduce the 3,000-step window to
0.02 nats and they disagree completely outside it: the log form crosses zero at 1.2e5 steps and the power
form never does. A single long run settles it, and it settles it for free, because the run records the
whole curve, so the gap is known at every step, not just at the endpoint.

    python -m bench.horizon_fit logs/lever_horizon60k.json

The discriminating quantity is the tail slope `d(gap)/d(ln s)`: constant `q` for the log form, falling as
`alpha*c*s^-alpha` for the power form. The endpoint alone does not separate them (at 60k the two forms
predict -0.021 and -0.030), which is why this tool reports both fits and the local slope.
"""

import json
import pathlib
import sys

import numpy as np


def gaps(path, base, arm, lo=100):
    """Paired per-step gap (arm - base) on the common grid, averaged over seeds, from step `lo`."""
    doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    runs = doc["runs"]
    n = min(*(len(r["curve"]) for r in runs[base]), *(len(r["curve"]) for r in runs[arm]))
    b = np.mean([r["curve"][:n] for r in runs[base]], axis=0)
    a = np.mean([r["curve"][:n] for r in runs[arm]], axis=0)
    steps = np.arange(1, n + 1)
    keep = steps >= lo
    return steps[keep], (a - b)[keep]


def fit(s, g):
    """Least-squares log fit and power fit; returns (log (p,q,mae), power (c,alpha,mae))."""
    X = np.stack([np.ones_like(s, dtype=float), np.log(s.astype(float))], axis=1)
    p, q = np.linalg.lstsq(X, g, rcond=None)[0]
    mae_log = float(np.mean(np.abs(X @ np.array([p, q]) - g)))
    # the power form lives in the log domain: -gap = c s^-alpha, so ln(-gap) = ln c - alpha ln s
    ok = g < 0
    x = np.log(s[ok].astype(float))
    y = np.log(-g[ok])
    Xp = np.stack([np.ones_like(x), -x], axis=1)
    lc, alpha = np.linalg.lstsq(Xp, y, rcond=None)[0]
    c = float(np.exp(lc))
    mae_pw = float(np.mean(np.abs(-c * s[ok].astype(float) ** -alpha - g[ok])))
    return (float(p), float(q), mae_log), (float(c), float(alpha), mae_pw)


def main(argv=None):
    argv = argv or sys.argv[1:]
    path = argv[0] if argv else "logs/lever_horizon60k.json"
    doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    arms = [k for k in doc["runs"] if "_bnd" in k or "_gctrl" in k]
    if not arms:
        print("no boundary arm in %s" % path)
        return 1
    s, g = gaps(path, "adam", arms[0])
    (p, q, mae_log), (c, alpha, mae_pw) = fit(s, g)
    tail = s > 0.8 * s[-1]
    slope = float(np.polyfit(np.log(s[tail].astype(float)), g[tail], 1)[0])
    print("arm %s against adam, %d points, steps %d..%d" % (arms[0], len(s), s[0], s[-1]))
    zero = np.exp(-p / q) if q else np.inf
    print("log   gap = %+.4f %+.4f ln s   MAE %.4f   zero at %.3g steps" % (p, q, mae_log, zero))
    print("power -gap = %.4f s^-%.4f        MAE %.4f" % (c, alpha, mae_pw))
    print("tail slope d(gap)/d ln s = %+.4f over the last 20%% (log form predicts %+.4f)" % (slope, q))
    verdict = "log" if mae_log < mae_pw else "power"
    print("better in-window fit: %s (by %.4f)" % (verdict, abs(mae_log - mae_pw)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
