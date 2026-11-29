"""Does the learning curve have a law, and can it be extrapolated?

Every recorded run stores a per-step loss curve, so the question "how many steps to a target" can be
answered from arithmetic if one shape fits many arms. Two candidate shapes are fitted here per curve:

    power law     L(s) = A + B s^-c        (three free numbers)
    log law       L(s) = A + B ln s        (the form already recorded for the lever's gap)

and the honest test is extrapolation, not fit quality: fit on the first `--fit-frac` of the curve and
predict the loss at the last recorded step, against a baseline that simply repeats the last fitted point.
A shape that cannot beat the baseline has no predictive content, whatever its R^2 inside the window.

`--symreg` also runs a symbolic regression (pyoperon, C++, no Julia needed) on the longest curve to see
which form it finds unaided; `--gap` does the same for the paired gap between two arms of one log.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

try:  # symbolic regression is optional: every other fit here is closed-form
    from pyoperon.sklearn import SymbolicRegressor
except ImportError:  # pragma: no cover
    SymbolicRegressor = None


def curves(min_pts=100):
    """Every (file, rule, steps, losses) in logs/*.json with enough points to fit."""
    out = []
    for f in sorted(glob.glob("logs/*.json")):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict):
            continue
        for rule, rs in runs.items():
            for r in rs:
                c = np.asarray(r.get("curve") or [], dtype=float)
                if c.size >= min_pts:
                    out.append((f, rule, c))
    return out


def bins(c, n=160):
    """Log-spaced block means: loss is noisy per step, and the fit wants the trend, not the noise."""
    idx = np.unique(np.round(np.geomspace(1, c.size, n)).astype(int)) - 1
    edges = np.concatenate(([0], idx + 1))
    s, ls = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if b > a:
            s.append((a + 1 + b) / 2.0)  # steps are 1-based: index a is step a+1
            ls.append(c[a:b].mean())
    return np.asarray(s), np.asarray(ls)


def fit_power(s, ls):
    """Least squares over c on a grid, A and B linear for each c: robust and no scipy dependency."""
    best = None
    for c in np.exp(np.linspace(np.log(0.005), np.log(3.0), 800)):
        x = s ** (-c)
        xm, lm = x.mean(), ls.mean()
        b = ((x - xm) * (ls - lm)).sum() / max(((x - xm) ** 2).sum(), 1e-30)
        a = lm - b * xm
        err = float(((ls - a - b * x) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, a, b, float(c))
    return best[1], best[2], best[3]


def fit_log(s, ls):
    x = np.log(s)
    xm, lm = x.mean(), ls.mean()
    b = ((x - xm) * (ls - lm)).sum() / max(((x - xm) ** 2).sum(), 1e-30)
    return float(lm - b * xm), float(b)


def power_at(a, b, c, s):
    return a + b * s ** (-c)


def extrapolate(rows, frac):
    """Fit on the first `frac` of each curve, predict its last point; return |error| in nats."""
    errs = {"power": [], "log": [], "last": []}
    for _, _, c in rows:
        n = max(20, int(c.size * frac))
        s, ls = bins(c[:n])
        if s.size < 6:
            continue
        a, b, cc = fit_power(s, ls)
        la, lb = fit_log(s, ls)
        truth = float(c[-1])
        drop = max(abs(float(c[0]) - truth), 1e-6)  # scale-free: error as a fraction of the curve's own fall
        errs["power"].append(abs(power_at(a, b, cc, c.size) - truth) / drop)
        errs["log"].append(abs(la + lb * np.log(c.size) - truth) / drop)
        errs["last"].append(abs(ls[-1] - truth) / drop)
    return errs


def steps_to_target(rows, fit_frac=0.4, target_frac=0.6):
    """Price a lever in steps without training it: fit the shape early, then solve for the crossing.

    The target is each curve's own loss at `target_frac` of its length, so curves of different arms and
    lengths are compared on their own trajectory; the error is reported in log-ratio, since 2x too many
    steps matters the same whether the run is short or long.
    """
    errs, ratios = [], []
    for _, _, c in rows:
        n_fit = max(20, int(c.size * fit_frac))
        i_t = min(c.size - 1, int(c.size * target_frac))
        s, ls = bins(c[:n_fit])
        if s.size < 6:
            continue
        a, b, cc = fit_power(s, ls)
        target = float(c[i_t])
        if b <= 0 or target <= a:  # the fitted law never reaches the target from above
            continue
        s_pred = (b / (target - a)) ** (1.0 / cc)
        errs.append(abs(float(np.log(s_pred / (i_t + 1)))))
        ratios.append(s_pred / (i_t + 1))
    e = np.asarray(errs)
    return e, np.asarray(ratios)


def paired_ratio(min_pts=2000, fit_frac=0.4, target_frac=0.6):
    """Two arms, one target: predict the RATIO of their step counts from an early fit.

    A common bias in the fitted shape cancels in the ratio, so this is the sharper test and the one the
    repo needs: pricing a lever in steps saved, without running either arm to the target.
    """
    out = []
    for f in sorted(glob.glob("logs/*.json")):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict) or len(runs) != 2:
            continue
        arms = [np.asarray(rs[0].get("curve") or [], dtype=float) for rs in runs.values()]
        if any(c.size < min_pts for c in arms):
            continue
        n = min(c.size for c in arms)
        arms = [c[:n] for c in arms]
        i_t = min(n - 1, int(n * target_frac))
        target = 0.5 * (float(arms[0][i_t]) + float(arms[1][i_t]))
        pred, act = [], []
        for c in arms:
            s_fit, ls_fit = bins(c[: max(20, int(n * fit_frac))])
            a, b, cc = fit_power(s_fit, ls_fit)
            pred.append((b / (target - a)) ** (1.0 / cc) if b > 0 and target > a else float("nan"))
            # the crossing is read off block means, else per-step noise finds it far too early
            s_all, ls_all = bins(c, 400)
            hit = np.nonzero(ls_all <= target)[0]
            act.append(float(s_all[hit[0]]) if hit.size else float("nan"))
        if not (np.all(np.isfinite(pred)) and np.all(np.isfinite(act))) or min(pred) <= 0:
            continue
        out.append((f, float(np.log(pred[1] / pred[0])), float(np.log(act[1] / act[0]))))
    return out


def symreg(x, y, label, symbols="add,sub,mul,div,log,constant,variable", max_length=12):
    """Let a genetic program find the form. Operon's C++ engine, so no Julia install is needed."""
    X = np.asarray(x, dtype=float).reshape(-1, 1)
    yt = np.asarray(y, dtype=float)
    model = SymbolicRegressor(
        allowed_symbols=symbols,
        population_size=500,
        generations=400,
        max_length=max_length,  # 40 finds a fit but prints unreadable bloat; 10-12 gives a form
        random_state=7,
        n_threads=4,
    ).fit(X, yt)
    pred = model.predict(X)
    r2 = 1.0 - float(((pred - yt) ** 2).sum()) / max(float(((yt - yt.mean()) ** 2).sum()), 1e-30)
    print("%s: symreg  %s   R2 %.5f  (n=%d)" % (label, model.get_model_string(model.model_), r2, len(yt)))
    return model


def fit_power_fixed_c(s, ls, c):
    """`A + B s^-c` with the exponent held at another curve's value: does the gap share the curve's c?"""
    x = s ** (-c)
    xm, lm = x.mean(), ls.mean()
    b = float(((x - xm) * (ls - lm)).sum()) / max(float(((x - xm) ** 2).sum()), 1e-30)
    return lm - b * xm, b


def gap_form(path="logs/lever_horizon60k.json", frac=0.25, c_curve=0.194):
    """Fit the paired gap between two arms with three forms and let the tail decide.

    `MATH 1.22` records the gap as `-0.2331 + 0.0119 ln s`. If the two arms are each a power law with the
    same exponent, the gap must be `dA + dB s^-c` instead -- and that is testable: fit the first `frac` of
    the gap and predict its last recorded value.
    """
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    arms = list(d["runs"].values())
    if len(arms) != 2:
        raise SystemExit("%s does not hold exactly two arms" % path)
    a0 = np.asarray(arms[0][0]["curve"], dtype=float)
    a1 = np.asarray(arms[1][0]["curve"], dtype=float)
    n = min(a0.size, a1.size)
    g = a1[:n] - a0[:n]
    s, gl = bins(g, 300)
    n_fit = max(20, int(s.size * frac))
    out = {}
    a, b, c = fit_power(s[:n_fit], gl[:n_fit])
    out["power, c free"] = (c, float(a + b * s[-1] ** (-c)))
    a2, b2 = fit_power_fixed_c(s[:n_fit], gl[:n_fit], c_curve)
    out["power, c = %.3f" % c_curve] = (c_curve, float(a2 + b2 * s[-1] ** (-c_curve)))
    la, lb = fit_log(s[:n_fit], gl[:n_fit])
    out["log"] = (float("nan"), float(la + lb * np.log(s[-1])))
    truth = float(gl[-1])
    print("gap %s: %d points, fit on the first %d%%, predict the last" % (Path(path).name, s.size, int(100 * frac)))
    print("  truth at s=%d: %+.4f nats" % (int(s[-1]), truth))
    for k, (cc, pred) in out.items():
        print("  %-18s c=%.3f  pred %+.4f  err %+.4f" % (k, cc, pred, pred - truth))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit-frac", type=float, default=0.25)
    ap.add_argument("--min-pts", type=int, default=2000)
    ap.add_argument("--symreg", action="store_true")
    ap.add_argument("--symreg-len", type=int, default=12, help="max expression length (40 = fit only, not form)")
    ap.add_argument(
        "--gap", default="logs/lever_horizon60k.json", help="log whose two arms give a paired gap curve for --symreg"
    )
    ap.add_argument("--gap-form", action="store_true", help="fit the paired gap with each candidate law")
    args = ap.parse_args(argv)

    if args.gap_form:
        gap_form(args.gap)
        return 0

    rows = curves(args.min_pts)
    print("curves with >= %d points: %d" % (args.min_pts, len(rows)))
    cs = []
    for _, _, c in rows:
        s, ls = bins(c)
        a, b, cc = fit_power(s, ls)
        pred = a + b * s ** (-cc)
        r2 = 1.0 - float(((ls - pred) ** 2).sum()) / max(float(((ls - ls.mean()) ** 2).sum()), 1e-30)
        if r2 > 0.9 and 0.01 < cc < 2.5:  # curves the shape does not describe say nothing about c
            cs.append(cc)
    cs = np.asarray(cs)
    print(
        "power-law exponent c (R2>0.9, interior): median %.3f, IQR %.3f..%.3f, min %.3f, max %.3f, %d of %d curves"
        % (np.median(cs), *np.percentile(cs, [25, 75]), cs.min(), cs.max(), cs.size, len(rows))
    )

    errs = extrapolate(rows, args.fit_frac)
    for k in ("power", "log", "last"):
        e = np.asarray(errs[k])
        print(
            "extrapolate %4.0f%% -> last point: %-5s median |err| %.4f of the curve's own fall, p90 %.4f, n=%d"
            % (100 * args.fit_frac, k, np.median(e), np.percentile(e, 90), e.size)
        )

    e, ratios = steps_to_target(rows)
    if e.size:
        print(
            "steps to target from a %d%%-length fit: median |ln err| %.3f (%.2fx), p90 %.3f, n=%d"
            % (40, np.median(e), np.exp(np.median(np.abs(np.log(ratios)))), np.percentile(e, 90), e.size)
        )

    pairs = paired_ratio(args.min_pts)
    if pairs:
        e = np.asarray([abs(pr - pa) for _, pr, pa in pairs])
        print(
            "paired step ratio (2-arm logs): median |ln err| %.3f, p90 %.3f, n=%d"
            % (np.median(e), np.percentile(e, 90), e.size)
        )
        for f, pr, pa in pairs[:0]:
            print("  %s pred %.2fx act %.2fx" % (f, np.exp(pr), np.exp(pa)))

    if args.symreg:
        f, rule, c = max(rows, key=lambda r: r[2].size)
        s, ls = bins(c, 400)
        print("longest curve: %s %s (%d steps)" % (f, rule, c.size))
        symreg(np.log(s), ls, "L vs ln s")
        symreg(s, ls, "L vs s")

        d = json.loads(Path(args.gap).read_text(encoding="utf-8"))
        arms = list(d["runs"].values())
        if len(arms) == 2 and all(len(a[0]["curve"]) for a in arms):
            a0 = np.asarray(arms[0][0]["curve"], dtype=float)
            a1 = np.asarray(arms[1][0]["curve"], dtype=float)
            n = min(a0.size, a1.size)
            g = a1[:n] - a0[:n]
            s, gl = bins(g, 300)
            symreg(np.log(s), gl, "gap vs ln s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
