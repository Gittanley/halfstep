"""Is the log-slope `b` a free parameter, or the power law seen from outside?

If a curve is `L(s) = A + B s^-c` then

    dL/d ln s = -c B s^-c = -c (L(s) - A),

so the local log-slope is NOT a constant: it equals `c` times the distance still to travel. Law 1.32
measures one number per curve because a window average hides that. This tool tests the identity on the
recorded curves: fit `A, B, c` on the whole curve, then compare the slope measured inside each window with
`c * (L_window_center - A)`.

    python -m bench.slope_law            # default: curves with >= 2,000 points
"""

import argparse
import glob
import json
import os

import numpy as np

from bench.curve_law import bins, fit_power


def local_slopes(c, n_win=12):
    """Slope inside each log-spaced window, from a regression on block means, and the centre's loss."""
    s, ls = bins(c, 400)
    out = []
    edges = np.linspace(0, s.size - 1, n_win + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        if b - a < 6:
            continue
        x, y = np.log(s[a:b]), ls[a:b]
        xm, ym = x.mean(), y.mean()
        den = float(((x - xm) ** 2).sum())
        if den <= 0.0:
            continue
        slope = float(((x - xm) * (y - ym)).sum()) / den
        out.append((float(s[a:b].mean()), float(ls[a:b].mean()), -slope))
    return out


def check(min_pts=2000, window_frac=0.4):
    rows = []
    for f in sorted(glob.glob("logs/*.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.loads(fh.read())
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict):
            continue
        for rule, rs in runs.items():
            for r in rs:
                c = np.asarray(r.get("curve") or [], dtype=float)
                if c.size < min_pts:
                    continue
                nb = max(20, int(c.size * (1.0 - window_frac)))
                s, ls = bins(c[:nb])
                a, b_, cc = fit_power(s, ls)
                if not (0.01 < cc < 2.5 and b_ > 0):
                    continue
                for _, lc, meas in local_slopes(c):
                    rows.append((os.path.basename(f), rule, cc * (lc - a), meas))
    pred = np.asarray([r[2] for r in rows])  # explicit: "*_, p" silently picks the LAST field twice
    meas = np.asarray([r[3] for r in rows])
    err = np.abs(pred - meas) / np.maximum(np.abs(meas), 1e-6)
    ss = 1.0 - float(((meas - pred) ** 2).sum()) / float(((meas - meas.mean()) ** 2).sum())
    print("windows: %d over %d curves" % (meas.size, len({(a, b) for a, b, *_ in rows})))
    print("b predicted as c*(L - A) vs measured in-window slope")
    print(
        "  R2 %.6f | median rel err %.5f | p90 %.5f | max %.5f | corr %.6f"
        % (ss, np.median(err), np.percentile(err, 90), err.max(), float(np.corrcoef(pred, meas)[0, 1]))
    )
    print("  median measured %.4f, median predicted %.4f" % (np.median(meas), np.median(pred)))
    per = {}
    for f, rule, pr, me in rows:
        per.setdefault((f, rule), []).append((pr, me))
    rho, ratios = [], []
    for v in per.values():
        pr = np.asarray([x[0] for x in v])
        me = np.asarray([x[1] for x in v])
        if pr.size > 3 and me.std() > 1e-6 and pr.std() > 1e-6:
            rho.append(float(np.corrcoef(pr, me)[0, 1]))
        ratios.append(float(np.median(me / np.maximum(pr, 1e-9))))
    print("  within one curve: corr(predicted, measured) median %.3f (IQR %.3f..%.3f), n=%d curves"
          % (np.median(rho), *np.percentile(rho, [25, 75]), len(rho)))
    print("  per-curve median ratio measured/predicted: median %.3f, IQR %.3f..%.3f"
          % (np.median(ratios), *np.percentile(ratios, [25, 75])))
    ratio = meas / np.maximum(pred, 1e-9)
    print(
        "  ratio measured/predicted: median %.3f, IQR %.3f..%.3f" % (np.median(ratio), *np.percentile(ratio, [25, 75]))
    )
    # control: the identity must notice a wrong asymptote, else it is measuring nothing
    for shift in (0.05, 0.2):
        bad = np.asarray([c_ * (lc - a_) for c_, a_, lc in _shifts(min_pts, window_frac, shift)])
        keep = bad.size
        e = np.abs(bad - meas[:keep]) / np.maximum(np.abs(meas[:keep]), 1e-6)
        print("  control A%+.2f: median rel err %.4f (must grow with the shift)" % (shift, np.median(e)))
    return rows


def _shifts(min_pts, window_frac, shift):
    """Same windows, with the fitted asymptote moved by `shift`, to prove the check can fail."""
    out = []
    for f in sorted(glob.glob("logs/*.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.loads(fh.read())
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict):
            continue
        for rs in runs.values():
            for r in rs:
                c = np.asarray(r.get("curve") or [], dtype=float)
                if c.size < min_pts:
                    continue
                nb = max(20, int(c.size * (1.0 - window_frac)))
                s, ls = bins(c[:nb])
                a, b_, cc = fit_power(s, ls)
                if not (0.01 < cc < 2.5 and b_ > 0):
                    continue
                for _, lc, _m in local_slopes(c):
                    out.append((cc, a + shift, lc))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-pts", type=int, default=2000)
    ap.add_argument("--window-frac", type=float, default=0.4, help="fraction of the curve the fit may not see")
    check(ap.parse_args(argv).min_pts, ap.parse_args(argv).window_frac)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
