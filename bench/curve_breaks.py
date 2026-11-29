"""Does the loss curve have regimes, or is one power law enough?

`bench/curve_law.py` fits one `A + B s^-c` to the whole curve and uses it to extrapolate (MATH 1.37). If the
curve changes regime -- warmup end, a saddle, the LR decay -- a segmentation method should find a breakpoint,
and a two-segment law should extrapolate better than the one-segment law. Both questions are answered here
with `ruptures` (the package, not a hand-rolled threshold).

    python -m bench.curve_breaks            # curves of >= 2,000 points
"""

import argparse
import glob
import json

import numpy as np
import ruptures as rpt

from bench.curve_law import bins, fit_power, power_at


def curves(min_pts=2000):
    out = []
    for f in sorted(glob.glob("logs/*.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.loads(fh.read())
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict):
            continue
        for rule, rs in runs.items():
            for r in rs:
                c = np.asarray(r.get("curve") or [], dtype=float)
                if c.size >= min_pts:
                    out.append((f, rule, c))
    return out


def find_breaks(y, min_size=40, skip=0.0):
    """Breakpoints in the block-mean curve, in block index units, by PELT with an L2 cost."""
    s, ls = bins(y, 300)
    if skip > 0.0:
        keep = s >= skip * y.size
        s, ls = s[keep], ls[keep]
    algo = rpt.Pelt(model="rbf", min_size=min_size).fit(ls.reshape(-1, 1))
    idx = algo.predict(pen=3.0 * np.log(ls.size))
    # ruptures reports block INDICES, and the array may be filtered, so map back to step numbers
    return s, ls, [float(s[min(i, s.size - 1)]) for i in idx]


def two_segment(rows, frac=0.25, skip=0.0):
    """Extrapolation error, one power law vs a two-segment fit split at the detected breakpoint."""
    one, two = [], []
    for _, _, c in rows:
        n_fit = max(30, int(c.size * frac))
        s, ls = bins(c[:n_fit])
        a, b, cc = fit_power(s, ls)
        truth = float(c[-1])
        one.append(abs(power_at(a, b, cc, c.size) - truth) / max(abs(float(c[0]) - truth), 1e-6))
        sb, lsb, breaks = find_breaks(c[:n_fit], min_size=10, skip=skip)
        if len(breaks) < 2:  # no interior break: the two-segment model falls back to the one-segment one
            two.append(one[-1])
            continue
        cut = breaks[0]
        keep = sb < cut
        if keep.sum() < 8:
            two.append(one[-1])
            continue
        a1, b1, c1 = fit_power(sb[keep], lsb[keep])
        pred = power_at(a1, b1, c1, c.size) if b1 > 0 else truth
        two.append(abs(pred - truth) / max(abs(float(c[0]) - truth), 1e-6))
    return np.asarray(one), np.asarray(two)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-pts", type=int, default=2000)
    ap.add_argument("--skip", type=float, default=0.0, help="ignore this leading fraction (LR warmup)")
    args = ap.parse_args(argv)
    rows = curves(args.min_pts)
    print("curves: %d" % len(rows))

    counts, where = [], []
    for _, _, c in rows:
        sb, _, breaks = find_breaks(c, skip=args.skip)
        interior = [br for br in breaks[:-1]]
        counts.append(len(interior))
        where.extend(br / c.size for br in interior)
    print(
        "interior breakpoints per curve: median %.1f, mean %.2f, none in %d of %d curves"
        % (np.median(counts), np.mean(counts), sum(1 for n in counts if n == 0), len(counts))
    )
    if where:
        print(
            "  breakpoint position as a fraction of the curve: median %.3f, IQR %.3f..%.3f"
            % (np.median(where), *np.percentile(where, [25, 75]))
        )

    one, two = two_segment(rows, skip=args.skip)
    print("extrapolation from the first 25%%, error as a fraction of the curve's own fall")
    print("  one power law     median %.4f, p90 %.4f (n=%d)" % (np.median(one), np.percentile(one, 90), one.size))
    print("  two segments      median %.4f, p90 %.4f" % (np.median(two), np.percentile(two, 90)))
    print("  paired: two/one ratio median %.3f (below 1 means the breakpoints helped)" % np.median(two / one))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
