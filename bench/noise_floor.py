"""Seed-to-seed spread of a final val, and along-curve wiggle: the two noise floors every gate competes with."""

import glob
import json
import os

import numpy as np

from bench.curve_law import curves, fit_power


def seed_groups():
    """{rule: [val, ...]} per log file, for every rule that ran 2+ seeds."""
    out = []
    for f in glob.glob("logs/**/*.json", recursive=True):
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.loads(fh.read())
        except (OSError, ValueError) as e:
            print("skip %s: %s" % (f, e))
            continue
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict):
            continue
        for rule, rs in runs.items():
            vals = [r.get("val") for r in rs if isinstance(r.get("val"), (int, float))]
            if len(vals) >= 2:
                out.append((os.path.basename(f), rule, np.asarray(vals, float)))
    return out


def main():
    g = seed_groups()
    sd = np.asarray([v.std(ddof=1) for _, _, v in g], float)
    print("arm groups with >=2 seeds: %d" % len(g))
    for q in (0.5, 0.75, 0.9, 0.99):
        print("  seed-to-seed final-val sd  p%-3d %.4f" % (q * 100, np.quantile(sd, q)))
    print("  median %.4f  mean %.4f  worst %.3f" % (np.median(sd), sd.mean(), sd.max()))
    # along-curve wiggle: first differences of a smooth curve, robust sd (what one point can resolve)
    for mp in (400, 2000):
        w = []
        for _f, _rule, c in curves(mp):
            d = np.diff(c) / np.sqrt(2.0)
            w.append(np.median(np.abs(d - np.median(d))) * 1.4826)
        print("  along-curve wiggle (min_pts %d, n=%d): median %.4f" % (mp, len(w), np.median(w)))
    # misfit: residual sd after the best power law
    for mp in (400, 2000):
        r = []
        for _f, _rule, c in curves(mp):
            s = np.arange(c.size) + 1.0
            a, b, cc = fit_power(s, c)
            r.append(float((c - (a + b * s ** (-cc))).std()))
        print("  power-law residual sd (min_pts %d): median %.4f" % (mp, np.median(r)))


if __name__ == "__main__":
    main()
