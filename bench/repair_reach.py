"""Repair reach vs repair gain: is a post-hoc correction's worth quadratic in how far it moves the weights?

Each patch arm writes two numbers that were never put on one axis: the nats it bought (`delta` in the fit
log) and, from the file it wrote, the size of the correction in units of one code step,

    reach = mean over ternary codes of |D_rj| / gamma_r,

where D is the folded low-rank patch. Linear-response theory says a correction that lands at the bottom of
a quadratic well buys `gain = (1/2) H D^2`, i.e. exponent 2 in reach, while a first-order-only story says
exponent 1. The two differ by a factor of the reach itself, so the arms must differ in reach by 3x or more to
separate them; at equal reach no arm can answer this.

shortcut: nats per arm come from each arm's own 32-batch eval, so the fit carries the eval noise (~0.002) and
is only useful for an exponent, never for a precise constant.
Run: python -m bench.repair_reach artifacts/kaggle_hero_v32_r*.npz artifacts/kaggle_hero_v32_repaired.npz
"""

import argparse
import pathlib
import re

import numpy as np


def reach(path):
    """Mean and maximum correction size in units of one code step, over every tensor that carries a patch."""
    with np.load(path, allow_pickle=False) as z:
        per = []
        for name in z["meta_ternary"].tolist():
            if name + "|a" not in z.files:
                continue
            gamma = z[name + "|gamma"].astype(np.float32)
            d = (z[name + "|a"].astype(np.float32) @ z[name + "|b"].astype(np.float32)) * float(z[name + "|dscale"])
            per.append(np.abs(d).ravel() / np.repeat(gamma, d.shape[1]))
    if not per:
        return 0.0, 0.0
    r = np.concatenate(per)
    return float(r.mean()), float(r.max())


def scores_from_log(log):
    """The `reloaded file scores X` numbers in fit order, one per rank the log ran."""
    lines = pathlib.Path(log).read_text(encoding="utf-8", errors="replace").splitlines()
    return [float(m.group(1)) for m in (re.search(r"reloaded file scores ([0-9.]+)", ln) for ln in lines) if m]


def fit(points):
    """Exponent k in gain = C reach^k, by least squares on log-log; returns (k, C)."""
    x = np.log([p[0] for p in points])
    y = np.log([p[1] for p in points if p[1] > 0])
    if len(x) < 2 or len(y) != len(x):
        raise SystemExit("need at least two arms with a positive gain to separate exponents")
    k, c = np.polyfit(x, y, 1)
    return float(k), float(np.exp(c))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="path=score, or just a path (reach only)")
    ap.add_argument("--baseline", type=float, default=None, help="the unpatched score; gain = baseline - score")
    args = ap.parse_args(argv)

    points = []
    for arm in args.arms:
        path, _, sc = arm.partition("=")
        mean, mx = reach(path)
        print("%-46s reach mean %.4f max %.4f  nats %s" % (path, mean, mx, sc or "-"))
        if sc and args.baseline is not None:
            points.append((mean, args.baseline - float(sc)))
    if len(points) >= 2:
        k, c = fit(points)
        print("gain = %.4f * reach^%.2f over %d arms" % (c, k, len(points)))
        print("exponent 2 = quadratic well, 1 = first order only; arms must span reach by 3x to separate them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
