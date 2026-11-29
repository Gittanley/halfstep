"""The log-slope `b = -dL/d ln s` of every recorded loss curve, which is the parameter law 1.29 spends.

`exchange(gain, r, b)` needs `b`, and until now `b` was fitted from two Muon points (592 and 1,332 steps)
that the same law then predicted -- self-consistency, not validation. Every `logs/*.json` from
`bench/rule_screen.py` stores the full curve, so the slope can be fitted within each run instead: regress
L on ln(step) over the part of the curve that has left warmup, and report it per rule.

    python -m bench.slope                 # every curve, grouped by rule
    python -m bench.slope --window 0.5    # fraction of the curve to fit (default: the last 60%)
"""

from __future__ import annotations

import argparse
import glob
import json
import math


def fit_slope(curve, steps, window=0.4):
    """`b` from a least-squares line of L against ln(step), over the last `1-window` of the curve."""
    n = len(curve)
    if n < 6:
        return None
    lo = int(n * window)
    xs = [math.log(max(1.0, steps * (i + 1) / n)) for i in range(lo, n)]
    ys = [float(v) for v in curve[lo:]]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    return -sxy / sxx


def collect(window=0.4):
    out = {}
    for path in sorted(glob.glob("logs/*.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "runs" not in d or not isinstance(d["runs"], dict):
            continue
        steps = d.get("steps")
        if not steps:
            continue
        for rule, seeds in d["runs"].items():
            for s in seeds if isinstance(seeds, list) else []:
                b = fit_slope(s.get("curve") or [], steps, window) if isinstance(s, dict) else None
                if b is not None:
                    out.setdefault(rule, []).append((path, d.get("rung"), round(b, 3)))
    return out


def paired(base_token="bnd"):
    """Within one log and seed, `b(arm) - b(plain arm)`: does a lever change the curve's log-slope?

    Comparing `b` across logs mixes rung, horizon and corpus, so the only clean statement is the paired
    difference inside a run: a lever that steepens the late curve makes every later time-saving lever
    worth more (law 1.29 charges `b ln r`), which is a second-order reason to prefer it.
    """
    pairs = []
    for path in sorted(glob.glob("logs/*.json")):
        try:
            with open(path, encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or "runs" not in d or not d.get("steps"):
            continue
        steps = d["steps"]
        arms = {}
        for rule, seeds in d["runs"].items():
            for s in seeds if isinstance(seeds, list) else []:
                b = fit_slope(s.get("curve") or [], steps)
                if b is not None:
                    arms.setdefault(rule, []).append(b)
        plain = [r for r in arms if base_token not in r and r.split("_")[0] in ("adam", "grad")]
        for rule, bs in arms.items():
            if base_token not in rule:
                continue
            for base in plain:
                for i in range(min(len(bs), len(arms[base]))):
                    pairs.append((path, base, rule, bs[i] - arms[base][i]))
    for path, base, rule, d in pairs[:12]:
        print("  %-34s %-16s %-16s %+.3f" % (path.split("/")[-1], base, rule, d))
    if not pairs:
        print("no paired arms found")
        return []
    ds = [d for *_, d in pairs]
    m = sum(ds) / len(ds)
    sd = (sum((x - m) ** 2 for x in ds) / max(1, len(ds) - 1)) ** 0.5
    se = sd / len(ds) ** 0.5
    print("%d pairs, mean %+.3f, sd %.3f, se %.3f, t %.2f"
          % (len(ds), m, sd, se, m / se if se else 0.0))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=0.4, help="fraction of the curve discarded as warmup")
    ap.add_argument("--min-runs", type=int, default=2, help="hide rules with fewer fitted curves")
    ap.add_argument("--paired", default=None, help="paired within-log delta of arms containing this token")
    args = ap.parse_args()
    if args.paired:
        paired(args.paired)
        return
    data = collect(args.window)
    rows = []
    for rule, items in data.items():
        if len(items) < args.min_runs:
            continue
        bs = [b for _, _, b in items]
        mean = sum(bs) / len(bs)
        sd = (sum((b - mean) ** 2 for b in bs) / max(1, len(bs) - 1)) ** 0.5
        rows.append((mean, sd, rule, len(bs), min(bs), max(bs)))
    rows.sort()
    print("%-22s %5s %7s %7s %7s %7s" % ("rule", "n", "mean b", "sd", "min", "max"))
    for mean, sd, rule, n, lo, hi in rows:
        print("%-22s %5d %7.3f %7.3f %7.3f %7.3f" % (rule, n, mean, sd, lo, hi))
    if rows:
        allb = [b for items in data.values() for _, _, b in items]
        print("\n%d curves, median b %.3f" % (len(allb), sorted(allb)[len(allb) // 2]))
        print("law 1.29 quotes b = 0.572 (pool median, MATH 1.32); Muon's own b is 0.45-0.54")


if __name__ == "__main__":
    main()
