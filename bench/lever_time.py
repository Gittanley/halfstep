"""Every lever priced at equal WALL CLOCK, not equal steps.

Law 1.29 says an equal-step gain `g` becomes `g + b*ln r` at equal seconds, where `r` is the step-time
ratio. Every recorded arm stored its seconds, so the exchange can be applied to levers the law was not
fitted on (boundary, GCtrl, augmentation, the gradient rule, optimizers) and the recipe question "is this
lever worth its step cost" gets a number per lever.

`r` ESTIMATOR: these logs were collected while other jobs shared the GPU (a stale watcher once trained
beside them and inflated boundary arms to 2.6x), so contention only ever ADDS seconds. The step cost of a
rule is therefore the MINIMUM ratio observed for it over every log that compared it with a control, and the
loss gain is the median paired delta. `--all` prints the per-log rows instead.
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
import statistics
import sys

import numpy as np

B_POOL = 0.572  # MATH 1.32 pool median
B_MUON = 0.542  # Muon's own curve slope (MATH 1.29/1.32), not the old endpoint 0.422


def exchange(gain_step, r, b=B_POOL):
    return gain_step + b * math.log(r)


def runs():
    """[(file, {(rule, seed): val}, {rule: [(ms/step, seed)]})] for every log with two arms or more."""
    out = []
    for f in sorted(glob.glob("logs/*.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.loads(fh.read())
        except (OSError, ValueError):
            continue
        groups = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(groups, dict) or len(groups) < 2:
            continue
        pts, ms = {}, collections.defaultdict(list)
        for rule, rs in groups.items():
            for i, r in enumerate(rs):
                curve = r.get("curve") or []
                if not isinstance(r.get("val"), (int, float)) or not isinstance(r.get("sec"), (int, float)):
                    continue
                if not curve:
                    continue
                seed = r.get("seed", i)
                pts[(rule, seed)] = float(r["val"])
                ms[rule].append((1000.0 * float(r["sec"]) / len(curve), seed))
        if pts:
            out.append((f, pts, dict(ms)))
    return out


def control(ms):
    """The arm every other arm is compared with: the one with the cheapest step, preferably adam/grad."""
    for name in ("adam", "grad", "adamw", "base"):
        if name in ms:
            return name
    return min(ms, key=lambda k: min(x[0] for x in ms[k]))


def per_log():
    rows = []
    for f, pts, ms in runs():
        c = control(ms)
        c_ms = min(x[0] for x in ms[c])
        floor = min(min(x[0] for x in v) for v in ms.values())
        if c_ms > 1.15 * floor:
            continue  # the control itself ran contended: its ratio prices the GPU, not the lever
        for rule in ms:
            if rule == c:
                continue
            pairs = [(pts[(c, s)], pts[(rule, s)]) for (rr, s) in pts if rr == c and (rule, s) in pts]
            if not pairs:
                continue
            g = float(np.mean([b - a for a, b in pairs]))
            r = min(x[0] for x in ms[rule]) / c_ms
            rows.append((os.path.basename(f), rule, g, r, len(pairs)))
    return rows


def aggregate(rows):
    """One row per rule: median paired gain, minimum step ratio (contention only adds seconds)."""
    by_rule = collections.defaultdict(list)
    for _f, rule, g, r, _n in rows:
        by_rule[rule].append((g, r))
    out = []
    for rule, vals in by_rule.items():
        g = statistics.median(v[0] for v in vals)
        r = min(v[1] for v in vals)
        out.append((rule, g, r, len(vals)))
    return sorted(out, key=lambda x: exchange(x[1], x[2], B_POOL))


def main(argv=None):
    all_logs = "--all" in (argv if argv is not None else sys.argv[1:])
    rows = per_log()
    print("| arm | equal-step gain (median) | step ratio r (min) | equal-time at b=0.572 | at b=0.422 | verdict |")
    print("|---|---:|---:|---:|---:|---|")
    for rule, g, r, n in aggregate(rows):
        eq = exchange(g, r, B_POOL)
        eq_m = exchange(g, r, B_MUON)
        verdict = "ships" if eq < -0.02 else ("ties" if eq < 0.02 else "**loses at equal time**")
        print("| %s (%d logs) | %+.4f | %.3f | %+.4f | %+.4f | %s |" % (rule, n, g, r, eq, eq_m, verdict))
    if all_logs:
        print("\nper log:\n| log | arm | gain | r | n |\n|---|---|---:|---:|---:|")
        for f, rule, g, r, n in sorted(rows, key=lambda x: exchange(x[2], x[3], B_POOL)):
            print("| %s | %s | %+.4f | %.3f | %d |" % (f, rule, g, r, n))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
