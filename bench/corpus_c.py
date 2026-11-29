"""S5: is the curve exponent `c` a property of the CORPUS, the RUNG, or the arm?

Law 1.37 fits `L(s) = A + B s^-c` and every stopping rule descends from it (`dL/d ln s = c(L-A)`).
If `c` were universal, a stopping rule measured on one corpus would transfer to any other. The
15:48-style noise table already says `c` is stable inside a protocol; this asks the next question:
how much of the spread of `c` across 153 recorded logs is BETWEEN experiments (arm / rung / corpus)
and how much is inside one experiment's seeds?

The only labelled corpus pair in the tree is `logs/a_small.json` (wt2) vs `logs/a_ts_small.json`
(TinyStories), both at the small rung with the same rule set, so they are reported separately.

    python -m bench.corpus_c --min-pts 400          # CPU, ~20 s
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import statistics as st

import numpy as np

from bench.curve_law import bins, fit_power

LABELLED = {
    "logs/a_small.json": "wt2",
    "logs/a_ts_small.json": "tinystories",
}


def curves(min_pts):
    """(file, rule, [(step, loss)]) for every recorded curve long enough to fit."""
    out = []
    for f in sorted(glob.glob("logs/*.json")):
        try:
            d = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict):
            continue
        for rule, rs in runs.items():
            for r in rs:
                c = r.get("curve") or []
                if len(c) >= min_pts:
                    out.append((f, rule, c))
    return out


def fit_c(curve):
    """The power-law exponent of one recorded curve, or None if the fit is degenerate."""
    y = np.asarray([p[1] if isinstance(p, (list, tuple)) else p for p in curve], dtype=float)
    s, ls = bins(y, 160)
    if len(s) < 6:
        return None
    _a, _b, c = fit_power(s, ls)
    return c if 0.0 < c < 3.0 else None


def decompose(rows):
    """Within-experiment vs between-experiment spread of c (files with >= 2 curves)."""
    groups = {}
    for f, _rule, c in rows:
        groups.setdefault(f, []).append(c)
    multi = {f: v for f, v in groups.items() if len(v) >= 2}
    if len(multi) < 2:
        return None
    within = [st.pstdev(v) for v in multi.values()]
    means = [float(np.mean(v)) for v in multi.values()]
    weights = [len(v) for v in multi.values()]
    return {
        "files": len(multi),
        "curves": sum(weights),
        "within_sd": float(np.mean(within)),
        "between_sd": float(np.std(means, ddof=1)),
        "c_min": float(min(means)),
        "c_max": float(max(means)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-pts", type=int, default=400)
    a = ap.parse_args(argv)
    rows = []
    for f, rule, curve in curves(a.min_pts):
        c = fit_c(curve)
        if c is not None:
            rows.append((f, rule, c))
    if not rows:
        print("no curve long enough (%d points) to fit" % a.min_pts)
        return 1
    cs = [c for _, _, c in rows]
    print(
        "%d curves from %d files: c median %.3f  IQR %.3f..%.3f  range %.3f..%.3f"
        % (
            len(rows),
            len({f for f, _, _ in rows}),
            st.median(cs),
            np.percentile(cs, 25),
            np.percentile(cs, 75),
            min(cs),
            max(cs),
        )
    )
    d = decompose(rows)
    if d:
        print(
            "within-experiment sd %.3f  between-experiment sd %.3f  over %d files / %d curves"
            % (d["within_sd"], d["between_sd"], d["files"], d["curves"])
        )
        print(
            "between/within = %.2f  (1.0 means c is a per-protocol law; >> 1 means c belongs to the experiment)"
            % (d["between_sd"] / d["within_sd"])
        )
    for f, label in LABELLED.items():
        v = [c for ff, _, c in rows if ff == f]
        if v:
            print("%-24s %-12s %d curves  c median %.3f  sd %.3f" % (f, label, len(v), st.median(v), st.pstdev(v)))
    volt = [c for f, _, c in rows if f in LABELLED]
    if len(volt) >= 4:
        print(
            "labelled corpora: %d curves, c spans %.3f..%.3f - a %.0f%% spread at ONE rung"
            % (len(volt), min(volt), max(volt), 100 * (max(volt) - min(volt)) / st.median(volt))
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
