"""The kill gate as a decision problem: what a gate costs, in lost wins and in GPU.

A screen kills an arm when its early read looks worse than the control. Today's gate is a fixed number
(KEEP_GATE 0.02 in the proposer). A gate makes two errors and both are priced here: killing an arm that
would have won throws the win away, and keeping one that will lose pays for a full run.

    python -m bench.kill_gate
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

from bench.trajectory import pairs, target
from bench.windows import window_means

GATES = (0.02, 0.05, 0.10)
MS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
FULL = 700


def arm_groups(rs=None, k=200):
    """(file, label, per-seed three-window delta, full-run delta) for every banked arm."""
    ps = pairs(rs)
    out = []
    for f, label in sorted({(p[0], p[1]) for p in ps}):
        rows = sorted([p for p in ps if (p[0], p[1]) == (f, label)], key=lambda p: p[3]["seed"])
        d = [float(np.mean(np.subtract(window_means(a["curve"], k), window_means(c["curve"], k))))
             for _, _, a, c in rows]
        full = [target(a) - target(c) for _, _, a, c in rows]
        out.append({"file": f, "label": label, "delta": d, "full": float(np.mean(full))})
    return out


def frontier(gs, gates=GATES, ms=MS, k=200):
    rows = []
    for gate in gates:
        wins = [g for g in gs if g["full"] < -gate]
        for m in ms:
            lost, kept_bad, spent = [], 0, 0.0
            for g in gs:
                d = float(np.mean(g["delta"]))
                n = len(g["delta"])
                e = float(np.std(g["delta"], ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                keep = d < -m * e
                spent += 1.0 if keep else k / FULL
                if keep and g["full"] >= -gate:
                    kept_bad += 1
                elif not keep and g["full"] < -gate:
                    lost.append(g["full"])
            rows.append(
                {
                    "gate": gate,
                    "m": m,
                    "n_wins": len(wins),
                    "lost": len(lost),
                    "lost_nats": round(sum(lost), 4),
                    "kept_bad": kept_bad,
                    "spent": round(spent, 2),
                }
            )
    return rows


def summary(gs, rows):
    print(
        f"arms {len(gs)}  wins@0.05 {sum(1 for g in gs if g['full'] < -0.05)}"
        f"  wins@0.02 {sum(1 for g in gs if g['full'] < -0.02)}"
    )
    print(f"{'gate':>5} {'m':>4} {'wins':>5} {'lost':>5} {'lost_nats':>10} {'kept_bad':>9} {'spent':>7}")
    for r in rows:
        print(
            f"{r['gate']:5.2f} {r['m']:4.1f} {r['n_wins']:5d} {r['lost']:5d}"
            f" {r['lost_nats']:10.4f} {r['kept_bad']:9d} {r['spent']:7.2f}"
        )
    return rows


def main():
    gs = arm_groups()
    rows = frontier(gs)
    summary(gs, rows)
    pathlib.Path("logs/kill_gate.json").write_text(
        json.dumps({"arms": gs, "frontier": rows}, indent=1), encoding="utf-8"
    )
    print("wrote logs/kill_gate.json")


if __name__ == "__main__":
    main()
