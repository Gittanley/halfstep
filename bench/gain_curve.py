"""Rewrite the boundary surface in the ONE variable the lever really applies: local amplification.

`bench/qat_guard.py::boundary_gain` says `trainer/qat.py::ternary_boundary` multiplies the gradient of
a weight by `k/mean(k)`, peaking at `(1+a)/(1+a(2p-1))` where `p` is the fraction of the row inside the
bump. So an (a, s) arm is a point with a single scalar attached, and two arms with different (a, s) but
equal `G` should score the same if the lever is an amplification and nothing else.

`p(s)` is measured on real weights (`data/ste_dump.npz`, per-tensor `mean|w|`, t = 0.5), not assumed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from bench.qat_guard import boundary_gain

DUMP = "data/ste_dump.npz"
T = 0.5


def bump_fraction(s: float, dump: str = DUMP) -> float:
    """Mean over tensors of the fraction of weights whose |w|/gamma lies within `s` of the threshold."""
    d = np.load(dump)
    w, ti = d["w"].astype(np.float64), d["tensor"]
    out = []
    for k in np.unique(ti):
        x = w[ti == k]
        r = np.abs(x) / max(float(np.mean(np.abs(x))), 1e-12)
        out.append(float(np.mean(np.exp(-(((r - T) / s) ** 2)))))
    return float(np.mean(out))


def gain(a: float, s: float, cache: dict[float, float]) -> float:
    if s not in cache:
        cache[s] = bump_fraction(s)
    return boundary_gain(a, cache[s])


def points(path: str) -> list[tuple[float, float, float, float]]:
    """(a, s, G, val) per point, `val` being the mean over that point's seeds."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = doc["rows"] if isinstance(doc, dict) else doc
    cache: dict[float, float] = {}
    by_point: dict[int, list[float]] = {}
    knobs: dict[int, tuple[float, float]] = {}
    for i, r in enumerate(rows):
        a, s = float(r["boundary"][0]), float(r["boundary"][1])
        key = int(r.get("point", i))
        by_point.setdefault(key, []).append(float(r["val"]))
        knobs[key] = (a, s)
    return [(a, s, gain(a, s, cache), float(np.mean(by_point[k]))) for k, (a, s) in knobs.items()]


def main() -> None:
    for path in sys.argv[1:]:
        print(f"== {path}")
        print("   a     s     p      G      val")
        for a, s, g, v in points(path):
            print(f"{a:5.2f} {s:5.3f} {bump_fraction(s):6.4f} {g:6.2f} {v:8.4f}")


if __name__ == "__main__":
    main()
