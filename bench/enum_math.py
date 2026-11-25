"""T22.11 coverage: is the arithmetic answer inside a finite candidate set?

The question this answers is not "can a model predict the expression" but "how big is the
choice set, and does the set separate the right answer from a wrong one". Three static counts
(gold formula size, distinct numbers per question) and one enumerated count (does the gold
value appear among the values reachable by formulas of at most N nodes over the question's own
numbers plus a small constant alphabet).

Two caveats are load bearing and both are reported:
  - repetition is allowed (a formula may use the same number twice), so coverage is an UPPER
    bound for a formula family that uses each number once;
  - a level set over a cap is subsampled deterministically, so coverage is a LOWER bound at
    that level.
The decisive number is `ambiguous`: how often an answer with one operand perturbed lands in the
same candidate set. If a wrong value is in the set as often as the right one, no ranker over this
set can win, and the route is dead regardless of coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import operator
import random
import re
from pathlib import Path

from bench.symbolic_math import evaluate, fill, question_numbers

OPS = (
    ("+", operator.add),
    ("-", operator.sub),
    ("*", operator.mul),
    ("/", operator.truediv),
)
CONSTANTS = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0, 12.0, 60.0, 100.0)
MAX_VALUES = 4000
TOL = 1e-6
CAP = 1e12
BLOCK = re.compile(r"Q: (.*)\nA: .*?EXPR: (.*?)\nANSWER: (.*?)(?:\n|$)")


def _key(v: float) -> float:
    return float(f"{v:.9g}")


def _ok(v: float) -> bool:
    return math.isfinite(v) and abs(v) < CAP


def parse(path) -> list[tuple[str, str, str]]:
    text = Path(path).read_text(encoding="utf-8")
    return [(q, e.strip(), a.strip()) for q, e, a in BLOCK.findall(text)]


def size_of(expr: str) -> int:
    """Internal nodes in a gold expression, counting a constant as a leaf."""
    return len(re.findall(r"[+*/]|(?<!^)-", expr))


def level_sets(nums: list[float], nodes: int = 2, cap: int = MAX_VALUES) -> list[set[float]]:
    """levels[s] = values reachable with exactly s internal nodes over `nums`."""
    levels = [{_key(v) for v in nums if _ok(v)}]
    for s in range(1, nodes + 1):
        dst: set[float] = set()
        for a in range(s):
            b = s - 1 - a
            for x in levels[a]:
                for y in levels[b]:
                    for _, f in OPS:
                        try:
                            z = f(x, y)
                        except ZeroDivisionError:
                            continue
                        if _ok(z):
                            dst.add(_key(z))
        if len(dst) > cap:
            ordered = sorted(dst)
            stride = len(ordered) / cap
            dst = {ordered[int(i * stride)] for i in range(cap)}
        levels.append(dst)
    return levels


def reachable(nums: list[float], nodes: int = 2) -> set[float]:
    out: set[float] = set()
    for level in level_sets(nums, nodes):
        out |= level
    return out


def decoys(expr: str, nums: list[float]) -> list[float]:
    """The gold value with each distinct question number replaced by +1 (wrong answers)."""
    if not nums:
        return []
    base = evaluate(fill(expr, nums))
    out: list[float] = []
    for i in range(len(nums)):
        if nums[i] in nums[:i]:
            continue
        bumped = list(nums)
        bumped[i] = bumped[i] + 1.0
        try:
            got = float(evaluate(fill(expr, bumped)))
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if _ok(got) and abs(got - base) > TOL:
            out.append(got)
    return out


def run(path="data/math/gsm8k_sym.txt", nodes: int = 2, limit: int = 0, cap: int = MAX_VALUES) -> dict:
    rows = parse(path)
    if limit:
        rows = rows[:limit]
    sizes: dict[int, int] = {}
    ks: dict[int, int] = {}
    covered = 0
    trivial = 0
    reachable_at: dict[int, int] = {}
    ambiguous = 0
    set_sizes: list[int] = []
    no_numbers = 0
    for question, expr, _answer in rows:
        nums = question_numbers(question)
        sizes[size_of(expr)] = sizes.get(size_of(expr), 0) + 1
        ks[len(nums)] = ks.get(len(nums), 0) + 1
        try:
            gold = float(evaluate(fill(expr, nums)))
        except (ValueError, ZeroDivisionError, OverflowError):
            no_numbers += 1
            continue
        if not _ok(gold):
            no_numbers += 1
            continue
        if any(abs(gold - v) <= TOL * max(1.0, abs(gold)) for v in nums) or gold in CONSTANTS:
            trivial += 1
        levels = level_sets(list(nums) + list(CONSTANTS), nodes, cap)
        cum: set[float] = set()
        hit_at = None
        for s, level in enumerate(levels):
            cum |= level
            if hit_at is None and any(abs(gold - v) <= TOL * max(1.0, abs(gold)) for v in level):
                hit_at = s
        set_sizes.append(len(cum))
        if hit_at is not None:
            covered += 1
            reachable_at[hit_at] = reachable_at.get(hit_at, 0) + 1
        if any(any(abs(d - v) <= TOL * max(1.0, abs(d)) for v in cum) for d in decoys(expr, nums)):
            ambiguous += 1
    n = len(rows)
    scored = max(1, n - no_numbers)
    total_size = sum(sizes.values()) or 1
    return {
        "rows": n,
        "unscored": no_numbers,
        "nodes": nodes,
        "cap": cap,
        "gold_size": dict(sorted(sizes.items())),
        "gold_size_cumulative": {
            f"<={k}": sum(v for s, v in sizes.items() if s <= k) / total_size for k in range(0, max(sizes) + 1)
        },
        "numbers_per_question": dict(sorted(ks.items())),
        "covered": covered,
        "coverage": covered / scored,
        "trivial": trivial,
        "trivial_rate": trivial / scored,
        "reachable_at": dict(sorted(reachable_at.items())),
        "median_set": sorted(set_sizes)[len(set_sizes) // 2] if set_sizes else 0,
        "max_set": max(set_sizes) if set_sizes else 0,
        "ambiguous": ambiguous,
        "ambiguity": ambiguous / scored,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="data/math/gsm8k_sym.txt")
    ap.add_argument("--nodes", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cap", type=int, default=MAX_VALUES)
    ap.add_argument("--out", default="logs/enum_math.json")
    a = ap.parse_args()
    random.seed(0)
    out = run(a.src, a.nodes, a.limit, a.cap)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"rows {out['rows']}  unscored {out['unscored']}  nodes {out['nodes']}")
    print(f"gold size hist {out['gold_size']}")
    print(f"gold size cumulative {out['gold_size_cumulative']}")
    print(f"numbers per question {out['numbers_per_question']}")
    print(f"coverage {out['coverage']:.4f}  hit at {out['reachable_at']}")
    print(f"candidate set median {out['median_set']}  max {out['max_set']}")
    print(f"ambiguity {out['ambiguity']:.4f}  ({out['ambiguous']} rows where a perturbed answer is also reachable)")


if __name__ == "__main__":
    main()
