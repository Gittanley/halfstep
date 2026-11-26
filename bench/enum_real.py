"""T22.12: how deep is a real GSM8K solution, as a tree and as a search problem?

The synthetic arithmetic arm reached tool EM 0.990 because its answers are two operations deep over the
question's own numbers. Real GSM8K scores 0.000 after six templates, 27M tokens of GSM8K-shaped prose,
symbolic distillation and a warm start. The candidate-enumeration route (`bench/enum_math.py`) already
showed that enumerating expressions over the question's numbers does not shrink the problem.

This file measures the two quantities that decide whether any enumerator could: the SIZE of the gold
expression as a tree, and the DEPTH at which the gold value becomes reachable by combining the
question's numbers with one another. Reachability is the cheapest possible search -- no syntax, no
repeated subexpressions, just sets of values at each operation count -- so its curve is a lower bound
on what any enumeration or search scheme has to pay.

Values are rounded to 6 decimals before counting, because a set of floats is not a set.

Run: python -u -m bench.enum_real --rows 200
"""

import argparse
import ast
import math
from pathlib import Path

from bench.gsm8k_symbolic import question_numbers

SRC = Path("data/math/gsm8k_sym.txt")
TOL = 1e-6
CAP = 200_000


def rows(path=SRC):
    """(question, expr, answer) for every readable row of the symbolic corpus."""
    text = Path(path).read_text(encoding="utf-8")
    out = []
    for block in text.split("\n\n"):
        q = [ln[3:] for ln in block.splitlines() if ln.startswith("Q: ")]
        e = [ln.split("EXPR: ", 1)[1] for ln in block.splitlines() if "EXPR: " in ln]
        a = [ln[8:] for ln in block.splitlines() if "ANSWER: " in ln]
        if q and e and a:
            try:
                out.append((q[0], e[0], float(a[0])))
            except ValueError:
                continue
    return out


def nodes(expr):
    """Operators and leaves in the expression tree."""
    tree = ast.parse(expr, mode="eval")

    def walk(n):
        if isinstance(n, ast.BinOp):
            return 1 + walk(n.left) + walk(n.right)
        if isinstance(n, ast.UnaryOp):
            return 1 + walk(n.operand)
        return 1

    return walk(tree.body)


def _pair(a, b):
    out = [a + b, a - b, b - a, a * b]
    if b:
        out.append(a / b)
    if a:
        out.append(b / a)
    return out


def reach(values, depth, cap=CAP):
    """Cumulative rounded value sets S[0..depth]; S[d] = everything reachable with at most d operations."""
    levels = [{round(v, 6) for v in values}]
    seen = set(levels[0])
    frontier = set(seen)
    for _ in range(depth):
        nxt = set()
        prev = sorted(frontier)
        for i, a in enumerate(prev):
            for b in prev[i:]:
                for v in _pair(a, b):
                    if not math.isfinite(v) or abs(v) > 1e12:
                        continue
                    nxt.add(round(v, 6))
        seen |= nxt
        levels.append(set(seen))
        frontier = nxt - levels[-2]
        if len(seen) > cap:
            break
    while len(levels) <= depth:
        levels.append(set(seen))
    return levels


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--rows", type=int, default=200, help="questions used for the reachability curve")
    ap.add_argument("--depth", type=int, default=3)
    a = ap.parse_args(argv)

    all_rows = rows(a.src)
    sizes = sorted(nodes(e) for _, e, _ in all_rows)
    print(f"rows {len(all_rows)}  gold nodes median {sizes[len(sizes) // 2]}  max {sizes[-1]}")
    for le in (3, 5, 7, 9, 12):
        share = sum(1 for s in sizes if s <= le) / len(sizes)
        print(f"  share of golds with <= {le:2d} nodes: {share:.3f}")

    hit = [0] * (a.depth + 1)
    size_sum = [0] * (a.depth + 1)
    used = 0
    for question, _expr, want in all_rows[: a.rows]:
        nums = question_numbers(question)
        if not nums:
            continue
        levels = reach(nums, a.depth)
        used += 1
        for d in range(1, a.depth + 1):
            size_sum[d] += len(levels[d])
            hit[d] += abs(round(want, 6)) in levels[d] or any(abs(v - want) <= TOL for v in levels[d])
    print(f"reachability over {used} questions, numbers from the question text only")
    for d in range(1, a.depth + 1):
        print(
            f"  depth {d}: gold reachable {hit[d] / max(used, 1):.3f}"
            f"   median value set {size_sum[d] / max(used, 1):.0f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
