"""Multiply real GSM8K rows by resampling their numbers.

The symbolic target does not care what the numbers are: `n1+(n1/2)` stays the same expression when 48
becomes 26, so one annotated real question yields any number of training rows in real English. That is how
a 4,171-row corpus becomes millions of tokens without writing a generator.

Only the numbers that appear in the question are rewritten, same value always gets the same replacement, and
the answer is recomputed from the expression rather than trusted from the original row.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from bench.gsm8k_symbolic import NUM, question_numbers, row
from bench.symbolic_math import _fmt, evaluate, fill


def resample(question, rng, hi=999):
    """Same question with its numbers replaced; every occurrence of one number moves together."""
    values = question_numbers(question)
    if not values:
        return None, None
    new = {}
    used = set()
    for v in values:
        pick = rng.randint(1, hi)
        while pick in used:
            pick = rng.randint(1, hi)
        used.add(pick)
        new[v] = float(pick)

    def one(m):
        v = float(m.group())
        return str(int(new[v])) if v in new else m.group()

    return NUM.sub(one, question.translate(str.maketrans("", "", ",$"))), [new[v] for v in values]


def variants(question, answer, per_row, seed=0, hi=999):
    base = row(question, answer)
    if not base:
        return []
    rng = random.Random(seed)
    out = [base]
    for _ in range(per_row):
        q, values = resample(question, rng, hi)
        if not q:
            continue
        try:
            got = float(evaluate(fill(base["expr"], values)))
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
        if not abs(got) < 1e9:
            continue
        out.append({"question": q, "expr": base["expr"], "answer": _fmt(round(got, 4))})
    return out


def build(src, per_row, seed=0, limit=0, hi=999):
    out = []
    for line in Path(src).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out.extend(variants(r["question"], r["answer"], per_row, seed, hi))
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/gsm8k/train.jsonl")
    ap.add_argument("--per-row", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--hi", type=int, default=999, help="largest replacement number")
    ap.add_argument("--out", default="data/math/gsm8k_aug.txt")
    a = ap.parse_args(argv)
    rows = build(a.src, a.per_row, a.seed, a.limit, a.hi)
    text = "".join("Q: %s\nA: EXPR: %s\nANSWER: %s\n\n" % (r["question"], r["expr"], r["answer"]) for r in rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    print("rows %d  bytes %d" % (len(rows), len(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
