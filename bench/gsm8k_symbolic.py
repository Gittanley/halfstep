"""Distil a word problem into one arithmetic form: the question's numbers become symbols n1, n2, ...

The 13M arm throws its capacity away copying "80000" token by token and gets the digits wrong. If the
target is `EXPR: n1*n2-n3`, the model only has to place four symbols and the calculator substitutes the
question's own numbers. This module builds that dataset from real GSM8K rows by forward-substituting the
per-step annotations into a single expression, and it refuses every row it cannot re-verify.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from bench.symbolic_math import evaluate

NUM = re.compile(r"\d+(?:\.\d+)?")
ANN = re.compile(r"<<([^>]+)=([^>]+)>>")
FINAL = re.compile(r"####\s*([-\d,\.]+)")
SYM = re.compile(r"n(\d+)")
STRIP = str.maketrans("", "", ",$")
LIT = re.compile(r"\d+(?:\.\d+)?")


def question_numbers(question):
    """The numbers a reader sees, in order of appearance, without duplicates."""
    out, seen = [], set()
    for tok in NUM.findall(question.translate(STRIP)):
        v = float(tok)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def annotations(text):
    """(expr, value) for every <<expr=value>> in order; a row that will not parse is dropped."""
    out = []
    for expr, val in ANN.findall(text):
        try:
            out.append((expr.strip(), float(val.translate(STRIP))))
        except ValueError:
            return []
    return out


def _substitute(expr, values, env, used):
    """Replace each literal by a symbol (question number) or by the earlier step that produced it."""

    def one(m):
        v = float(m.group())
        for i, qv in enumerate(values):
            if abs(v - qv) < 1e-9:
                return "n%d" % (i + 1)
        for vv, ee in env.items():
            if abs(v - vv) < 1e-9 and vv not in used:
                used.add(vv)
                return "(" + _substitute(ee, values, env, used) + ")"
        return m.group()

    return LIT.sub(one, expr)


def fill(expr, values):
    """Substitute the question's numbers for the symbols, refusing an out-of-range index."""

    def one(m):
        i = int(m.group(1))
        if not 1 <= i <= len(values):
            raise ValueError("symbol n%d has no question number" % i)
        return repr(values[i - 1])

    return SYM.sub(one, expr)


def _verified(target, values, want):
    """True when the symbolic expression, with the question's numbers substituted, reproduces the answer."""
    try:
        got = float(evaluate(fill(target, values)))
    except (ValueError, SyntaxError, ZeroDivisionError):
        return False
    return abs(got - want) <= 1e-3 * max(1.0, abs(want))


def _fmt(v):
    return str(int(v)) if abs(v - round(v)) < 1e-9 else repr(v)


def row(question, answer):
    """A training row whose target is a symbolic expression, or None if the row cannot be distilled."""
    pairs = annotations(answer)
    final = FINAL.findall(answer)
    if not pairs or not final:
        return None
    want = float(final[-1].translate(STRIP))
    values = question_numbers(question)
    if not values:
        return None
    env, target = {}, None
    for expr, val in pairs:
        sym = _substitute(expr, values, env, set())
        env[val] = sym
        if abs(val - want) < 1e-6:
            target = sym
            break
    if target is None or not SYM.search(target) or not _verified(target, values, want):
        return None
    return {"question": question, "expr": target, "answer": _fmt(want)}


def corpus_text(rows):
    return "".join("Q: %s\nA: EXPR: %s\nANSWER: %s\n\n" % (r["question"], r["expr"], r["answer"]) for r in rows)


def records(path, limit=0):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        got = row(r["question"], r["answer"])
        if got:
            out.append(got)
        if limit and len(out) >= limit:
            break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/gsm8k/train.jsonl")
    ap.add_argument("--out", default="data/math/gsm8k_sym.txt")
    ap.add_argument("--eval-out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    rows = records(a.src, a.limit)
    text = corpus_text(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    print("rows %d  bytes %d" % (len(rows), len(text)))
    if a.eval_out:
        with open(a.eval_out, "w", encoding="utf-8") as f:
            for r in rows[:200]:
                f.write(json.dumps({"question": r["question"], "answer": "#### " + r["answer"]}) + "\n")


if __name__ == "__main__":
    sys.exit(main())
