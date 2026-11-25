"""Synthetic grade-school arithmetic with exact answers, for the thinking axis.

The shipped 29.6M body scores EM 0.000 on GSM8K (measured, `bench/gsm8k.py`) because it has never seen a
number line. This generator produces unlimited questions whose answers are exact by construction, in two
formats: the tool grammar (`EXPR:` then `ANSWER:`) and plain solutions. Every record is verified by the
same whitelisted evaluator a decoder would call, so a formatting bug cannot quietly create a wrong label
-- that is the one failure mode that would make a fine-tune look like it learned arithmetic.

Run: python -u -m bench.symbolic_math --records 200000 --out data/math/math.txt
"""

import argparse
import ast
import json
import operator
import random
import re
from pathlib import Path

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
}
NAMES = ("Ana", "Ben", "Cara", "Dan", "Eve", "Finn", "Gia", "Hugo", "Ivy", "Jon")
SYM = re.compile(r"n(\d+)")
LIT = re.compile(r"\d+(?:\.\d+)?")
STRIP = str.maketrans("", "", ",$")


def evaluate(expr, symbols=None):
    """Whitelisted evaluator: numbers and + - * / unary minus, nothing else can execute.

    `symbols` maps names such as n1 to values, so a distilled target can name the question's numbers
    instead of copying their digits.
    """
    symbols = symbols or {}

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in symbols:
            return symbols[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.operand))
        raise ValueError("expression is not plain arithmetic: %r" % (expr,))

    return walk(ast.parse(expr, mode="eval"))


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else ("%.3f" % x).rstrip("0").rstrip(".")


def _add(rng):
    a, b = rng.randint(11, 999), rng.randint(11, 999)
    return (
        ("%s has %d marbles and buys %d more. How many marbles does %s have?" % (rng.choice(NAMES), a, b, "he")),
        a + b,
        "%d + %d" % (a, b),
    )


def _sub(rng):
    a, b = rng.randint(50, 999), rng.randint(11, 49)
    return ("A box holds %d pens and %d are taken out. How many are left?" % (a, b)), a - b, "%d - %d" % (a, b)


def _mul(rng):
    a, b = rng.randint(2, 99), rng.randint(2, 12)
    return ("Each bag has %d apples and there are %d bags. How many apples in all?" % (a, b)), a * b, "%d * %d" % (a, b)


def _div(rng):
    b, q = rng.randint(2, 12), rng.randint(2, 99)
    return ("%d sweets are shared equally among %d children. How many each?" % (b * q, b)), q, "%d / %d" % (b * q, b)


def _two(rng):
    a, b, c = rng.randint(11, 99), rng.randint(2, 9), rng.randint(11, 99)
    return (
        ("A shop sells %d boxes of %d pencils and then %d single pencils. How many pencils in total?" % (a, b, c)),
        a * b + c,
        "%d * %d + %d" % (a, b, c),
    )


def _mul3(rng):
    a, b = rng.randint(101, 999), rng.randint(2, 9)
    return (
        ("A train carries %d people per trip and makes %d trips. How many people in total?" % (a, b)),
        a * b,
        "%d * %d" % (a, b),
    )


FAMILIES = {"add": _add, "sub": _sub, "mul": _mul, "div": _div, "two": _two, "mul3": _mul3}


def question_numbers(question):
    """The numbers a reader sees, in order of appearance, without duplicates."""
    out, seen = [], set()
    for tok in LIT.findall(question.translate(STRIP)):
        v = float(tok)
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def fill(expr, values):
    """Substitute the question's numbers for the symbols, refusing an out-of-range index."""

    def one(m):
        i = int(m.group(1))
        if not 1 <= i <= len(values):
            raise ValueError("symbol n%d has no question number" % i)
        return repr(values[i - 1])

    return SYM.sub(one, expr)


def symbolise(question, expr):
    """Rewrite an expression's literals as n1, n2, ... in order of first appearance in the question."""
    values = question_numbers(question)

    def one(m):
        v = float(m.group())
        for i, qv in enumerate(values):
            if abs(v - qv) < 1e-9:
                return "n%d" % (i + 1)
        return m.group()

    return LIT.sub(one, expr)


def record(family, rng, tool=True, symbolic=False):
    q, gold, expr = FAMILIES[family](rng)
    if not float(evaluate(expr)) == float(gold):
        raise ValueError("generator disagrees with the evaluator: %s = %r, claimed %r" % (expr, evaluate(expr), gold))
    if symbolic:
        expr = symbolise(q, expr)
        if abs(float(evaluate(fill(expr, question_numbers(q)))) - float(gold)) > 1e-9:
            raise ValueError("symbolic rewrite does not reproduce %r: %s" % (gold, expr))
    sol = "EXPR: %s\nANSWER: %s" % (expr, _fmt(gold)) if tool else "%s = %s.\n#### %s" % (expr, _fmt(gold), _fmt(gold))
    return {"question": q, "answer": sol, "value": gold, "family": family}


def records(n, seed=0, families=None, tool=True, symbolic=False):
    names = families or list(FAMILIES)
    rng = random.Random(seed)
    return [record(names[i % len(names)], rng, tool, symbolic) for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--no-tool", action="store_true")
    ap.add_argument("--symbolic", action="store_true", help="write targets over n1, n2, ...")
    ap.add_argument("--out", default="data/math/math.txt")
    ap.add_argument("--eval-out", default=None, help="held-out questions in gsm8k jsonl form")
    ap.add_argument("--eval-records", type=int, default=200)
    a = ap.parse_args(argv)
    rows = records(a.records, a.seed, a.families, not a.no_tool, a.symbolic)
    text = "".join("Q: %s\nA: %s\n\n" % (r["question"], r["answer"]) for r in rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    if a.eval_out:
        held = records(a.eval_records, a.seed + 99991)
        lines = [json.dumps({"question": r["question"], "answer": "#### %s" % _fmt(r["value"])}) for r in held]
        Path(a.eval_out).parent.mkdir(parents=True, exist_ok=True)
        body = "\n".join(lines) + "\n"
        Path(a.eval_out).write_text(body, encoding="utf-8")
    chars = sum(len(r["question"]) + len(r["answer"]) for r in rows)
    print("%d records, %d families, %d bytes of text -> %s" % (len(rows), len(a.families or FAMILIES), len(text), out))
    print("mean %.0f bytes/record; every label re-derived by the evaluator" % (chars / len(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
