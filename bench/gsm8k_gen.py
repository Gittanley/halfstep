"""GSM8K-shaped grade-school word problems with exact answers, for a fine-tune that can transfer.

`bench/symbolic_math.py` generates bare arithmetic and a 5.31M arm learned its parse and its operator
perfectly (80/80) and none of its digit arithmetic; real GSM8K still scored EM 0.000 with the calculator
tool on, because six arithmetic templates are not word problems. This generator closes that gap in the
data instead of in the model: named people, shops, containers and distractors, one to three reasoning
clauses with real intermediate values, and the same `EXPR:` / `ANSWER:` tool line the decoder uses.

Every record is re-derived by `bench.symbolic_math.py::evaluate` before it is written, so a template bug
cannot produce a wrong label -- the one failure mode that would make a fine-tune look like it learned
arithmetic.

Run: python -u -m bench.gsm8k_gen --records 200000 --out data/math/gsm8k.txt --eval-out data/math/gsm8k_eval.jsonl
"""

import argparse
import json
import random
import re
from pathlib import Path

from bench.symbolic_math import _fmt, evaluate

NAMES = (
    "Tom",
    "Lily",
    "Ana",
    "Ben",
    "Cara",
    "Dan",
    "Eve",
    "Finn",
    "Gia",
    "Hugo",
    "Ivy",
    "Jon",
    "Mia",
    "Ned",
    "Olga",
    "Pete",
    "Quinn",
    "Rosa",
    "Sam",
    "Tara",
)
ITEMS = (
    "marbles",
    "pencils",
    "stickers",
    "apples",
    "books",
    "coins",
    "shells",
    "crayons",
    "cards",
    "buttons",
    "beads",
    "cookies",
    "stamps",
    "ribbons",
    "pears",
    "plums",
)
STRIP_NUM = str.maketrans("", "", ",$")
SHE = {"Lily", "Ana", "Cara", "Eve", "Gia", "Ivy", "Mia", "Olga", "Rosa", "Tara"}
CONTAINERS = ("box", "bag", "basket", "tray", "crate", "packet", "shelf", "jar")
PLACES = ("shop", "market", "fair", "store", "library", "bakery", "park", "school")


def _plural(word):
    if word == "shelf":
        return "shelves"
    return word + ("es" if word.endswith(("x", "s", "ch", "sh")) else "s")


def _subj(name, cap=False):
    """Pronoun that agrees with the name, so the prose is not 50% misgendered."""
    p = "she" if name in SHE else "he"
    return p.capitalize() if cap else p


def _uniq(rng, n=2):
    out = []
    while len(out) < n:
        x = rng.randint(2, 999) if rng.random() < 0.4 else rng.randint(11, 96)
        if x not in out:
            out.append(x)
    return out


def _buy_then_give(rng):
    a, b, c = _uniq(rng, 3)
    a, c = a + b + c + 5, min(c, a)  # keep the running total positive
    name, item, place = rng.choice(NAMES), rng.choice(ITEMS), rng.choice(PLACES)
    other, d = rng.choice(ITEMS), rng.randint(2, 60)
    q = "%s has %d %s. %s buys %d more at the %s, then gives %d of them away. How many %s does %s have now?" % (
        name,
        a,
        item,
        _subj(name, True),
        b,
        place,
        c,
        item,
        _subj(name),
    )
    r = "%s starts with %d %s and buys %d more, so %d + %d = %d. %s gives %d away, so %d - %d = %d. " % (
        name,
        a,
        item,
        b,
        a,
        b,
        a + b,
        _subj(name, True),
        c,
        a + b,
        c,
        a + b - c,
    )
    r += "The %d %s at the %s are not %s." % (d, other, place, item)
    return {"question": q, "reasoning": r, "expr": "%d + %d - %d" % (a, b, c), "value": a + b - c}


def _boxes_plus_singles(rng):
    a, b, c = _uniq(rng, 3)
    b, c = min(b, 40), min(c, 300)
    name, item, cont = rng.choice(NAMES), rng.choice(ITEMS), rng.choice(CONTAINERS)
    q = "Each %s has %d %s. %s buys %d full %s and %d loose %s. How many %s does %s buy?" % (
        cont,
        a,
        item,
        name,
        b,
        _plural(cont),
        c,
        item,
        item,
        name,
    )
    r = "%d %s of %d %s makes %d * %d = %d. Adding the %d loose %s gives %d + %d = %d. " % (
        b,
        _plural(cont),
        a,
        item,
        a,
        b,
        a * b,
        c,
        item,
        a * b,
        c,
        a * b + c,
    )
    return {"question": q, "reasoning": r, "expr": "%d * %d + %d" % (a, b, c), "value": a * b + c}


def _shared_then_extra(rng):
    k, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(1, 40)
    a = k * b
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    q = (
        "%s has %d %s. %s shares them equally among %d friends, then finds %d more %s. "
        "How many %s does each friend get?" % (name, a, item, _subj(name, True), b, c, item, item)
    )
    r = "%d %s shared among %d friends is %d / %d = %d each. The %d found %s were not shared. " % (
        a,
        item,
        b,
        a,
        b,
        k,
        c,
        item,
    )
    return {"question": q, "reasoning": r, "expr": "%d / %d" % (a, b), "value": k}


def _price_discount(rng):
    a, b = rng.randint(2, 60), rng.randint(2, 40)
    c = rng.randint(1, max(1, a * b - 1))  # a discount larger than the bill would make the answer negative
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    q = "%s buys %d %s at %d coins each and gets a %d coin discount at the checkout. How much does %s pay?" % (
        name,
        b,
        item,
        a,
        c,
        name,
    )
    r = (
        "%s buys %d %s at %d coins each, which costs %d * %d = %d coins. "
        "After the %d coin discount it is %d - %d = %d. "
    ) % (
        name,
        b,
        item,
        a,
        a,
        b,
        a * b,
        c,
        a * b,
        c,
        a * b - c,
    )
    return {"question": q, "reasoning": r, "expr": "%d * %d - %d" % (a, b, c), "value": a * b - c}


def _daily(rng):
    a, b = rng.randint(4, 40), rng.randint(3, 14)
    c = rng.randint(1, max(1, a * b - 1))
    name, task = rng.choice(NAMES), rng.choice(("pages", "problems", "rows", "laps"))
    q = "%s reads %d %s every day for %d days, but on one day %s skips %d. How many %s does %s read in total?" % (
        name,
        a,
        task,
        b,
        _subj(name),
        c,
        task,
        _subj(name),
    )
    r = "%d days of %d %s is %d * %d = %d. Skipping %d leaves %d - %d = %d. " % (
        b,
        a,
        task,
        a,
        b,
        a * b,
        c,
        a * b,
        c,
        a * b - c,
    )
    return {"question": q, "reasoning": r, "expr": "%d * %d - %d" % (a, b, c), "value": a * b - c}


def _three_days(rng):
    a, b, c = _uniq(rng, 3)
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    q = "%s collects %d %s on Monday, %d on Tuesday and %d on Wednesday. How many %s does %s have in all?" % (
        name,
        a,
        item,
        b,
        c,
        item,
        name,
    )
    r = "Monday and Tuesday give %d + %d = %d. Adding Wednesday gives %d + %d = %d. " % (
        a,
        b,
        a + b,
        a + b,
        c,
        a + b + c,
    )
    return {"question": q, "reasoning": r, "expr": "%d + %d + %d" % (a, b, c), "value": a + b + c}


def _two_items(rng):
    a, b, d, e = _uniq(rng, 4)
    b, d = min(b, 30), min(d, 30)
    name = rng.choice(NAMES)
    item1, item2 = rng.sample(ITEMS, 2)
    q = "%s buys %d %s at %d coins each and %d %s at %d coins each. How many coins does %s spend?" % (
        name,
        b,
        item1,
        a,
        d,
        item2,
        e,
        name,
    )
    r = "%d %s cost %d * %d = %d. %d %s cost %d * %d = %d. Together %d + %d = %d. " % (
        b,
        item1,
        a,
        b,
        a * b,
        d,
        item2,
        e,
        d,
        e * d,
        a * b,
        e * d,
        a * b + e * d,
    )
    return {"question": q, "reasoning": r, "expr": "%d * %d + %d * %d" % (a, b, e, d), "value": a * b + e * d}


def _half_and_more(rng):
    k, c = rng.randint(2, 60), rng.randint(1, 50)
    a = 2 * k
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    q = "%s had %d %s. She used half of them and then bought %d more. How many %s does she have?" % (
        name,
        a,
        item,
        c,
        item,
    )
    r = "Half of %d is %d / 2 = %d. Buying %d more gives %d + %d = %d. " % (a, a, k, c, k, c, k + c)
    return {"question": q, "reasoning": r, "expr": "%d / 2 + %d" % (a, c), "value": k + c}


FAMILIES = {
    "buy_then_give": _buy_then_give,
    "boxes_plus_singles": _boxes_plus_singles,
    "shared_then_extra": _shared_then_extra,
    "price_discount": _price_discount,
    "daily": _daily,
    "three_days": _three_days,
    "two_items": _two_items,
    "half_and_more": _half_and_more,
}


def record(family, rng):
    row = FAMILIES[family](rng)
    want = float(row["value"])
    got = float(evaluate(row["expr"]))
    if abs(got - want) > 1e-9:
        raise ValueError("template disagrees with the evaluator: %s = %r, claimed %r" % (row["expr"], got, want))
    if want < 0:
        raise ValueError("grade-school answers are positive, template produced %r" % (want,))
    if not float(want).is_integer():
        raise ValueError("non-integer answer, the tool grammar only accepts exact numbers: %r" % (want,))
    row["family"] = family
    row["answer"] = "%s\nEXPR: %s\nANSWER: %s" % (row["reasoning"].strip(), row["expr"], _fmt(want))
    return row


ANN = re.compile(r"<<([^>]+)=([^>]+)>>")
FINAL = re.compile(r"####\s*([-\d,\.]+)")


def from_real(path, limit=0):
    """Real GSM8K rows rewritten into the tool grammar.

    93.7% of the training rows end their chain with an annotation that IS the final answer, so the last
    `<<expr=value>>` becomes the EXPR line and the calculator can supply the arithmetic. Every kept row is
    re-derived by the evaluator, so a row whose last step is not the answer is dropped instead of taught.
    """
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for r in rows if not limit else rows[:limit]:
        final = FINAL.search(r["answer"])
        anns = ANN.findall(r["answer"])
        if not final or not anns:
            continue
        want = final.group(1).translate(STRIP_NUM)
        expr = anns[-1][0].strip()
        try:
            if abs(float(evaluate(expr)) - float(want)) > 1e-6:
                continue
        except (ValueError, ZeroDivisionError):
            continue
        reasoning = ANN.sub("", r["answer"][: final.start()]).strip()  # "<<a=1>>1" leaves "a=1"
        out.append({
            "question": r["question"].strip(),
            "reasoning": reasoning,
            "expr": expr,
            "value": float(want),
            "family": "real",
            "answer": "%s\nEXPR: %s\nANSWER: %s" % (reasoning, expr, _fmt(float(want))),
        })
    return out


def corpus_text(rows):
    return "".join("Q: %s\nA: %s\n\n" % (r["question"], r["answer"]) for r in rows)


def records(n, seed=0, families=None):
    names = families or list(FAMILIES)
    rng = random.Random(seed)
    return [record(names[i % len(names)], rng) for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*", default=None)
    ap.add_argument("--real", default=None, help="rewrite this GSM8K jsonl into the tool grammar")
    ap.add_argument("--out", default="data/math/gsm8k.txt")
    ap.add_argument("--eval-out", default=None)
    ap.add_argument("--eval-records", type=int, default=200)
    a = ap.parse_args(argv)
    rows = from_real(a.real) if a.real else records(a.records, a.seed, a.families)
    text = "".join("Q: %s\nA: %s\n\n" % (r["question"], r["answer"]) for r in rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    if a.eval_out:
        held = records(a.eval_records, a.seed + 99991, a.families)
        body = (
            "\n".join(json.dumps({"question": r["question"], "answer": "#### %s" % _fmt(r["value"])}) for r in held)
            + "\n"
        )
        Path(a.eval_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.eval_out).write_text(body, encoding="utf-8")
    q = [len(r["question"]) for r in rows]
    print("%d records, %d families, %d bytes -> %s" % (len(rows), len(a.families or FAMILIES), len(text), out))
    print("question bytes mean %.0f max %d; every label re-derived by the evaluator" % (sum(q) / len(q), max(q)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
