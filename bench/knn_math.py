"""Is the language-to-expression map learnable at all without any learned parameters?

Takes the distilled real GSM8K rows (`data/math/gsm8k_sym.txt`, one symbolic expression per
question) and transfers the nearest neighbour's expression onto the question's own numbers.
A parameter-free floor for "small model cannot do school math": if retrieval cannot transfer a
template either, the failure is in the data, not in the model.

Cross-validated: each row is predicted by its nearest OTHER row.  The helpers are importable so
`bench/math_b.py` can run the same metric on a synthetic corpus of controlled redundancy.
"""

import argparse
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from bench.symbolic_math import evaluate, fill, question_numbers

ROW = re.compile(r"Q: (.*?)\nA: (.*?)\n\n", re.S)
EXPR = re.compile(r"EXPR:\s*(.*)")
ANS = re.compile(r"ANSWER:\s*(-?[\d.]+)")


def load(path):
    """Rows of (question, symbolic expression, answer) from the generated corpus text."""
    text = open(path, encoding="utf-8").read()  # noqa: SIM115 - read once
    rows = []
    for question, body in ROW.findall(text + "\n\n"):
        m_expr, m_ans = EXPR.search(body), ANS.search(body)
        if m_expr and m_ans:
            rows.append((question, m_expr.group(1).strip(), float(m_ans.group(1))))
    return rows


def transfer_nums(expr, vals):
    """Apply a symbolic expression to an explicit number list; None if it cannot be evaluated."""
    try:
        got = float(evaluate(fill(expr, vals)))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return got if np.isfinite(got) and abs(got) < 1e12 else None


def transfer(expr, question):
    """Apply a symbolic expression to a new question's numbers; None if it cannot be evaluated."""
    return transfer_nums(expr, question_numbers(question))


def sims_for(questions):
    """Char-ngram TF-IDF similarity between questions; the diagonal is NOT masked here."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    x = vec.fit_transform(list(questions))
    return (x @ x.T).toarray()


def predict(sims, i, k=1):
    """The k most similar bank rows (index i excluded), best first."""
    order = np.argsort(-sims)[: k + 1]
    return [j for j in order if j != i][:k]


def score(rows, sims, k=1):
    """(structure match, expression validity, exact match) for top-k template transfer."""
    structure = valid = em = 0
    for i, (question, expr, gold) in enumerate(rows):
        hit_struct = hit_valid = hit_em = False
        for j in predict(sims[i], i, k):
            cand = rows[j][1]
            hit_struct = hit_struct or cand == expr
            got = transfer(cand, question)
            if got is not None:
                hit_valid = True
                hit_em = hit_em or abs(got - gold) < 1e-6
        structure += hit_struct
        valid += hit_valid
        em += hit_em
    n = len(rows)
    return structure / n, valid / n, em / n


def main():
    args = parse()
    rows = load(args.src)
    sims = sims_for([r[0] for r in rows])
    print("rows %d  distinct templates %d" % (len(rows), len({r[1] for r in rows})))

    np.fill_diagonal(sims, -1.0)

    # Self-check: a bank that contains the query must find itself, or the similarity is blind.
    leak = sims_for([r[0] for r in rows])
    self_hit = sum(1 for i in range(len(rows)) if int(np.argmax(leak[i])) == i)
    print("self-leak top1 identity %d/%d" % (self_hit, len(rows)))

    # Control: permuting the templates must destroy the score, or the metric measures nothing.
    rng = np.random.default_rng(0)
    shuffled = [(q, rows[int(p)][1], g) for (q, _, g), p in zip(rows, rng.permutation(len(rows)), strict=True)]

    for k in [int(x) for x in args.topk.split(",")]:
        s, v, e = score(rows, sims, k)
        _, _, ce = score(shuffled, sims, k)
        print("k=%d  structure %.3f  valid %.3f  em %.3f   | permuted control em %.3f" % (k, s, v, e, ce))

    # Does a success ever come from a question that is not nearly the same sentence?
    near = []
    for i, (question, _, gold) in enumerate(rows):
        j = predict(sims[i], i, 1)[0]
        got = transfer(rows[j][1], question)
        near.append((float(sims[i, j]), got is not None and abs(got - gold) < 1e-6))
    sim = np.array([a for a, _ in near])
    win = np.array([b for _, b in near])
    for cut in (0.5, 0.7, 0.8, 0.9):
        m = sim >= cut
        print(
            "top1 similarity >= %.1f  n %4d  em %.3f   | below: n %4d  em %.3f"
            % (cut, m.sum(), win[m].mean() if m.any() else 0.0, (~m).sum(), win[~m].mean() if (~m).any() else 0.0)
        )

    # Majority template: what a model that collapses to one template would score.
    counts = {}
    for _, expr, _ in rows:
        counts[expr] = counts.get(expr, 0) + 1
    mode = max(counts, key=counts.get)
    hit = sum(1 for q, _, g in rows if (t := transfer(mode, q)) is not None and abs(t - g) < 1e-6)
    print("majority template %r  em %.3f" % (mode, hit / len(rows)))


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/math/gsm8k_sym.txt")
    parser.add_argument("--topk", default="1,3,5")
    return parser.parse_args()


if __name__ == "__main__":
    main()
