"""tests/test_enum_rank.py -- the ranker measurement that decides T22.11.

Two claims: the plausibility key prefers answers shaped like the question, and the retrieval ranker
puts a transferable neighbour's value first (which is the behaviour the whole measurement relies on).
"""

import numpy as np

from bench.enum_rank import _plausibility, fit_rate, geometric_recall, rank_rows
from bench.knn_math import sims_for


def test_the_plausibility_key_prefers_an_integer_in_the_questions_magnitude():
    nums = [3.0, 4.0, 20.0]
    assert _plausibility(7.0, nums) < _plausibility(7.5, nums)
    assert _plausibility(7.0, nums) < _plausibility(1e6, nums)
    assert _plausibility(-7.0, nums) > _plausibility(7.0, nums)


def _rows():
    q = "Ana has 3 pens and buys 4 more. How many pens does Ana have?"
    q2 = "Ana has 30 pens and buys 40 more. How many pens does Ana have?"
    return [
        {"question": q, "expr": "n1+n2", "answer": 7.0, "nums": [3.0, 4.0]},
        {"question": q2, "expr": "n1+n2", "answer": 70.0, "nums": [30.0, 40.0]},
    ]


def test_the_retrieval_ranker_puts_a_transferable_neighbours_value_first():
    rows = _rows()
    out = rank_rows(rows, sims_for([r["question"] for r in rows]))
    assert out["scored"] == 2
    assert out["recall"]["knn"]["1"] == 1.0, "the neighbour's sum is the gold answer for both rows"
    assert out["recall"]["random"]["1"] < 1.0, "a random order over a 3+ element set cannot be perfect"


def test_an_unreachable_gold_answer_is_not_scored_rather_than_counted_as_a_miss():
    rows = [{"question": "Ana has 3 pens.", "expr": "n1*3", "answer": 9.0, "nums": [3.0]}]
    out = rank_rows(rows, sims_for([rows[0]["question"]]))
    assert out["rows"] == 1
    assert out["scored"] == 1, "3*3 is reachable at one node, so this row must be scored"
    bad = [{"question": "Ana has 3 pens.", "expr": "n1*3", "answer": 22.0, "nums": [3.0]}]
    assert rank_rows(bad, sims_for([bad[0]["question"]]))["scored"] == 0


def test_the_random_baseline_scales_with_the_set_size():
    rows = _rows()
    out = rank_rows(rows, np.ones((2, 2)) - np.eye(2))
    assert 0.0 < out["recall"]["random"]["8"] < 1.0


def test_the_rank_law_inverts_its_own_recall():
    for r in (0.0123, 0.1341, 0.3995, 0.0):
        assert abs(geometric_recall(fit_rate(r, 32), 32) - r) < 1e-12


def test_the_rank_law_predicts_the_smaller_k_of_a_measured_curve():
    rows = _rows()
    out = rank_rows(rows, sims_for([r["question"] for r in rows]))
    law = out["law"]["knn"]
    assert law["rate"] > 0.0
    assert law["max_err"] < 0.25, "the geometric head should not be wildly off a 2-row curve"
    assert law["pred"]["1"] == law["pred"]["1"], "pred must be a number, not NaN"
