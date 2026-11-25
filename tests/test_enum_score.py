"""Tests for the candidate scorer: rendering style, the scored span, and a pooled miss."""

import numpy as np
import torch

from bench.enum_score import rank_one, sequences, trees


class StubSp:
    """One id per character, so the prompt/continuation boundary is checkable by eye."""

    def EncodeAsIds(self, text: str) -> list[int]:
        return [ord(c) % 60 for c in text]


class FlatModel:
    """Zero logits: every candidate ties, which is enough to exercise the miss path."""

    def __call__(self, x):
        return torch.zeros(*x.shape, 64)


def test_trees_render_the_corpus_style_and_never_parenthesise_the_whole_expression():
    t = trees([48, 24])
    assert t[72.0] == ("n1+n2", True)
    assert t[24.0][0] == "n2"
    # a compound operand is parenthesised, which is how `data/math/gsm8k_sym.txt` writes a target
    nested = trees([2, 3])[10.0][0]
    assert nested in ("n1*(n1+n2)", "n2*(n1+n2)", "(n1+n2)*n1", "(n1+n2)*n2")


def test_the_scored_span_begins_where_the_prompt_ends():
    sp = StubSp()
    ids, starts = sequences(sp, "How many?", ["n1+n2"])
    prompt = sp.EncodeAsIds("Q: How many?\nA: ")
    assert starts == [len(prompt)]
    assert len(ids[0]) > starts[0]


def test_a_gold_outside_the_pooled_head_is_a_miss_not_a_crash():
    row = {"question": "How many?", "expr": "n1+n2", "answer": 7.0, "nums": [3, 4], "_i": 0}
    res, ex = rank_one(FlatModel(), StubSp(), row, [row], np.array([1.0]), "cpu", pool=1)
    assert res == {"pool_miss": 1}
    assert ex == {}
