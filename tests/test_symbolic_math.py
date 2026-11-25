"""The generator's labels must be the evaluator's answer, or a fine-tune learns a lie."""

import re

import pytest

from bench import symbolic_math as sm


def test_the_evaluator_is_plain_arithmetic_only():
    assert sm.evaluate("17 * 23 + 4") == 395
    assert sm.evaluate("-(3 - 5)") == 2
    for bad in ("__import__('os')", "x + 1", "2 ** 9999", "open('f')"):
        with pytest.raises((ValueError, SyntaxError, KeyError, TypeError)):
            sm.evaluate(bad)


def test_every_generated_label_is_re_derived_from_its_expression():
    rows = sm.records(240, seed=1)
    for r in rows:
        m = re.search(r"EXPR: (.+)", r["answer"])
        assert m, r["answer"]
        assert float(sm.evaluate(m.group(1))) == float(r["value"])
        assert r["answer"].endswith("ANSWER: " + sm._fmt(r["value"]))


def test_the_plain_format_carries_its_solution_too():
    rows = sm.records(60, seed=2, tool=False)
    for r in rows:
        assert "#### " in r["answer"]
        assert "EXPR" not in r["answer"]


def test_families_are_balanced_and_distinct():
    rows = sm.records(60, seed=3)
    seen = {r["family"] for r in rows}
    assert seen == set(sm.FAMILIES)
    assert len({r["question"] for r in rows}) > 40


def test_a_mismatched_label_is_refused(monkeypatch):
    monkeypatch.setitem(sm.FAMILIES, "add", lambda _rng: ("q", 3, "1 + 1"))
    with pytest.raises(ValueError, match="generator disagrees"):
        sm.record("add", __import__("random").Random(0))
