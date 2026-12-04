"""Formatting and arithmetic for bench/thirdparty.py, the P12.1 harness.

The scoring path needs a checkpoint; these tests pin the two things that broke silently in this repo before:
the continuation span (which tokens are scored) and the length normalisation.
"""

from __future__ import annotations

import pytest

from bench.thirdparty import shape_sample


def test_hellaswag_joins_the_context_and_keeps_the_label():
    row = {
        "activity_label": "Roof shingling",
        "ctx_a": "A man is on a roof.",
        "ctx_b": "he",
        "endings": ["a", "b"],
        "label": "1",
    }
    ctx, options, gold = shape_sample("hellaswag", row)
    assert ctx == "Roof shingling A man is on a roof. he "
    assert options == ["a", "b"]
    assert gold == 1


def test_piqa_scores_both_solutions_with_the_goal_as_context():
    row = {"goal": "How do I boil water?", "sol1": "heat it", "sol2": "freeze it", "label": 0}
    ctx, options, gold = shape_sample("piqa", row)
    assert ctx == "How do I boil water? "
    assert options == ["heat it", "freeze it"]
    assert gold == 0


def test_arc_easy_maps_the_answer_key_to_an_index():
    row = {"question": "What is H2O?", "choices": {"label": ["A", "B"], "text": ["water", "air"]}, "answerKey": "A"}
    ctx, options, gold = shape_sample("arc_easy", row)
    assert ctx == "Question: What is H2O?\nAnswer:"
    assert options == ["water", "air"]
    assert gold == 0


def test_winogrande_replaces_the_blank_and_is_zero_indexed():
    row = {
        "sentence": "The trophy did not fit in the suitcase because _ was too big.",
        "option1": "trophy",
        "option2": "suitcase",
        "label": "1",
    }
    ctx, options, gold = shape_sample("winogrande", row)
    assert "_" not in ctx and ctx.endswith("because  was too big.")
    assert options == ["trophy", "suitcase"]
    assert gold == 0


def test_an_unknown_task_is_refused_rather_than_scored_as_something_else():
    with pytest.raises(ValueError, match="unknown task"):
        shape_sample("mmlu", {})
