"""T22.1 guards: the extractor must see a correct answer, and the sampler must be reproducible."""

import torch

from bench import gsm8k
from trainer.configs import get
from trainer.model import TinyLM


def test_gold_reads_the_number_after_the_hash_marks():
    assert gsm8k.gold("she adds them.\n#### 1,280") == 1280.0
    assert gsm8k.gold("#### -3.5") == -3.5
    assert gsm8k.gold("no answer here") is None


def test_extract_prefers_after_the_hash_marks_then_the_last_number():
    assert gsm8k.extract("so 3 + 5 = 8\n#### 8") == 8.0
    assert gsm8k.extract("I think 12 and then 7") == 7.0
    assert gsm8k.extract("nothing numeric") is None


def test_correct_is_numeric_not_string_equal():
    assert gsm8k.correct(1280.0, 1280.0)
    assert gsm8k.correct(1.0004, 1.0)
    assert not gsm8k.correct(None, 1.0)
    assert not gsm8k.correct(2.0, 1.0)


def test_the_self_test_sees_a_correct_answer_and_rejects_a_wrong_one():
    assert gsm8k.self_test() == (1.0, 0.0)


def test_sampling_is_exact_at_zero_temperature_and_the_cache_matches_plain():
    model = TinyLM(get("tiny").model).eval()
    idx = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        a = gsm8k.sample(model, idx, 5)
        b = gsm8k.sample(model, idx, 5)
        plain = idx
        for _ in range(5):
            plain = torch.cat([plain, model(plain)[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(a, b)
    assert torch.equal(a, plain)


def test_the_tool_reads_the_models_own_expression_and_not_its_arithmetic():
    # the micro arithmetic arm emits the right EXPR and the wrong ANSWER 80/80; the calculator must fix
    # exactly that number and nothing else
    assert gsm8k.tool_value("EXPR: 569 + 208 ANSWER: 788") == 777.0
    assert gsm8k.tool_value("EXPR: 48 * 2 ANSWER: 86") == 96.0
    assert gsm8k.tool_value("EXPR: 725 - 35") == 690.0


def test_the_tool_declines_rather_than_guessing():
    assert gsm8k.tool_value("no expression here") is None
    assert gsm8k.tool_value("EXPR: __import__('os')") is None      # the evaluator is whitelisted
    assert gsm8k.tool_value("EXPR: 7 / 0") is None
