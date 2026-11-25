from bench.gsm8k_aug import resample, variants
from bench.gsm8k_symbolic import question_numbers, row
from bench.symbolic_math import evaluate, fill

REAL = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?",
    "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
    "48+24 = <<48+24=72>>72 clips altogether in April and May.\n#### 72",
)


def test_resampling_keeps_one_expression_and_moves_every_occurrence_of_a_number():
    q, _ = REAL
    for seed in range(20):
        new, values = resample(q, __import__("random").Random(seed), hi=999)
        assert new
        assert len(question_numbers(new)) == len(values)
        for v in values:
            assert str(int(v)) in new


def test_every_variant_recomputes_its_answer_from_the_expression():
    q, a = REAL
    rows = variants(q, a, per_row=12, seed=0)
    assert len(rows) > 3
    for r in rows:
        want = float(evaluate(fill(r["expr"], question_numbers(r["question"]))))
        assert abs(float(r["answer"]) - want) <= 1e-3 * max(1.0, abs(want))


def test_a_question_without_numbers_yields_nothing():
    assert resample("How many?", __import__("random").Random(0)) == (None, None)
    assert row("How many?", "#### 1") is None
