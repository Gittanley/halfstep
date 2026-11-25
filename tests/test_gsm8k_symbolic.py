from bench.gsm8k import tool_value
from bench.gsm8k_symbolic import corpus_text, fill, question_numbers, row

Q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many in May. How many altogether?"
A = "Natalia sold 48/2=<<48/2=24>>24 clips in May.\nNatalia sold 48+24=<<48+24=72>>72 clips altogether.\n#### 72"


def test_a_two_step_problem_distils_to_one_symbolic_expression():
    got = row(Q, A)
    assert got is not None
    assert got["expr"] == "n1+(n1/2)"
    assert got["answer"] == "72"
    assert "Q: " in corpus_text([got]) and "EXPR: n1+(n1/2)" in corpus_text([got])


def test_a_row_that_cannot_be_verified_is_dropped():
    assert row("Tom has 3 apples.", "He eats one.\n#### 2") is None
    assert row(Q, "Natalia sold all of them.\n#### 96") is None
    assert row("No numbers here.", "#### 1") is None


def test_question_numbers_are_ordered_and_deduplicated():
    assert question_numbers("A $12 toy for 50 minutes, and 12 again, plus 3.5") == [12.0, 50.0, 3.5]


def test_symbols_read_the_questions_own_numbers():
    assert fill("n1+(n1/2)", [48.0, 24.0]) == "48.0+(48.0/2)"
    assert tool_value("EXPR: n1+(n1/2)", "She sold clips to 48 friends in April") == 72.0
    assert tool_value("EXPR: n4+1", "only two numbers 3 and 4") is None
