"""The generator's own guard rails: exact labels, copy-able numbers, no broken plurals."""

import json
import re

from bench.gsm8k import gold
from bench.gsm8k_gen import FAMILIES, _plural, from_real, record, records
from bench.symbolic_math import evaluate


def test_every_label_is_rederived_and_positive():
    rows = records(800, seed=3)
    for r in rows:
        assert float(evaluate(r["expr"])) == float(r["value"])
        assert float(r["value"]).is_integer()
        assert r["value"] > 0


def test_every_number_in_the_expression_appears_in_the_question():
    """The decoder has to copy the operands, so an operand it cannot see is a broken record."""
    for r in records(800, seed=11):
        for n in re.findall(r"\d+", r["expr"]):
            if r["family"] == "half_and_more" and n == "2" and "half" in r["question"]:
                continue  # "half" is the operator, not an operand the decoder must copy
            assert n in r["question"], (n, r["question"])


def test_the_answer_block_keeps_the_tool_grammar():
    for r in records(200, seed=4):
        assert r["answer"].endswith("ANSWER: %d" % r["value"])
        assert "\nEXPR: " in r["answer"]
        assert "EXPR:" in r["answer"].split("\n")[-2]


def test_generation_is_deterministic_in_the_seed():
    a = [r["answer"] for r in records(50, seed=7)]
    assert a == [r["answer"] for r in records(50, seed=7)]
    assert a != [r["answer"] for r in records(50, seed=8)]


def test_eight_families_and_only_eight_shapes():
    rows = records(80, seed=0)
    assert len({r["family"] for r in rows}) == len(FAMILIES) == 8


def test_plurals_are_spelled_and_not_concatenated():
    assert _plural("box") == "boxes"
    assert _plural("shelf") == "shelves"
    assert _plural("crate") == "crates"
    for r in records(400, seed=2):
        assert "boxs" not in r["question"]
        assert " shelfs" not in r["question"]


def test_the_held_out_file_parses_as_gsm8k():
    body = "\n".join(
        json.dumps({"question": r["question"], "answer": "#### %d" % r["value"]}) for r in records(5, seed=6)
    )
    for line in body.splitlines():
        row = json.loads(line)
        assert isinstance(gold(row["answer"]), float)
        assert record("three_days", __import__("random").Random(0))["family"] == "three_days"
def test_real_rows_keep_the_tool_grammar(tmp_path):
    """from_real rewrites <<a+b=c>>c into the calculator grammar and drops rows it cannot verify."""
    src = tmp_path / "train.jsonl"
    rows = [
        {
            "question": "Natalia sold 48 clips in April and half as many in May. How many altogether?",
            "answer": "She sold 48/2=<<48/2=24>>24 in May.\nAltogether 48+24=<<48+24=72>>72.\n#### 72",
        },
        {"question": "Broken row.", "answer": "No annotation here.\n#### 5"},
    ]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = from_real(str(src))
    assert len(out) == 1
    assert out[0]["expr"] == "48+24"
    assert out[0]["answer"].endswith("EXPR: 48+24\nANSWER: 72")
    assert "<<48/2=24>>24" not in out[0]["answer"]
    assert "She sold 48/2=24 in May." in out[0]["answer"]
