import torch  # noqa: F401  (keeps the test module importable on a GPU-less box the same way as the rest)

from bench.enum_real import nodes, reach, rows


def test_rows_reads_the_symbolic_corpus_layout(tmp_path):
    p = tmp_path / "sym.txt"
    p.write_text(
        "Q: A box holds 12 pens and 4 boxes. How many pens?\n"
        "A: EXPR: n1*n2\nANSWER: 48\n\n"
        "Q: broken row without an expression\nANSWER: 3\n",
        encoding="utf-8",
    )
    got = rows(p)
    assert got == [("A box holds 12 pens and 4 boxes. How many pens?", "n1*n2", 48.0)]


def test_nodes_counts_operators_and_leaves():
    assert nodes("n1") == 1
    assert nodes("n1+n1") == 3
    assert nodes("(n1/60)*n2") == 5
    assert nodes("n1-(n1/2)-(n2*2)-n2") == 11  # 5 leaves (one is the literal 2) + 5 operators


def test_reach_finds_a_two_operation_value_and_grows():
    levels = reach([3.0, 5.0], 2)
    assert 8.0 in levels[1]  # 3 + 5
    assert 15.0 in levels[1]  # 3 * 5
    assert 0.6 in levels[1]  # 3 / 5
    assert 1.6 in levels[2]  # 8 / 5 needs 8 to exist first
    assert len(levels[0]) == 2
    assert len(levels[2]) > len(levels[1]) > len(levels[0])
