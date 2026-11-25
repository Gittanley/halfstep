"""tests/test_enum_math.py -- the enumerator that priced T22.11.

The two claims that matter are (a) the level sets are exactly the values reachable with at most
`nodes` operators over the given numbers, and (b) the decoys are wrong answers, so an "ambiguous" row
really does contain a value the model could confuse with the right one.
"""

import math

from bench.enum_math import decoys, level_sets, reachable, run, size_of


def test_size_of_counts_operators_and_not_the_leading_sign():
    assert size_of("n1") == 0
    assert size_of("n1+(n1/2)") == 2
    assert size_of("((n1*3)+n1)*n1") == 3
    assert size_of("-n1+n2") == 1


def test_level_sets_hold_exactly_the_values_reachable_within_the_budget():
    nums = [2.0, 3.0]
    one = reachable(nums, nodes=1)
    assert 5.0 in one and 6.0 in one and 1.0 in one
    assert math.isclose(min(v for v in one if 0 < v < 1), 2.0 / 3.0, rel_tol=1e-8), (
        "values are kept to 9 significant digits, so 2/3 round-trips at 1e-8"
    )
    assert 8.0 not in one, "(2*3)+2 needs two operators"
    assert 8.0 in reachable(nums, nodes=2)
    assert 2.0 in one and 3.0 in one, "the numbers themselves are always candidates"


def test_an_over_cap_level_is_subsampled_rather_than_dropped():
    nums = [float(i) for i in range(1, 40)]
    small = level_sets(nums, nodes=2, cap=200)
    assert all(len(level) <= 200 for level in small)
    assert len(small) == 3
    assert len(reachable(nums, nodes=2)) > len(small[2])


def test_decoys_are_wrong_answers_and_skip_rows_where_bumping_changes_nothing():
    assert decoys("n1+n2", [3.0, 4.0]) == [8.0, 8.0]
    assert decoys("n1-n1", [5.0]) == []
    assert decoys("n1*n2", [2.0, 2.0]) == [6.0], "one distinct number, one decoy"


def test_the_corpus_measurement_reports_coverage_and_ambiguity():
    out = run(limit=20, nodes=2, cap=500)
    assert out["rows"] > 0
    assert 0.0 <= out["coverage"] <= 1.0
    assert 0.0 <= out["ambiguity"] <= out["coverage"] + 1e-9, "ambiguity counts hits with decoys"
    assert set(out["gold_size"]) and all(v >= 0 for v in out["gold_size"].values())
