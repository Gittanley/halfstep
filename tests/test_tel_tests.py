import numpy as np

from bench.tel_tests import corr, paired_table


def test_a_constant_feature_reports_its_row_count_not_an_empty_test():
    r, n = corr([1.0] * 6, list(np.linspace(0, 1, 6)))
    assert n == 6 and np.isnan(r)


def test_paired_table_reports_n_for_a_constant_feature():
    runs = [{"label": "adam", "seed": s, "val": 5.0 + 0.01 * s, "diag": [{"k": 1.0}]} for s in range(3)]
    runs += [{"label": "x", "seed": s, "val": 5.0 + 0.02 * s, "diag": [{"k": 1.0}]} for s in range(3)]
    row = paired_table(runs, {("adam", s): 1.0 for s in range(3)} | {("x", s): 1.0 for s in range(3)}, "const")
    # arm level: two arms, six seed rows, and a constant feature reports no variance rather than no data
    assert row["n"] == 2 and row["rows"] == 6 and np.isnan(row["r"])
