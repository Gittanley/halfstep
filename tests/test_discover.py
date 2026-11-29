"""Offline checks for the discovery runner: routing, subsetting, and the error-as-data stage.

No tool is invoked here -- the point is that a table is subset in a way that keeps its structure
and that the residual of a fit becomes a table whose target is exactly y - pred.
"""

import numpy as np

from bench.adapters import Finding
from bench.discover import CAP, ROUTE, Table, _subset, column_types, plan, residual_table


def series_table(n_series: int = 12, points: int = 50) -> Table:
    rows = []
    groups = []
    for g in range(n_series):
        for k in range(points):
            rows.append([float(k + 1)])
            groups.append(g)
    X = np.asarray(rows)
    y = 4.0 + 3.0 * X[:, 0] ** -0.2 + 0.01 * np.asarray(groups)
    return Table("series", X, y, ["step"], "series", X[:, 0].copy(), np.asarray(groups))


def test_subset_series_drops_whole_series_never_points():
    t = series_table()
    small = _subset(t, 100)  # 100 rows is 2 series at 50 points each, so >= 3 are kept
    assert small.n < t.n
    assert small.groups is not None
    counts = {g: int((small.groups == g).sum()) for g in np.unique(small.groups)}
    assert set(counts.values()) == {50}, counts
    # order and y travel with the rows
    assert np.allclose(small.order, small.X[:, 0])
    assert np.allclose(small.y, 4.0 + 3.0 * small.X[:, 0] ** -0.2 + 0.01 * small.groups)


def test_subset_tabular_is_a_deterministic_stride_and_keeps_the_ends():
    t = Table("tab", np.arange(1000.0)[:, None], np.arange(1000.0), ["x"])
    small = _subset(t, 100)
    assert 90 <= small.n <= 110
    assert small.y[0] == t.y[0]  # the first row survives, so a series keeps its start
    assert small.y[0] < small.y[-1] < t.y[-1]  # a stride, not an arbitrary shuffle
    assert np.allclose(_subset(t, 100).y, small.y)


def test_column_types_separates_flags_counts_and_continuous():
    X = np.stack([np.tile([0.0, 1.0], 30), np.arange(60) % 5, np.linspace(0, 1, 60)], axis=1)
    t = Table("mixed", X, np.zeros(60), ["flag", "count", "cont"])
    kinds = [c["type"] for c in column_types(t)]
    assert kinds == ["flag", "count", "continuous"], kinds


def test_bruteforce_is_routed_first_on_a_small_feature_table():
    X = np.random.default_rng(0).random((120, 3))
    t = Table("arms", X, X[:, 0] ** 0.5, ["a", "b", "c"])
    names = plan(t, "fast", None, set())
    assert names and names[0] == "bruteforce", names


def test_residual_table_is_exactly_y_minus_pred():
    X = np.linspace(1, 100, 100)[:, None]
    y = 2.0 + np.log(X[:, 0])
    t = Table("c", X, y, ["x"])
    pred = y - 0.25 * X[:, 0] ** 0.5
    f = Finding(
        "gplearn", "c", "fit", "synthetic", 0.5, {"y": y.tolist(), "pred": pred.tolist(), "X": X.tolist(), "stride": 1}
    )
    rt = residual_table(t, f)
    assert rt is not None
    assert np.allclose(rt.y, 0.25 * X[:, 0] ** 0.5, atol=1e-5)
    assert rt.n == t.n and rt.f == t.f


def test_every_cap_names_a_routed_tool():
    stray = [n for n in CAP if n not in ROUTE]
    assert stray == [], f"CAP entries with no route: {stray}"


def test_a_table_with_mismatched_arrays_is_refused():
    """A silent X/y length mismatch is what corrupted the residual stage; it must raise instead."""
    import numpy as np
    import pytest

    from bench.adapters import Table

    with pytest.raises(ValueError, match="y has 3 rows"):
        Table("bad", np.zeros((2, 1)), np.zeros(3), ["a"])


def test_the_tool_cache_is_keyed_by_table_content(tmp_path):
    """Two different subsets of one table must not share a cached npz."""
    import numpy as np

    from bench.adapters import Table
    from bench.discover import _run_one

    seen = []
    for n in (40, 80):
        t = Table("same_name", np.arange(n, dtype=float).reshape(-1, 1),
                  np.arange(n, dtype=float), ["a"])
        f = _run_one("sympy", t, 5.0, tmp_path)
        seen.append(f.verdict)
    files = sorted(p.name for p in tmp_path.glob("same_name-*.npz"))
    assert len(files) == 2, files  # one per content stamp, not one per name
