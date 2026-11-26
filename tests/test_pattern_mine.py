"""Offline checks for the structure finders: each one must find a rule that is planted, and each statistic
must be computed the way the write-up claims."""

import numpy as np

from bench.pattern_mine import _nearest, apriori_rules, curve_feats, perm_p, transactions, zcurve


def test_curve_features_describe_level_and_shape_not_the_tail():
    flat = np.full(200, 3.0)
    falling = np.linspace(6.0, 1.0, 200)
    a, b = curve_feats(flat), curve_feats(falling)
    assert a[0] == a[3] and a[4] == 0.0  # a flat curve has no shape
    assert b[3] < b[0] and b[4] < -3.5  # a falling curve is lower at the end (5 -> 1 over 200 steps)


def test_z_normalising_removes_the_level_that_identifies_an_arm():
    low = np.full(200, 1.0) + 0.01 * np.arange(200)
    high = low + 2.0
    assert np.allclose(zcurve(low), zcurve(high))  # a pure level shift is invisible after z


def test_nearest_returns_the_other_point_except_the_identity():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [9.0, 9.0]])
    assert _nearest(X, ["a", "b", "c"], 1) == "a"
    assert _nearest(X, ["a", "b", "c"], 0) == "b"


def test_perm_p_is_one_when_the_statistic_is_typical():
    null = np.arange(100, dtype=float)
    assert perm_p(50.0, null) > 0.3
    assert perm_p(1000.0, null) < 0.02


def test_apriori_finds_a_planted_antecedent():
    rows = []
    for i in range(12):
        win = i < 6
        items = {"knob=x" if win else "knob=y", "diag=hi" if win else "diag=lo", "win" if win else "nowin"}
        if not win and i % 2 == 0:
            items.add("diag=hi")
        rows.append(items)
    rules, _ = apriori_rules(rows, min_support=0.2)
    found = [r for r in rules if r["ante"] == ["knob=x"] and r["confidence"] == 1.0]
    assert found and found[0]["lift"] > 1.5


def test_transactions_mark_the_win_side_with_the_control_convention():
    runs, eff = [], {}
    for i, lab in enumerate(["adam", "grad_bnd", "aug"]):
        diag = [{"x_hi": float(i), "near": 0.3, "zero": 0.3, "flip": 0.1, "p_ent": 0.2, "dw_spread": 0.1}]
        runs.append({"label": lab, "diag": diag})
        eff[lab] = 0.0 if lab == "adam" else -0.2
    rows = transactions(runs, eff)
    assert any("win" in r for r in rows) and any("nowin" in r for r in rows)
    assert all("win" in r or "nowin" in r for r in rows)
