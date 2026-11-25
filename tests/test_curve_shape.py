import numpy as np

from bench.curve_shape import paired_delta, prefix_pred, table


def _curve(a=5.0, b=20.0, p=0.3, n=700):
    t = np.arange(1, n + 1, dtype=float)
    return (a + b * t**-p).tolist()


def test_prefix_pred_recovers_an_exact_power_curve():
    c = _curve()
    assert abs(prefix_pred(c, 200, len(c)) - c[-1]) < 0.02


def test_table_reports_the_persistence_baseline_too():
    rows = [{"file": "f", "label": "x", "curve": _curve()} for _ in range(3)]
    t = table(rows, cuts=(100,))
    assert t[0]["n"] == 3
    assert t[0]["law_mae"] < t[0]["persist_mae"]


def test_paired_delta_is_zero_when_the_arm_equals_its_control():
    rows = [{"file": "f", "label": "adam", "curve": _curve()}, {"file": "f", "label": "same", "curve": _curve()}]
    assert abs(paired_delta(rows, 100)["paired_mae"]) < 1e-9
