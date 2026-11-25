"""Offline tests for the live proposer loop: labels, grid, and the parse round trip.

Nothing here trains or spawns a subprocess; the loop's GPU side is exercised by
`python -m bench.proposer_loop --live N` and recorded in logs/proposer_live.json.
"""

import numpy as np

from bench.advisor import load, parse
from bench.proposer_loop import KEEP_GATE, K, early_pred, grid, label_of


def test_label_of_names_every_measured_level():
    # a=0 is the plain rule; c only appears when it leaves the 0.1119 default
    assert label_of((0.0, 0.0, 0.0, 0.1119, 1.0, 0.0)) == "adam"
    assert label_of((1.0, 0.0, 0.0, 0.1119, 1.0, 0.0)) == "grad"
    assert label_of((1.0, 0.5, 0.05, 0.1119, 1.0, 0.0)) == "grad_bnd0.5s0.05"
    assert label_of((1.0, 0.5, 0.05, 1.2, 1.0, 0.0)) == "grad_bnd0.5s0.05_c1.2"
    assert label_of((0.0, 1.0, 0.1, 0.1119, 1.0, 0.0)) == "adam_bnd1s0.1"


def test_grid_proposes_only_unmeasured_recombinations():
    rows = load()
    measured = set()
    from bench.proposer_loop import key

    measured = {key(r) for r in rows}
    g = grid(rows)
    assert g, "the level cross-product is exhausted (unexpected at this database size)"
    assert not (set(g) & measured)


def test_live_label_parses_back_to_its_key():
    # run_arm overrides rule_screen's label with label_of(k); parse must return k
    k = (1.0, 0.5, 0.05, 1.2, 1.0, 0.0)
    run = {
        "label": label_of(k),
        "seed": 0,
        "val": 5.4,
        "curve": [9.0 - 0.005 * i for i in range(200)],
        "sec": 1.0,
    }
    p = parse(run, "proposer_live", {})
    from bench.proposer_loop import key

    assert key(p) == k


def test_early_pred_separates_a_bad_arm_from_control():
    # a synthetic control descending to 5.2 and an arm descending to 5.5: the delta must be positive
    n = 700
    ctrl = list(np.linspace(9.0, 5.2, n))
    bad = list(np.linspace(9.0, 5.5, n))
    train_runs = [
        {"curve": ctrl, "target": 5.2},
        {"curve": bad, "target": 5.5},
    ]
    pred_c, pred_ctrl = early_pred(train_runs, bad[:K], ctrl)
    assert pred_c > pred_ctrl + KEEP_GATE


def test_keep_threshold_never_exceeds_the_cap_and_scales_with_the_spread():
    """A1: the gate must stay at KEEP_GATE when the paired se is small, and never reach 0.17."""
    from bench.proposer_loop import KEEP_CAP, KEEP_GATE, keep_threshold

    assert keep_threshold([-0.3]) == KEEP_GATE
    assert keep_threshold([-0.3, -0.31]) == KEEP_GATE
    assert keep_threshold([-0.3, 0.1, -0.7]) == KEEP_CAP
    spreads = [keep_threshold([-0.3, -0.1, -0.5])]
    assert KEEP_GATE < spreads[0] <= KEEP_CAP
