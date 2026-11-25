import numpy as np

from bench.kill_gate import arm_groups, frontier


def test_a_clear_win_is_kept_at_every_gate():
    gs = [{"file": "f", "label": "a", "delta": [-0.30, -0.31, -0.29], "full": -0.34},
          {"file": "f", "label": "b", "delta": [0.30, 0.31, 0.29], "full": 0.30}]
    rows = frontier(gs, gates=(0.05,), ms=(0.0, 1.0, 2.0, 3.0))
    assert all(r["lost"] == 0 for r in rows)
    assert all(r["kept_bad"] == 0 for r in rows)


def test_a_noisy_arm_flips_from_kept_to_killed_as_the_gate_tightens():
    # delta spread 0.02 over 3 seeds => se ~0.012; a mean of -0.01 needs m >= 0.85 to be killed
    gs = [{"file": "f", "label": "a", "delta": [-0.03, -0.01, 0.01], "full": 0.02}]
    rows = {r["m"]: r for r in frontier(gs, gates=(0.05,), ms=(0.0, 1.0, 3.0))}
    assert rows[0.0]["kept_bad"] == 1
    assert rows[1.0]["kept_bad"] == 0
    assert rows[3.0]["spent"] < rows[0.0]["spent"]


def test_frontier_is_monotone_in_m():
    gs = [{"file": "f", "label": f"a{i}", "delta": [-0.05 + 0.02 * i] * 3, "full": -0.05 + 0.02 * i}
          for i in range(6)]
    rows = frontier(gs, gates=(0.05,), ms=(0.0, 1.0, 2.0, 3.0))
    kept = [r["kept_bad"] for r in rows]
    spent = [r["spent"] for r in rows]
    assert kept == sorted(kept, reverse=True)
    assert spent == sorted(spent)


def test_arm_groups_needs_two_seeds_to_report_a_spread():
    gs = arm_groups()
    assert gs and all(len(g["delta"]) >= 1 for g in gs)
    assert any(len(g["delta"]) > 1 for g in gs)
    assert all(np.isfinite(g["full"]) for g in gs)
