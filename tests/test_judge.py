from __future__ import annotations

from tools import judge


def test_arm_lines_are_parsed_in_launch_order(tmp_path):
    log = tmp_path / "x.log"
    log.write_text(
        "reference: 700 steps, arms base wide\n"
        "  seed 0 base      {} val 5.4821  train_last 5.3928\n"
        "  seed 0 wide      {'d': 768} val 5.5783  train_last 5.5040\n"
        "step   700  loss 1.2\n"
        "           final val  4.6402  (held-out, 8 batches)\n",
        encoding="utf-8",
    )
    assert judge.arms(log) == [("base", 5.4821), ("wide", 5.5783), ("final", 4.6402)]


def test_noisy_lines_are_skipped(tmp_path):
    log = tmp_path / "y.log"
    log.write_text("evaluating val 1.0 on 8 batches\n  seed 0 muon_batch val 4.83\n", encoding="utf-8")
    assert judge.arms(log) == [("muon_batch", 4.83)]


def test_a_queued_entry_says_so_instead_of_raising(tmp_path, capsys):
    """A queued entry has no log and no rc yet; judging it must not be an AttributeError or a KeyError."""
    import json

    from tools import judge

    q = tmp_path / "queue.json"
    q.write_text(json.dumps({"next_id": 3, "entries": [
        {"id": 2, "name": "method_screen", "status": "queued", "steps": 10, "seeds": 1}]}), encoding="utf-8")
    judge.QUEUE = q
    try:
        assert judge.main(["2"]) == 0
    finally:
        judge.QUEUE = judge.ROOT / "_sched" / "queue.json"
    assert "not started" in capsys.readouterr().out
