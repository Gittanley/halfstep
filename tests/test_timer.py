"""Tests for tools/timer.py: the ratio must be honest, and one task at a time."""

from __future__ import annotations

import datetime as dt
import json
import sys

import pytest

import tools.timer as timer


@pytest.fixture()
def store(tmp_path, monkeypatch):
    open_path = tmp_path / "timer_open.json"
    history = tmp_path / "logs" / "timer.jsonl"
    monkeypatch.setattr(timer, "OPEN", open_path)
    monkeypatch.setattr(timer, "HISTORY", history)
    return open_path, history


def test_start_stop_records_the_ratio(store):
    assert timer.start("thing", "coding", 10.0) == 0
    doc = json.loads(store[0].read_text(encoding="utf-8"))
    assert doc["task"] == "thing" and doc["est_min"] == 10.0
    # pretend it began 25 minutes ago
    doc["t_start"] = (dt.datetime.now() - dt.timedelta(minutes=25)).isoformat(timespec="seconds")
    store[0].write_text(json.dumps(doc), encoding="utf-8")
    assert timer.stop("done") == 0
    rows = timer.read_history()
    assert len(rows) == 1
    assert 24.5 <= rows[0]["actual_min"] <= 25.5
    assert timer.factor("coding") == pytest.approx(2.5, abs=0.06)
    assert not store[0].exists()


def test_two_open_timers_are_refused(store):
    assert timer.start("a", "coding", 5.0) == 0
    assert timer.start("b", "coding", 5.0) == 3
    assert json.loads(store[0].read_text(encoding="utf-8"))["task"] == "a"


def test_stop_without_start_is_refused(store):
    assert timer.stop("") == 3


def test_factor_is_the_median_and_ignores_other_kinds(store, capsys):
    for est, actual, kind in ((10, 20, "coding"), (10, 10, "coding"), (10, 12, "coding"), (10, 100, "docs")):
        row = {
            "task": "t",
            "kind": kind,
            "est_min": est,
            "t_start": "2026-01-01T00:00:00",
            "t_end": "2026-01-01T00:10:00",
            "actual_min": actual,
            "note": "",
        }
        timer.HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with timer.HISTORY.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
    assert timer.factor("coding") == pytest.approx(1.2)
    assert timer.factor("docs") == pytest.approx(10.0)
    assert timer.report(2) == 0
    out = capsys.readouterr().out
    assert "overall median" in out and "1.20x" in out


def test_start_prints_the_calibration_when_history_exists(store, capsys):
    timer.HISTORY.parent.mkdir(parents=True, exist_ok=True)
    timer.HISTORY.write_text(
        json.dumps({"task": "x", "kind": "coding", "est_min": 10, "actual_min": 30, "t_start": "", "t_end": ""}) + "\n",
        encoding="utf-8",
    )
    assert timer.start("new", "coding", 10.0) == 0
    assert "3.00x the estimate" in capsys.readouterr().out


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
