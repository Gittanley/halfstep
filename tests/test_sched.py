"""The scheduler's policy, repair and crash semantics. No GPU, no network, no sleeps beyond one child."""

import json
import os
import pathlib
import sys

import pytest

from tools import sched


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(sched, "STATE_DIR", tmp_path)
    monkeypatch.setattr(sched, "QUEUE", tmp_path / "queue.json")
    monkeypatch.setattr(sched, "HEARTBEAT", tmp_path / "heartbeat.json")
    monkeypatch.setattr(sched, "HALT", tmp_path / "halt")
    monkeypatch.setattr(sched, "OFFLINE", tmp_path / "offline")
    monkeypatch.setattr(sched, "PAUSED", tmp_path / "paused")
    monkeypatch.setattr(sched, "JOB_LOGS", tmp_path / "logs")
    return tmp_path


def _entry(name, cost=1.0, kind="cpu", status="queued", prio=0.0, needs_net=False, eid=1):
    return {
        "id": eid,
        "name": name,
        "kind": kind,
        "job": None,
        "raw": [sys.executable, "-c", "print(1)"],
        "cost": cost,
        "prio": prio,
        "needs_net": needs_net,
        "status": status,
        "attempts": 0,
    }


def test_atomic_roundtrip(root):
    doc = {"mode": "auto", "next_id": 2, "entries": [_entry("a")]}
    sched.save(doc)
    assert sched.load() == doc
    assert not (root / "queue.json.tmp").exists()


def test_auto_orders_shortest_first():
    doc = {"mode": "auto", "entries": [_entry("slow", 60, eid=1), _entry("quick", 2, eid=2), _entry("mid", 10, eid=3)]}
    assert [e["name"] for e in sched.rank(doc["entries"], "auto")] == ["quick", "mid", "slow"]


def test_manual_uses_prio_then_insertion_order():
    doc = {
        "mode": "manual",
        "entries": [_entry("a", 60, prio=0, eid=1), _entry("b", 1, prio=-5, eid=2), _entry("c", 1, prio=0, eid=3)],
    }
    assert [e["name"] for e in sched.rank(doc["entries"], "manual")] == ["b", "a", "c"]


def test_offline_defers_net_jobs_but_keeps_local_work():
    entries = [_entry("net", 1, needs_net=True, eid=1), _entry("local", 5, eid=2)]
    picked = sched.pick(entries, "auto", offline=True, running=[], cap={"gpu": 1, "cpu": 2})
    assert [e["name"] for e in picked] == ["local"]
    assert len(sched.pick(entries, "auto", offline=False, running=[], cap={"gpu": 1, "cpu": 2})) == 2


def test_gpu_lane_capacity_is_one():
    entries = [_entry("g1", 1, kind="gpu", eid=1), _entry("g2", 2, kind="gpu", eid=2)]
    picked = sched.pick(entries, "auto", offline=False, running=[], cap={"gpu": 1, "cpu": 2})
    assert [e["name"] for e in picked] == ["g1"]


def test_cpu_lane_capacity_is_respected():
    entries = [_entry("c%d" % i, i, eid=i) for i in (1, 2, 3)]
    picked = sched.pick(entries, "auto", offline=False, running=[], cap={"gpu": 1, "cpu": 2})
    assert len(picked) == 2


def test_reconcile_adopts_a_live_child(root):
    doc = {"mode": "auto", "next_id": 2, "entries": [_entry("alive", status="running")]}
    doc["entries"][0]["pid"] = os.getpid()
    notes = sched.reconcile(doc)
    assert doc["entries"][0]["status"] == "running"
    assert "adopted" in notes[0]


def test_reconcile_requeues_then_parks_a_dead_child(root):
    doc = {"mode": "auto", "next_id": 2, "entries": [_entry("dead", status="running")]}
    doc["entries"][0]["pid"] = 999_999
    sched.reconcile(doc)
    assert doc["entries"][0]["status"] == "queued" and doc["entries"][0]["attempts"] == 1
    for _ in range(sched.MAX_ATTEMPTS - 1):
        doc["entries"][0]["status"] = "running"
        sched.reconcile(doc)
    assert doc["entries"][0]["status"] == "parked"
    assert "3 attempts" in doc["entries"][0]["note"]


def test_alive_sees_this_process_and_not_a_bogus_pid():
    assert sched.alive(os.getpid())
    assert not sched.alive(999_999)
    assert not sched.alive(None)


def test_verdict_is_read_from_the_log(root):
    log = root / "j.log"
    log.write_text("noise\nVERDICT PASS: -0.0990 nats\nnoise\n", encoding="utf-8")
    assert sched.verdict_of(log) == "VERDICT PASS: -0.0990 nats"
    log.write_text("no verdict here\n", encoding="utf-8")
    assert sched.verdict_of(log) == ""


def test_serve_once_runs_a_queued_command_and_records_the_verdict(root):
    rc = sched.main(
        [
            "add",
            "--raw",
            "%s -c \"print('VERDICT PASS: synthetic')\"" % sys.executable,
            "--kind",
            "cpu",
            "--cost",
            "0.1",
        ]
    )
    assert rc == 0
    assert sched.main(["serve", "--once", "--poll", "0.2"]) == 0
    doc = json.loads(sched.QUEUE.read_text(encoding="utf-8"))
    entry = doc["entries"][0]
    assert entry["status"] == "done"
    assert entry["verdict"] == "VERDICT PASS: synthetic"
    assert entry["rc"] == 0


def test_split_argv_keeps_windows_paths_and_honours_quotes():
    argv = sched.split_argv(r'"C:\Program Files\Python\python.exe" -c "print(1+1)"')
    assert argv == [r"C:\Program Files\Python\python.exe", "-c", "print(1+1)"]
    assert sched.split_argv('["python", "-m", "tools.jobs", "list"]') == ["python", "-m", "tools.jobs", "list"]


def test_two_consecutive_failures_pause_the_queue(root):
    doc = {"mode": "auto", "next_id": 3, "entries": [_entry("a", eid=1), _entry("b", eid=2)]}
    for entry in doc["entries"]:
        entry["status"] = "running"
        sched.finish(doc, entry, rc=1)
    assert sched.is_paused()
    assert "2 consecutive" in sched.PAUSED.read_text(encoding="utf-8")
    sched.main(["resume"])
    assert not sched.is_paused()


def test_one_failure_does_not_pause(root):
    doc = {"mode": "auto", "next_id": 2, "entries": [_entry("a")]}
    doc["entries"][0]["status"] = "running"
    sched.finish(doc, doc["entries"][0], rc=1)
    assert not sched.is_paused()


def test_add_refuses_a_job_without_a_numeric_gate(root, monkeypatch):
    from tools import jobs

    bare = jobs.Job(
        name="bare",
        what="",
        stages=[["python", "-c", "print(1)"]],
        gate="it should be better",
        tokens_per_seed=0.0,
        rate=1.0,
    )
    monkeypatch.setitem(jobs.JOBS, "bare", bare)
    monkeypatch.setattr(sched, "JOBS", jobs.JOBS)
    assert sched.main(["add", "bare"]) == 2
    assert sched.load()["entries"] == []


def test_paused_queue_starts_nothing(root):
    raw = json.dumps([sys.executable, "-c", "print(1)"])
    sched.main(["add", "--raw", raw, "--kind", "cpu", "--cost", "0.1"])
    sched.main(["pause", "--why", "test"])
    assert sched.main(["serve", "--once", "--poll", "0.1"]) == 0
    assert sched.load()["entries"][0]["status"] == "queued"


def _raw(cmd: list[str]) -> str:
    return json.dumps(cmd)


def test_submit_refuses_a_flag_the_module_does_not_define(root):
    rc = sched.main(["add", "--raw", _raw([sys.executable, "-m", "tools.check", "--fullx"]), "--kind", "cpu"])
    assert rc == 2
    assert sched.load()["entries"] == []


def test_submit_refuses_a_module_that_does_not_import(root):
    rc = sched.main(["add", "--raw", _raw([sys.executable, "-m", "tools.nope"]), "--kind", "cpu", "--cost", "1"])
    assert rc == 2
    assert sched.load()["entries"] == []


def test_submit_refuses_a_corpus_mismatch_before_queueing(root):
    cmd = [sys.executable, "-m", "tools.check", "--train", "data/shards_full", "--val", "data/shards_wt2_valid"]
    assert sched.main(["add", "--raw", _raw(cmd), "--kind", "gpu", "--cost", "5"]) == 2
    assert sched.load()["entries"] == []


def test_estimate_is_within_a_third_of_the_measured_wall():
    # logs/a_ref2.json: 2,930 reference steps took 1,451 s per arm.
    est = sched.estimate_minutes(["--steps", "2930", "--rung", "reference"], 1)
    assert (1451 / 60.0) * 0.75 < est < (1451 / 60.0) * 1.25
    # a_ts_small.json: 3,000 small-rung steps took 1,113 s.
    est_small = sched.estimate_minutes(["--steps", "3000", "--rung", "small"], 1)
    assert (1113 / 60.0) * 0.75 < est_small < (1113 / 60.0) * 1.25
    assert sched.estimate_minutes(["--rung", "micro"], 1) is None


def test_a_raw_command_is_priced_from_measured_step_times(root):
    cmd = [sys.executable, "-m", "tools.jobs", "run", "x", "--steps", "600"]
    assert sched.main(["add", "--raw", _raw(cmd), "--kind", "cpu", "--seeds", "2"]) == 0
    assert sched.load()["entries"][0]["cost"] == pytest.approx(2.32, abs=0.15)  # 2 * 600 * 0.104 s + startup


def test_an_unpriceable_raw_command_is_refused(root):
    cmd = [sys.executable, "-m", "tools.check"]
    assert sched.main(["add", "--raw", _raw(cmd), "--kind", "cpu"]) == 2
    assert sched.load()["entries"] == []


def test_force_queues_despite_a_bad_flag(root):
    cmd = [sys.executable, "-m", "tools.check", "--fullx"]
    assert sched.main(["add", "--raw", _raw(cmd), "--kind", "cpu", "--cost", "1", "--force"]) == 0
    assert sched.load()["entries"][0]["status"] == "queued"


def test_a_failing_run_is_recorded_with_its_rc_and_log(root):
    cmd = [sys.executable, "-c", "import sys; print('VERDICT NO RESULT'); sys.exit(3)"]
    sched.main(["add", "--raw", _raw(cmd), "--kind", "cpu", "--cost", "0.1"])
    assert sched.main(["serve", "--once", "--poll", "0.2"]) == 0
    entry = sched.load()["entries"][0]
    assert entry["status"] == "failed"
    assert entry["rc"] == 3
    assert "NO RESULT" in entry["verdict"]
    assert pathlib.Path(entry["log"]).exists()


def test_a_log_name_cannot_become_an_ntfs_data_stream():
    """`cmd:python` put a job's whole log into an alternate stream on a 0-byte file called `cmd`."""
    assert ":" not in sched.log_name("cmd:python")
    assert "/" not in sched.log_name("bench/rule_screen")


def test_a_second_supervisor_refuses_to_serve(root, monkeypatch):
    """Two supervisors each keep their own procs dict: both launched id 3, and kill hit the wrong pid."""
    monkeypatch.setattr(sched, "alive", lambda _pid: True)
    monkeypatch.setattr(sched, "_beat_pid", lambda: 999)
    monkeypatch.setattr(sched, "load", lambda: {"mode": "auto", "next_id": 1, "entries": []})
    args = sched.argparse.Namespace(cpu_workers="1", poll=1, once=True, max_minutes=0)
    assert sched.cmd_serve(args) == 3


def test_concurrent_writers_never_lose_an_entry(root):
    """A shared temp name let a CLI `add` clobber the supervisor's save: id 25 was launched four times."""
    import subprocess

    target = str(root / "queue.json")
    code = (
        "import sys, pathlib; sys.path.insert(0, %r);"
        "from tools import sched;"
        "sched._atomic_write(pathlib.Path(sys.argv[1]), {'writer': int(sys.argv[2])})"
    ) % str(pathlib.Path.cwd())
    ps = [
        subprocess.Popen([sys.executable, "-c", code, target, str(n)], cwd=str(pathlib.Path.cwd())) for n in range(1, 9)
    ]
    for p in ps:
        p.wait()
    doc = json.loads(pathlib.Path(target).read_text(encoding="utf-8"))  # always a whole document
    assert doc["writer"] in range(1, 9)
    assert not list((root).glob("*.tmp"))


def test_a_cli_add_survives_a_tick_that_read_the_queue_first(root):
    """A tick that saves the document it loaded earlier used to erase a `add` that landed in between."""
    sched.save({"mode": "auto", "next_id": 2, "entries": [_entry("a", eid=1)]})
    stale = sched.load()  # the supervisor's snapshot at the top of its tick
    assert stale["entries"][0]["status"] == "queued"
    assert sched.main(["add", "--raw", 'python -c "print(2)"', "--cost", "1", "--force"]) == 0
    sched._update(1, status="parked")  # what the tick does now, instead of `save(stale)`
    doc = sched.load()
    assert [e["id"] for e in doc["entries"]] == [1, 2], doc["entries"]
    assert doc["entries"][0]["status"] == "parked"


def test_concurrent_adds_never_share_an_id(root):
    """Two plain `add`s both read `next_id`, so the second one used to overwrite the first row entirely."""
    import subprocess

    target = str(root / "queue.json")
    code = (
        "import sys, pathlib; sys.path.insert(0, %r);"
        "from tools import sched;"
        "sched.STATE_DIR = pathlib.Path(sys.argv[2]); sched.QUEUE = pathlib.Path(sys.argv[1]);"
        "sched.JOB_LOGS = sched.STATE_DIR / 'logs';"
        "sched.main(['add', '--raw', 'python -c \"print(' + sys.argv[3] + ')\"', '--cost', '1', '--force'])"
    ) % str(pathlib.Path.cwd())
    ps = [
        subprocess.Popen(
            [sys.executable, "-c", code, target, str(root), str(n)],
            cwd=str(pathlib.Path.cwd()),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for n in range(6)
    ]
    for p in ps:
        p.wait()
    doc = json.loads(pathlib.Path(target).read_text(encoding="utf-8"))
    assert sorted(e["id"] for e in doc["entries"]) == [1, 2, 3, 4, 5, 6], doc["entries"]
    assert doc["next_id"] == 7


def test_qat_quote_matches_the_measured_step_wall():
    """The quote must match the rung the repo trains. The old micro 16 ms row over-quoted QAT 5.6x."""
    from tools.sched import estimate_minutes

    # queue id 51: 60,000 micro steps with --qat acts took 104 ms/step (3,120 s for 30,000).
    qat = estimate_minutes(["python", "-m", "trainer.train", "--rung", "micro", "--steps", "60000", "--qat", "acts"], 1)
    assert qat is not None and 80.0 < qat < 130.0, qat
    # logs/train_resume.log: the shipped reference run measured 459 ms/step (8925 tok/s); the quote may run
    # high because 459 was --no-deterministic, but it may not exceed it by more than 40%.
    ref = estimate_minutes(
        ["python", "-m", "trainer.train", "--rung", "reference", "--steps", "60000", "--qat", "acts"], 1
    )
    assert ref is not None and ref < 1.4 * 60000 * 0.459 / 60.0, ref
    # a rung with no measured QAT factor is unpriceable, not guessed. `tiny` still has none; `small`
    # gained one on 2026-12-05, three --qat acts runs on file at 0.355-0.361 s/step against the
    # 0.334 s plain step in `bench/walls.py`.
    unpriced = ["python", "-m", "trainer.train", "--rung", "tiny", "--steps", "700", "--qat", "acts"]
    assert estimate_minutes(unpriced, 1) is None
    small_qat = estimate_minutes(
        ["python", "-m", "trainer.train", "--rung", "small", "--steps", "60000", "--qat", "acts"], 1
    )
    small_plain = estimate_minutes(["python", "-m", "trainer.train", "--rung", "small", "--steps", "60000"], 1)
    assert small_qat is not None and small_plain is not None
    assert 1.05 < small_qat / small_plain < 1.10, small_qat / small_plain


def test_identical_command_is_refused(root, capsys):
    """id 115 re-ran id 99: a byte-identical command is not a second experiment."""
    argv = ["add", "--raw", "python -m trainer.train --rung tiny --steps 3", "--kind", "gpu",
            "--steps", "3", "--seeds", "1", "--cost", "1", "--force"]
    assert sched.main(argv) == 0
    assert sched.main(argv) == 2
    assert "identical command already queued" in capsys.readouterr().err
    assert len(json.loads(sched.QUEUE.read_text(encoding="utf-8"))["entries"]) == 1
