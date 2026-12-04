import pytest

from tools.jobs import JOBS


@pytest.mark.parametrize("name", sorted(JOBS))
def test_a_job_without_an_explicit_step_count_keeps_the_bench_default(name):
    # passing "0" would run zero steps and leave the gate reading a curve that never moved
    job = JOBS[name]
    row = job.cmd(2, None, dry=False)[0]
    assert "0" not in row or "--steps" in row
    if any("{steps}" in tok for stage in job.stages for tok in stage):
        assert "--steps" not in row or row[row.index("--steps") + 1] != "0"


def test_an_explicit_step_count_is_forwarded():
    job = JOBS["t15.6a"]
    row = job.cmd(3, 50, dry=False)[0]
    assert row[row.index("--steps") + 1] == "50"


def test_the_estimate_counts_every_arm_in_one_invocation():
    job = JOBS["t15.6-ref"]
    assert job.arms == 4
    # 4 arms x 3 seeds x 8.2M tokens at 18,400 tok/s, plus the fixed startup
    assert job.minutes(3) == pytest.approx(0.3 + 4 * 3 * 8.2e6 / 18400.0 / 60.0)
    assert job.minutes(3) > 80


def test_doctor_runs_the_bench_lint_and_fails_on_a_finding(monkeypatch):
    # a stale runner is cheaper to catch here than after it burns GPU time
    from tools import bench_lint, jobs

    assert bench_lint.main(["--strict"]) == 0  # the tree is clean, so doctor must pass
    calls = []
    monkeypatch.setattr(bench_lint, "main", lambda argv: calls.append(argv) or 1)
    assert jobs.cmd_doctor() == 1
    assert calls == [["--strict"]]


_LOG = """\
grad          steps-to-target [700, 700] mean 700 mean -0.1200 | paired vs adam: mean -0.1035 sd 0.0100 se 0.0058
grad_bnd0.5s0.05 steps-to-target [560, 588] mean 574 mean -0.1800 | paired vs adam: mean -0.1607 sd 0.0110 se 0.0064
"""


def test_the_paired_gate_reads_the_arm_it_names_not_the_first_row():
    from tools import jobs

    m = jobs._parse(_LOG)
    promote, ok = jobs._paired_gate(0.05, "adam", arm="grad_bnd0.5s0.05")(m)
    assert ok and "-0.1607" in promote
    assert jobs._paired_gate(0.20, "adam", arm="grad_bnd0.5s0.05")(m)[1] is False


def test_the_paired_gate_needs_every_arm_it_is_not_pinned_to():
    from tools import jobs

    m = jobs._parse(_LOG)
    text, ok = jobs._paired_gate(0.20, "adam")(m)  # grad alone misses, so the promote must not fire
    assert not ok and "grad " in text and "-0.1035" in text


def test_the_horizon_gate_reads_the_worst_arm():
    from tools import jobs

    m = jobs._parse(_LOG)
    assert jobs._horizon_gate(0.05)(m)[1] is False  # grad still pays -0.1035, so the law is falsified
    text, ok = jobs._horizon_gate(0.05, arm="adam_bnd0.5s0.05")(m)
    assert not ok and "NO RESULT" in text  # that arm is not in this log
