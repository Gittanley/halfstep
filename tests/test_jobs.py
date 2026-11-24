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
