"""Flags whose effect is invisible unless another flag is set must refuse, not run a wrong arm."""

import pytest

from trainer.train import _parser, _refuse_silent_flags


def args(*extra):
    return _parser().parse_args(["--rung", "micro", "--shards", "data/shards_probe", *extra])


def test_boundary_without_qat_is_refused():
    with pytest.raises(SystemExit, match="--qat"):
        _refuse_silent_flags(args("--steps", "10", "--boundary", "0.9315", "0.05"), None)


def test_qat_or_boundary_on_the_int_path_is_refused():
    """The dp4a kernels quantise themselves and bypass the QAT wrapper, so --qat changed nothing (id 20 == id 16)."""
    with pytest.raises(SystemExit, match="--int"):
        _refuse_silent_flags(args("--steps", "10", "--int", "--qat", "acts"), None)
    with pytest.raises(SystemExit, match="--int"):
        _refuse_silent_flags(args("--steps", "10", "--int", "--qat", "acts", "--boundary", "0.9315", "0.05"), None)


def test_g_ctrl_without_qat_is_refused():
    """The controller moves the boundary amplitude, which does not exist without the QAT wrapper."""
    with pytest.raises(SystemExit, match="--qat"):
        _refuse_silent_flags(args("--steps", "10", "--g-ctrl", "16"), None)
    with pytest.raises(SystemExit, match="--int"):
        _refuse_silent_flags(args("--steps", "10", "--int", "--qat", "acts", "--g-ctrl", "16"), None)


def test_resume_and_warm_start_together_are_refused():
    with pytest.raises(SystemExit, match="warm-start"):
        _refuse_silent_flags(args("--steps", "10", "--resume", "a.pt", "--warm-start", "a.pt"), None)


def test_resuming_past_the_horizon_is_refused():
    """`--resume ck.pt-090000.pt --steps 700` used to run zero steps and report success (queue ids 17/19)."""
    with pytest.raises(SystemExit, match="already at step 90000"):
        _refuse_silent_flags(args("--steps", "700", "--resume", "a.pt"), 90000)


def test_a_normal_run_passes_the_guards():
    _refuse_silent_flags(args("--steps", "700", "--resume", "a.pt", "--until", "90700"), 90000)
    _refuse_silent_flags(args("--steps", "700", "--qat", "acts", "--boundary", "0.9315", "0.05"), None)
    _refuse_silent_flags(args("--steps", "700", "--qat", "acts", "--g-ctrl", "16"), None)


def test_seq_longer_than_the_context_is_refused():
    """The position table is as long as the rung's ctx; --seq past it would train on positions the
    model never has, silently, so the flag must refuse before training starts."""
    from trainer.configs import get

    args = _parser().parse_args(
        ["--rung", "tiny", "--steps", "3", "--seq", str(get("tiny").model.ctx + 1), "--shards", "x"]
    )
    with pytest.raises(SystemExit, match="--seq"):
        _refuse_silent_flags(args, 0, get("tiny"))
