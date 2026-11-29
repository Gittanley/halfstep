"""The preflight must catch the failures it claims to catch -- checked on synthetic files, not on hope."""

from __future__ import annotations

import os

import pytest

from bench import data_guard
from tools import check


def test_guard_blocks_tinystories_train_against_wikitext_val():
    with pytest.raises(SystemExit) as err:
        data_guard.guard("data/shards_full", "data/shards_wt2_valid")
    assert "STOP" in str(err.value)


def test_guard_allows_the_paired_sets_and_the_transfer_escape():
    data_guard.guard("data/shards_full", "data/shards_valid")
    os.environ[data_guard.ALLOW_ENV] = "1"
    try:
        data_guard.guard("data/shards_full", "data/shards_wt2_valid")
    finally:
        del os.environ[data_guard.ALLOW_ENV]


def test_guard_is_silent_when_a_manifest_is_missing(tmp_path):
    data_guard.guard(str(tmp_path), "data/shards_valid")  # no manifest -> unknown -> stay out of the way


def test_check_argv_reads_the_last_flag_and_ignores_unpaired_ones():
    with pytest.raises(SystemExit):
        data_guard.check_argv(["-m", "x", "--train", "data/shards_wt2", "--val", "data/shards_full"])
    data_guard.check_argv(["-m", "x", "--val", "data/shards_valid"])  # no train dir: nothing to compare


def test_swallowed_exception_is_reported(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("try:\n    f()\nexcept Exception:\n    pass\n", encoding="utf-8")
    assert check._silent_in_python(bad)


def test_unknown_flags_and_discarded_errors_are_reported(tmp_path):
    bad = tmp_path / "bad2.py"
    bad.write_text("a, b = p.parse_known_args()\nrun() || true\n", encoding="utf-8")
    found = " ".join(check._silent_in_python(bad))
    assert "parse_args" in found and "|| true" in found


def test_a_shell_script_that_continues_after_a_failure_is_reported(tmp_path):
    bad = tmp_path / "chain.sh"
    bad.write_text("python -m bench.rule_screen --rules grad\ntouch done\n", encoding="utf-8")
    assert check._silent_in_shell(bad)
    good = tmp_path / "good.sh"
    good.write_text("#!/bin/sh\nset -e\npython -m bench.rule_screen --rules grad\n", encoding="utf-8")
    assert not check._silent_in_shell(good)
