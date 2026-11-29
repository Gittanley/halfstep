"""The RAM guard exists because two arms took this 16 GB box to 30 GB of commit, so its numbers must be sane
and its refusal must fire before anything is allocated."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from tools.mem import available_mib, commit_mib, report


def test_commit_numbers_are_plausible_and_consistent():
    used, limit = commit_mib()
    assert limit > 1000.0
    assert 0.0 < used <= limit
    assert 0.0 < available_mib() <= limit
    assert "commit" in report()


def test_a_request_larger_than_the_limit_is_refused():
    from tools.mem import check

    _used, limit = commit_mib()
    with pytest.raises(SystemExit, match="refused"):
        check(limit * 10.0, "an absurd arm")
    assert check(1.0) > 0.0
