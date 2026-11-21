"""The generated orientation files must not rot.

docs/SKELETON.md and docs/INDEX.md are what an agent reads instead of the whole repo, so a stale
skeleton is worse than none: it points at line numbers that moved. This test fails when either file
does not match what `tools.skeleton` would write today.
"""
from tools import skeleton


def test_generated_orientation_files_are_current():
    assert skeleton.main(["--check"]) == 0, "run: python -m tools.skeleton"
