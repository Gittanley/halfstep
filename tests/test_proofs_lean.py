"""The Lean 4 statements must keep checking. Skips when elan is not installed, like the node and zig tests."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

LEAN = Path(os.path.expanduser("~")) / ".elan" / "bin" / ("lean.exe" if os.name == "nt" else "lean")


@pytest.mark.skipif(not LEAN.exists(), reason="lean toolchain not installed")
def test_arithmetic_lemmas_check():
    r = subprocess.run([str(LEAN), "proofs/Arithmetic.lean"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, "lean rejected proofs/Arithmetic.lean:\n" + (r.stdout + r.stderr)[:2000]
    assert not r.stdout.strip(), "lean reported:\n" + r.stdout[:2000]
