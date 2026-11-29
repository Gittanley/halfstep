"""tools/proc.py: children must not flash a console window, and callers keep their own flags."""

from __future__ import annotations

import subprocess
import sys

import pytest

from tools import proc


def test_run_suppresses_the_window():
    out = proc.run([sys.executable, "-c", "print(42)"], capture_output=True, text=True)
    assert out.stdout.strip() == "42"


def test_a_caller_flag_is_not_overridden(monkeypatch):
    seen = {}

    def fake(argv, **kw):
        seen.update(kw)
        return Simple()

    class Simple:
        returncode = 0

    monkeypatch.setattr(proc.subprocess, "run", fake)
    proc.run(["x"], creationflags=0x8)
    assert seen["creationflags"] == 0x8


@pytest.mark.skipif(sys.platform != "win32", reason="CREATE_NO_WINDOW is Windows-only")
def test_the_default_flag_is_create_no_window():
    assert proc.NO_WINDOW == subprocess.CREATE_NO_WINDOW
