"""Run child processes without a console-window flash on Windows.

Every `subprocess.run([sys.executable, "-m", ...])` from a tool spawns a console that appears for a second
and closes. `CREATE_NO_WINDOW` suppresses it; a caller that already passes `creationflags` keeps its own
(detached children need `DETACHED_PROCESS`, which is also windowless).
"""

from __future__ import annotations

import subprocess
import sys

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def run(argv, **kw):
    kw.setdefault("creationflags", NO_WINDOW)
    return subprocess.run(argv, check=kw.pop("check", False), **kw)


def popen(argv, **kw):
    kw.setdefault("creationflags", NO_WINDOW)
    return subprocess.Popen(argv, **kw)
