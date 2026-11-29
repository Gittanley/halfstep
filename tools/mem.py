"""Memory guards for CPU-tuned arms on a 16 GB machine.

Two arms in one afternoon blew the commit limit and took the box to swapping: a float64 logit cache sized at
4.3 GB (bench/logit_bias.py, 8192 vocabulary floats per position) and a fitter holding dense float32 copies of
every tensor (bench/patch_delta.py, 3.4 GB). Neither was wrong arithmetic; both were unpriced RAM.

Rule this module enforces: a job states the RAM it is about to take, and the tool refuses before allocating it
rather than letting Windows swap. `check()` is a trust boundary - it raises `SystemExit` with the numbers, so a
scheduler log carries the reason instead of a mystery OOM.
"""

from __future__ import annotations

import ctypes

MIB = 2.0**20


def _statv():
    """Commit charge from the Windows performance API (psutil is not a dependency of this repo)."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        raise OSError("GlobalMemoryStatusEx failed")
    return st


def commit_mib():
    """Total system commit charge and its limit, in MiB - the number that decides whether the box swaps."""
    st = _statv()
    return (st.ullTotalPageFile - st.ullAvailPageFile) / MIB, st.ullTotalPageFile / MIB


def available_mib():
    """Committed memory still available before the limit, in MiB."""
    used, limit = commit_mib()
    return limit - used


def check(need_mib, what=""):
    """Refuse to start work that would take the commit charge past its limit."""
    free = available_mib()
    if need_mib > free:
        raise SystemExit(
            "refused: %s needs about %.0f MiB but only %.0f MiB of commit is available (used %.0f of %.0f MiB); "
            "wait for the running arms or lower --batches" % (what or "this arm", need_mib, free, *commit_mib())
        )
    return free


def report():
    """One line for a log: what this machine is currently committing."""
    used, limit = commit_mib()
    return "commit %.0f / %.0f MiB (%.0f free)" % (used, limit, limit - used)
