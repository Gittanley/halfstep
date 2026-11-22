"""One GPU job per machine.

Two trainers on the 4 GB card slow each other 2-3x and the numbers still look plausible, so a second
training run must fail loudly instead of quietly halving both rates. The lock is an OS file lock, not a
pid file, because the kernel drops it when the process dies; a stale pid file after a crash would block
every later run until someone deleted it by hand.
"""

import os
import sys
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / ".gpu.lock"
_HELD = []


def hold():
    """Take the machine's GPU lock. The handle is kept in this module so the caller need not hold it.

    Raises SystemExit when another live process owns the lock.
    """
    f = open(LOCK, "a+", encoding="utf-8")  # noqa: SIM115 - the handle lives as long as the process
    try:
        if sys.platform == "win32":
            import msvcrt  # noqa: PLC0415 - per platform lock call

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl  # noqa: PLC0415

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit(
            "another GPU job holds %s; check 'nvidia-smi' and let it finish" % LOCK.name
        ) from None
    f.seek(0)
    f.truncate()
    f.write(str(os.getpid()))
    f.flush()
    _HELD.append(f)
    return f
