"""Start a long CPU command detached from this shell, log to logs/<name>.log.

Windows-only helper: the child gets DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP so it survives the
shell that launched it, and its pid is printed so `tools/reap.py` can find it later.
"""

import subprocess
import sys
from pathlib import Path

NO_WINDOW = 0x08000000


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: python -m tools.spawn NAME -- cmd...")
        return 2
    name, cmd = argv[0], argv[2:] if argv[1] == "--" else argv[1:]
    log = Path("logs") / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as fh:
        p = subprocess.Popen(
            cmd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=0x00000008 | 0x00000200 | NO_WINDOW,  # detached, new group, no window
        )
    print(f"started pid {p.pid}, log {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
