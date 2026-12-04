"""Kill orphaned python processes: multiprocessing workers whose parent is gone, plus stray http.server.

A hard `taskkill /F` on an `arena.evolve` (or any `multiprocessing.Pool` parent) leaves its pool workers
running forever, each holding ~330 MB of private commit: six such kills read as `30 GB in System Informer`
while 5.8 GB of RAM was still free. `wmic` CSV output parsed to nothing here; PowerShell's
`Get-CimInstance Win32_Process` is what actually works, so the scan runs through it.

    python -m tools.reap            # list only
    python -m tools.reap --kill     # actually kill
"""

from __future__ import annotations

import subprocess
import sys

SCAN = (
    "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\"; $ids = $p.ProcessId; "
    "foreach ($q in $p) { "
    "$orph = ($q.CommandLine -match 'multiprocessing.spawn') -and -not ($ids -contains [int]$q.ParentProcessId); "
    "$http = ($q.CommandLine -match 'http.server') -and ($q.ProcessId -ne $PID); "
    "if ($orph -or $http) { '{0} | {1}' -f $q.ProcessId, $q.CommandLine } }"
)


def victims() -> list[tuple[str, str]]:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", SCAN],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    rows = []
    for line in out.stdout.splitlines():
        pid, _, cmd = line.partition(" | ")
        if pid.strip().isdigit():
            rows.append((pid.strip(), cmd.strip()))
    return rows


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    kill = "--kill" in args
    found = victims()
    for pid, cmd in found:
        tag = "orphaned worker" if "multiprocessing" in cmd else "http server"
        print(f"{pid:>7}  {tag}  {cmd[:90]}")
    if not found:
        print("no orphans")
        return 0
    print(f"{len(found)} candidate(s); pass --kill to stop them")
    if not kill:
        return 0
    for pid, _cmd in found:
        subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True, check=False)
    print(f"killed {len(found)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
