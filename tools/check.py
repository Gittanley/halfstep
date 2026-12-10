"""Preflight for anyone -- human, strong agent, or an agent that has lost the thread.

Why this exists: this repo's failure modes are cheap to create and expensive to find. A wrong `--val` path
produced 46 minutes of plausible-looking identical numbers; a stale `_tmp/*_done` marker ran two GPU jobs at
once; a shell chain wrote its completion marker after argparse had already refused the command. Every one of
those is caught here, by a number rather than by an opinion.

    python -m tools.check          # fast gates, one VERDICT line (~10 s)
    python -m tools.check --full   # adds the fast test suite (~5 min); use at the end of a round only

`--full` is deliberately not the default: a round of edits ends with one full check, not one per file.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys

from tools import proc

DATA = ("data/shards_full", "data/shards_valid", "data/shards_wt2", "data/shards_wt2_valid")
ARTIFACTS = ("model_ref_codes.npz",)
QUEUE = pathlib.Path("_sched/queue.json")
PAUSED = pathlib.Path("_sched/paused")
RUNLOG = pathlib.Path("docs/RUNLOG.md")
FAST_K = "not bit_exact and not no_register_spill and not chunked_tokenisation and not reproduces_the_recorded"
NO_RESULT_ROWS = 2  # two consecutive NO RESULT rows mean the command line itself is broken

# Each entry is a way to keep going after something already went wrong. The whole point of the gate is that
# the run afterwards looks normal, so nobody re-reads the flag, the exit code or the log.
SILENT = (
    (re.compile(r"parse_known_args"), "unknown arguments are accepted silently: use parse_args"),
    (re.compile(r"\|\|\s*true\b"), "a failing command is discarded by `|| true`"),
    (re.compile(r"^\s*set\s+\+e\b", re.M), "`set +e` turns a failing stage into a passing one"),
)
SHELL_CALL = re.compile(r"^\s*(?:python3?|pytest|ruff|nvcc|git)\b")
# tests/ is excluded on purpose: pytest reports their failures, and they embed the patterns as fixtures.
SCANNED_PY = ("bench", "tools", "trainer")


def _run(argv: list[str], limit: int = 800) -> tuple[int, str]:
    try:
        out = proc.run(argv, capture_output=True, text=True, timeout=1800, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, str(exc)[:limit]
    return out.returncode, (out.stdout + out.stderr).strip()


def g_files() -> str | None:
    present = [name for name in DATA if pathlib.Path(name).exists()]
    if not present:
        return None  # a bare clone: the corpora are 10 GB and gitignored, so nothing here can be stale
    missing = [name for name in DATA if name not in present]
    if missing:
        return "missing data manifests: %s (they are gitignored; see docs/RUNBOOK.md)" % ", ".join(missing)
    return None


def g_skeleton() -> str | None:
    rc, _out = _run([sys.executable, "-m", "tools.skeleton", "--check"])
    return None if rc == 0 else "docs/SKELETON.md is stale: `python -m tools.skeleton`, once, at round end"


def g_queue() -> str | None:
    if not QUEUE.exists():
        return None
    try:
        doc = json.loads(QUEUE.read_text(encoding="utf-8"))
    except ValueError as exc:
        return "_sched/queue.json does not parse (%s): run `python -m tools.sched reconcile`" % exc
    ids = [e["id"] for e in doc.get("entries", [])]
    if len(ids) != len(set(ids)):
        return "_sched/queue.json has duplicate ids: run `python -m tools.sched reconcile`"
    running = [e for e in doc.get("entries", []) if e.get("status") == "running"]
    if len(running) > 1:
        return "%d entries claim to be running; only one may be" % len(running)
    return None


def g_paused() -> str | None:
    if not PAUSED.exists():
        return None
    reason = PAUSED.read_text(encoding="utf-8").strip().splitlines()[0]
    return "the scheduler is paused: %s -- fix it, then `python -m tools.sched resume`" % reason


def g_runlog() -> str | None:
    if not RUNLOG.exists():
        return None
    rows = [ln for ln in RUNLOG.read_text(encoding="utf-8").splitlines() if ln.startswith("| ")]
    tail = rows[-NO_RESULT_ROWS:]
    if len(tail) == NO_RESULT_ROWS and all("NO RESULT" in ln for ln in tail):
        return "the last %d runs printed NO RESULT: fix the command before paying for another one" % NO_RESULT_ROWS
    return None


def g_artifacts() -> str | None:
    empty = [n for n in ARTIFACTS if pathlib.Path(n).exists() and pathlib.Path(n).stat().st_size == 0]
    return "zero-byte artifact(s): %s" % ", ".join(empty) if empty else None


def _silent_in_python(path: pathlib.Path) -> list[str]:
    out: list[str] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for i, line in enumerate(lines):
        if re.search(r"except\s*(?:Exception|BaseException)?\s*:", line):
            body = next((ln.strip() for ln in lines[i + 1 :] if ln.strip()), "")
            if body in ("pass", "continue"):
                out.append("%s:%d swallows the error (%s)" % (path, i + 1, body))
    text = "\n".join(lines)
    for pattern, why in SILENT:
        if pattern.search(text):
            out.append("%s: %s" % (path, why))
    return out


def _silent_in_shell(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if re.search(r"^\s*set\s+-e", text, re.M):
        return []
    out = []
    for i, line in enumerate(text.splitlines()):
        if SHELL_CALL.match(line) and "||" not in line:
            out.append("%s:%d runs a command that can fail, and continues anyway" % (path, i + 1))
    return out


def g_silent() -> str | None:
    found: list[str] = []
    for top in SCANNED_PY:
        for path in sorted(pathlib.Path(top).rglob("*.py")):
            if path == pathlib.Path(__file__).relative_to(pathlib.Path.cwd()):
                continue  # this file contains the patterns as text, and would match itself
            found += _silent_in_python(path)
    for path in sorted(pathlib.Path(".").glob("*.sh")) + sorted(pathlib.Path(".").glob("*/*.sh")):
        if "_tmp" in path.parts:  # watcher chains are superseded by tools.sched; see docs/START_HERE.md
            continue
        found += _silent_in_shell(path)
    if not found:
        return None
    return "silent failure paths (a broken run that looks normal):\n" + "\n".join(found[:12])


def g_lint() -> str | None:
    rc, out = _run([sys.executable, "-m", "ruff", "check", "."])
    return None if rc == 0 else "ruff findings:\n" + out[:1500]


def g_laws() -> str | None:
    """The ledger's identities and the generated law file must both be current and pass."""
    rc, out = _run([sys.executable, "-m", "bench.law_check"])
    if rc != 0:
        return "law identities failed: " + out[-1200:]
    from bench.expr_dump import LAWS, dump  # noqa: PLC0415  (keeps the fast gate free of torch)

    want = "\n".join(dump()) + "\n"
    path = pathlib.Path("docs/LAWS.sexpr")
    if not path.exists() or path.read_text(encoding="utf-8") != want:
        return "docs/LAWS.sexpr is stale: run `python -m bench.expr_dump` (%d laws)" % len(LAWS)
    return None


def g_tests() -> str | None:
    rc, out = _run([sys.executable, "-m", "pytest", "tests", "-q", "-k", FAST_K])
    if rc == 0:
        return None
    summary = [ln for ln in out.splitlines() if re.search(r"\d+ (passed|failed)", ln)]
    return "fast suite failed: %s" % (summary[-1] if summary else out[-600:])


GATES = [
    ("files", g_files),
    ("silent", g_silent),
    ("queue", g_queue),
    ("paused", g_paused),
    ("runlog", g_runlog),
    ("artifacts", g_artifacts),
    ("lint", g_lint),
    ("laws", g_laws),
]


def g_formulas() -> str | None:
    """`bench/checker.py`: every arithmetic FORMAT row recomputed from the checkpoint (20 s)."""
    r = proc.run([sys.executable, "-m", "bench.checker"], capture_output=True, text=True)
    if r.returncode:
        return "bench/checker.py says a formula has drifted:\n" + r.stdout[-1500:]
    return None


# Round-end only: regeneration and the full suite cost minutes, so they run once per round, not per edit.
END_GATES = [("skeleton", g_skeleton), ("formulas", g_formulas), ("tests", g_tests)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="preflight gates, one VERDICT line")
    ap.add_argument(
        "--full", action="store_true", help="also run the formula bench and fast suite (~5 min; round end only)"
    )
    args = ap.parse_args(argv)
    gates = GATES + (END_GATES if args.full else [])
    failed = []
    for name, gate in gates:
        problem = gate()
        print("%-9s %s" % (name, "ok" if problem is None else "FAIL"))
        if problem:
            failed.append(name)
            print("          " + problem.replace("\n", "\n          "))
    if failed:
        print("\nVERDICT FAIL: %d of %d gates (%s)" % (len(failed), len(gates), ", ".join(failed)))
        print("do not start GPU work until these pass; docs/RUNBOOK.md has the loop behind each gate.")
        return 1
    print("\nVERDICT PASS: %d gates, 0 failed" % len(gates))
    return 0


if __name__ == "__main__":
    sys.exit(main())
