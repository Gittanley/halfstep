"""Read one finished queue entry and print a verdict block I can paste into MEASURED.

The judging step was manual: find the log, grep every seed, remember the control, retype the numbers. That is
where a stale or mislabelled number gets into the docs. This tool does the reading part only: it prints the
command, each seed's arm values, and the deltas against the first arm or an explicit control. Deciding what
the numbers MEAN stays with me, because a tool cannot tell a null from a win.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
QUEUE = ROOT / "_sched" / "queue.json"
VAL = re.compile(r"seed \d+ ([\w.\-]+).*?\bval\s+(-?\d+\.\d+)")


def entry(job_id: int) -> dict:
    doc = json.loads(QUEUE.read_text(encoding="utf-8"))
    for e in doc["entries"]:
        if e["id"] == job_id:
            return e
    raise SystemExit(f"no queue entry with id {job_id}")


def arms(path: pathlib.Path) -> list[tuple[str, float]]:
    """Every `name val X` line in launch order. Trainer prints `final val X (held-out...)` with no name, so
    that one is labelled `final`."""
    out: list[tuple[str, float]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "final val" in line:
            m = re.search(r"(-?\d+\.\d+)", line)
            if m:
                out.append(("final", float(m.group(1))))
            continue
        m = VAL.search(line)
        if not m:
            continue
        # every arm the trainer names is kept: an allowlist of six old names silently dropped alibi, gqa2,
        # swiglu, q8, lion_lr10 and the rest, so a four-arm job printed one row and looked finished
        out.append((m.group(1), float(m.group(2))))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="summarise a finished queue job")
    ap.add_argument("id", type=int)
    ap.add_argument("--control", default="", help="arm to compare against (default: the first)")
    args = ap.parse_args(argv)
    e = entry(args.id)
    log = ROOT / (e.get("log") or "")
    print(f"id {e['id']}  {e['name']}  {e['status']}  rc {e.get('rc')}  "
          f"{e['steps']} steps x {e['seeds']} seeds")
    print(f"why: {e.get('why', '')}")
    if e["status"] in ("queued", "paused"):
        print("not started yet -- nothing to judge")
        return 0
    if not log.is_file():
        raise SystemExit(f"log missing: {log}")
    rows = arms(log)
    if not rows:
        print("no val lines found -- read the log by hand")
        return 0
    if args.control and not any(n == args.control for n, _ in rows):
        raise SystemExit(f"--control {args.control}: no such arm in the log ({sorted({n for n, _ in rows})})")
    base = next((v for n, v in rows if n == args.control), rows[0][1])
    for name, v in rows:
        print(f"  {name:>10s} {v:8.4f}   {v - base:+.4f}" if name != "final" else f"  {'final':>10s} {v:8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
