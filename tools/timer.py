"""Calibrate the agent's own estimates: every task gets a start, a stop, and a ratio.

The price model in `tools/sched.py` covers GPU minutes. It does not cover the other half of a round:
how long the coding takes. That half is systematically underestimated, and an unmeasured bias cannot be
corrected. So each task is wrapped:

    python -m tools.timer start "formula ledger" --kind coding --est 40
    python -m tools.timer stop --note "6 of 20 rows, tests pass"
    python -m tools.timer report

`report` prints the median actual/estimated ratio per kind. Multiply the next estimate by it.
An open task older than eight hours is stale: `stop` still closes it, but it says so, because a
forgotten timer would otherwise poison the ratio.

State: `_sched/timer_open.json` (one task at a time), history `logs/timer.jsonl`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPEN = ROOT / "_sched" / "timer_open.json"
HISTORY = ROOT / "logs" / "timer.jsonl"
KINDS = ("coding", "measurement", "docs", "review", "other")
STALE_H = 8.0


def _now() -> dt.datetime:
    return dt.datetime.now()


def _iso(t: dt.datetime) -> str:
    return t.isoformat(timespec="seconds")


def _load_open() -> dict | None:
    if not OPEN.exists():
        return None
    return json.loads(OPEN.read_text(encoding="utf-8"))


def _save_open(doc: dict | None) -> None:
    OPEN.parent.mkdir(parents=True, exist_ok=True)
    if doc is None:
        OPEN.unlink(missing_ok=True)
        return
    tmp = OPEN.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    tmp.replace(OPEN)


def read_history() -> list[dict]:
    if not HISTORY.exists():
        return []
    rows = []
    for line in HISTORY.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def ratios(rows: list[dict], kind: str | None = None) -> list[float]:
    out = []
    for r in rows:
        if kind and r.get("kind") != kind:
            continue
        if r.get("est_min") and r.get("actual_min"):
            out.append(r["actual_min"] / r["est_min"])
    return out


def factor(kind: str | None = None, rows: list[dict] | None = None) -> float | None:
    """Median actual/estimate, or None when nothing of that kind has been measured yet."""
    rs = ratios(read_history() if rows is None else rows, kind)
    return statistics.median(rs) if rs else None


def start(task: str, kind: str, est_min: float) -> int:
    open_task = _load_open()
    if open_task:
        print(
            "refused: '%s' is still open (started %s). Run `stop` first -- two open timers would "
            "split one task's minutes across both." % (open_task["task"], open_task["t_start"]),
            file=sys.stderr,
        )
        return 3
    f = factor(kind)
    _save_open({"task": task, "kind": kind, "est_min": est_min, "t_start": _iso(_now())})
    print("started '%s' (%s, est %.0f min)" % (task, kind, est_min))
    if f is not None:
        print("calibration: %s tasks run %.2fx the estimate, so expect ~%.0f min" % (kind, f, est_min * f))
    return 0


def stop(note: str) -> int:
    open_task = _load_open()
    if not open_task:
        print("nothing open: run `start` when the task begins", file=sys.stderr)
        return 3
    begin = dt.datetime.fromisoformat(open_task["t_start"])
    actual = (_now() - begin).total_seconds() / 60.0
    row = dict(open_task, t_end=_iso(_now()), actual_min=round(actual, 1), note=note)
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    _save_open(None)
    ratio = actual / open_task["est_min"] if open_task["est_min"] else float("nan")
    print("closed '%s': %.1f min actual vs %.0f estimated = %.2fx" % (row["task"], actual, open_task["est_min"], ratio))
    if actual > 60.0 * STALE_H:
        print(
            "warning: %.1f h open -- that usually means the timer was forgotten, not that the task "
            "took that long. Exclude it from calibration if so." % (actual / 60.0)
        )
    return 0


def report(limit: int) -> int:
    rows = read_history()
    if not rows:
        print("no closed tasks yet")
        return 0
    print("%-28s %-12s %3s %6s %6s %6s" % ("task", "kind", "n", "med", "mean", "max"))
    for kind in sorted({r.get("kind", "?") for r in rows}):
        rs = ratios(rows, kind)
        if rs:
            print(
                "%-28s %-12s %3d %6.2f %6.2f %6.2f"
                % ("(all of this kind)", kind, len(rs), statistics.median(rs), statistics.fmean(rs), max(rs))
            )
    overall = ratios(rows)
    if not overall:  # every closed task was started with --est 0, so there is no ratio to report
        print("no task with a non-zero estimate yet -- nothing to calibrate")
        return 0
    print(
        "overall median %.2fx over %d tasks -> multiply the next estimate by it"
        % (statistics.median(overall), len(overall))
    )
    print("\nlast %d:" % min(limit, len(rows)))
    for r in rows[-limit:]:
        ratio = r["actual_min"] / r["est_min"] if r.get("est_min") else float("nan")
        print(
            "  %-28s %-12s est %5.0f  actual %5.1f  %.2fx  %s"
            % (r["task"], r.get("kind"), r["est_min"], r["actual_min"], ratio, r.get("note", ""))
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="verb", required=True)

    p_start = sub.add_parser("start")
    p_start.add_argument("task")
    p_start.add_argument("--kind", default="coding", choices=KINDS)
    p_start.add_argument("--est", type=float, required=True, help="your honest estimate, in minutes")
    p_start.set_defaults(fn=lambda a: start(a.task, a.kind, a.est))

    p_stop = sub.add_parser("stop")
    p_stop.add_argument("--note", default="")
    p_stop.set_defaults(fn=lambda a: stop(a.note))

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--limit", type=int, default=8)
    p_rep.set_defaults(fn=lambda a: report(a.limit))

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
