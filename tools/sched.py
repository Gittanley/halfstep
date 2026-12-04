"""Durable CPU+GPU queue: the machine never idles, and never runs two trainers at once.

Why this exists: the `_tmp/*.sh` watcher chain was the scheduler, and it lost three times -- a
`_tmp/<name>_done` marker written by a FAILED job, a stale marker letting the next stage run early, and a
killed watcher leaving two GPU jobs on a 4 GB card whose numbers still looked plausible. A shell marker is
not a queue: it has no history, no retry, no cost, and no state that survives a reboot.

Design rules, each answering a named threat:
  * **internet jamming** -- the queue never needs the network. Entries marked `--needs-net` are deferred
    while `_sched/offline` exists, and a net job that fails twice sets that flag automatically, so the rest of
    the queue keeps running instead of one dead DNS lookup stalling everything.
  * **power outage** -- every state change is written atomically (temp file + `os.replace` + fsync) BEFORE
    the shell that depends on it runs. On restart a `running` entry with no live pid is `interrupted`,
    retried up to `MAX_ATTEMPTS`, then parked with the reason recorded.
  * **agent takeover** -- state is one greppable JSON file with ids, and every mutation is a CLI verb with
    `--json` output, so another agent can read the queue, reorder it, and adopt a crashed supervisor instead
    of guessing from `ps`. A live child pid is ADOPTED, never relaunched, so a takeover cannot double-book
    the GPU.
  * **user actions / closed terminal** -- `start` detaches the supervisor; `halt` finishes the current job
    and exits; `kill` stops the child and marks it interrupted.
  * **one GPU** -- the queue runs at most one `gpu` entry at a time; the child takes `trainer/gpulock`
    itself (a registry job via tools/jobs.py), so a foreign manual run is refused loudly instead.

Submission is the AiO: `add` takes the exact command you would have typed, then (a) refuses a corpus
mismatch, (b) imports the target module, so a SyntaxError or a missing dependency is caught here rather than
after the GPU lock, (c) refuses a `--flag` the target module does not define -- the typo class that let a
shell chain write its `_done` marker after argparse had exited, and (d) prices the run from the measured
step time of its `--rung` (24.3 min for a 2,930-step reference arm, 0.44 for 600 micro steps) and refuses to
guess when it cannot. `--force` skips the preflight and says so. The same checks run again in `serve` before
spawn, so a hand-edited queue is still guarded.

Ordering: two modes. `auto` ranks by predicted minutes, shortest first (a cheap job that fails frees the
queue sooner than an expensive one), and that is the default. `manual` honours `prio`, so an agent can put
the job it wants first.

    python -m tools.sched add muon-time --seeds 2        # a registry job from tools/jobs.py
    python -m tools.sched add --raw "python -m pytest tests -q" --kind cpu --cost 2 --why "verify"
    python -m tools.sched status --json                  # what is queued, running, done
    python -m tools.sched plan                           # the next five, with the reason for each
    python -m tools.sched serve --cpu-workers auto       # one supervisor, lanes sized from free RAM
    python -m tools.sched start                          # same, detached
    python -m tools.sched halt | kill | reconcile | tail NAME
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import datetime
import json
import os
import pathlib
import re
import subprocess
import sys
import time

from bench.walls import STEP_MS as WALLS_MS
from tools import proc
from tools.jobs import JOBS

STATE_DIR = pathlib.Path("_sched")
QUEUE = STATE_DIR / "queue.json"
HEARTBEAT = STATE_DIR / "heartbeat.json"
HALT = STATE_DIR / "halt"
OFFLINE = STATE_DIR / "offline"
PAUSED = STATE_DIR / "paused"
JOB_LOGS = pathlib.Path("logs/sched")
MAX_ATTEMPTS = 3
MAX_FAILURES = 2  # consecutive failures pause the queue: a broken command must not cycle all night
HEARTBEAT_STALE = 150.0  # seconds without a beat before another supervisor may take over

VERDICT_LINE = re.compile(r"^\s*(VERDICT.*)$", re.M)


def split_argv(cmd: str) -> list[str]:
    """Split a command line without shlex: on Windows shlex eats every backslash in a path.

    Accepts a JSON array too, which is what an agent should pass when it controls the argv exactly.
    """
    if cmd.strip().startswith("["):
        return [str(tok) for tok in json.loads(cmd)]
    out, tok, quote = [], "", None
    for ch in cmd:
        if quote:
            if ch == quote:
                quote = None
            else:
                tok += ch
        elif ch in "\"'":
            quote = ch
        elif ch.isspace():
            if tok:
                out.append(tok)
                tok = ""
        else:
            tok += ch
    if tok:
        out.append(tok)
    return out


def log_name(name: str) -> str:
    """A queue name can hold characters Windows cannot: "cmd:python" made an NTFS data stream, so the job
    ran with its output going to a 0-byte file called `cmd`, unreadable and trivially mistaken for a crash."""
    return re.sub(r'[:*?"<>|]', "_", name.replace("/", "_"))


def _raw_name(argv: list[str]) -> str:
    """A readable queue name for a raw command: the -m module, else the first real executable."""
    if "-m" in argv:
        module = argv[argv.index("-m") + 1]
        if module:
            name = module.rsplit(".", 1)[-1]
            tail = [a for a in argv[argv.index("-m") + 2 :] if isinstance(a, str)]
            if tail and not tail[0].startswith("-") and tail[0].endswith(".py"):
                name = pathlib.PurePath(tail[0]).stem
            return name
    return pathlib.PurePath(argv[0]).stem


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _atomic_write(path: pathlib.Path, obj: dict) -> None:
    """Write via a UNIQUE temp file, then replace.

    The temp name used to be shared (`queue.json.tmp`), so a CLI `add`/`rm` racing the supervisor's save
    truncated the same file: the supervisor's `status=running` write was replaced by the CLI's older
    document, the entry looked queued again on the next tick and the job was launched AGAIN -- four
    trainers on one GPU (2026-11-28 15:19, ids 25 x4). A per-write temp makes the race harmless: the loser
    of the replace is only one of two consistent documents, never a half-written one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("%s.%d-%d.tmp" % (path.name, os.getpid(), time.time_ns() % 1_000_000))
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):  # Windows can hold the target briefly (indexer, antivirus)
        try:
            os.replace(tmp, path)  # atomic on both NTFS and POSIX
            return
        except PermissionError:
            if attempt == 19:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def load() -> dict:
    doc = json.loads(QUEUE.read_text(encoding="utf-8")) if QUEUE.exists() else {}
    doc.setdefault("mode", "auto")
    doc.setdefault("next_id", 1)
    doc.setdefault("entries", [])
    return doc


def save(doc: dict) -> None:
    _atomic_write(QUEUE, doc)


@contextlib.contextmanager
def locked():
    """Serialize read-modify-write of the queue across processes.

    Every writer used to load the whole document, change one row and save the whole document back, so a CLI
    `add` that landed between a supervisor's `load()` and `save()` was erased: the CLI printed "queued id 2"
    and the next tick had no such entry. Two racing adds also drew the same `next_id`. A file lock makes the
    read and the write one step; `_atomic_write` already keeps each document consistent, which is not enough.
    """
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    with QUEUE.with_name(QUEUE.name + ".lock").open("a+", encoding="utf-8") as f:
        if os.name == "nt":
            import msvcrt  # noqa: PLC0415  (Windows-only)

            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # retries for 10 s, then raises
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl  # noqa: PLC0415  (POSIX-only)

            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _update(eid: int, **fields) -> dict:
    """Set fields on one entry under the lock, on a freshly read document."""
    with locked():
        doc = load()
        entry = next(e for e in doc["entries"] if e["id"] == eid)
        entry.update(fields)
        save(doc)
        return entry


def heartbeat(phase: str = "idle") -> None:
    _atomic_write(HEARTBEAT, {"pid": os.getpid(), "time": time.time(), "phase": phase})


def heartbeat_age() -> float:
    if not HEARTBEAT.exists():
        return float("inf")
    try:
        return time.time() - json.loads(HEARTBEAT.read_text(encoding="utf-8"))["time"]
    except (ValueError, KeyError, OSError):
        return float("inf")


def alive(pid: int | None) -> bool:
    """True when pid is a live process. `os.kill(pid, 0)` would TERMINATE the process on Windows."""
    if not pid:
        return False
    if sys.platform == "win32":
        try:
            out = proc.run(
                ["tasklist", "/FI", "PID eq %d" % pid, "/NH"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def pause(reason: str) -> None:
    PAUSED.parent.mkdir(parents=True, exist_ok=True)
    PAUSED.write_text("%s\nset at %s; `python -m tools.sched resume` clears it\n" % (reason, _now()), encoding="utf-8")


def is_paused() -> bool:
    return PAUSED.exists()


def failure_streak(doc: dict) -> int:
    """Trailing consecutive `failed` entries in the order they finished."""
    done = sorted(
        (e for e in doc["entries"] if e["status"] in ("done", "failed") and e.get("t_end")),
        key=lambda e: e["t_end"],
    )
    streak = 0
    for entry in reversed(done):
        if entry["status"] != "failed":
            break
        streak += 1
    return streak


def is_offline() -> bool:
    return OFFLINE.exists()


def cost_of(entry: dict) -> float:
    if entry.get("job"):
        seeds = entry.get("seeds") or 3
        return round(JOBS[entry["job"]].minutes(seeds), 1)
    return float(entry.get("cost") or 1.0)


# Measured step walls live in ONE place (`bench/walls.py`, torch-free so this CLI stays cheap): micro 104 ms
# (queue id 51, --qat acts), small 334 ms, reference 459 ms (the hero run, 8,925 tok/s). They used to be
# duplicated here, and the copy priced a micro arm 5.6x off the rung this repo trains.
STEP_MS = WALLS_MS
# QAT wraps every act module in a quantiser: 1.2x at the reference rung (383 -> 459 ms, the shipped run in
# logs/train_resume.log, 8925 tok/s). The micro step wall above already includes it (104 ms measured WITH
# --qat acts), so micro's factor is 1.0. A rung with no measured factor returns None: an unpriced arm must be
# priced by hand with --cost, not guessed.
QAT_FACTOR = {"micro": 1.0, "small": 1.07, "reference": 1.2}
# small: three --qat acts runs on file -- 721.1 s / 2,000 (0.361 s/step), 1,420.3 / 4,000 (0.355),
# 10,703.2 / 30,000 (0.357) -- against the 0.334 s plain step in `bench/walls.py` -> 1.06-1.08.
EMB4_FACTOR = 1.012  # the 4-bit tied embedding: 729.7 s vs 721.1 at 2,000 steps, same shapes
# (`docs/MEASURED.md` `## 2026-12-04 23:0x`), so the grid costs 1.2% of the step and no more
BOUNDARY_FACTOR = 1.05  # the boundary kernel is ~5% of the step at a=0.9315 (bench/lever_time.py)
STARTUP_MIN = 0.12  # import torch is ~5 s per process; one process per seed arm


def _free_mib() -> int:
    if os.name == "nt":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("load", ctypes.c_ulong),
                ("total_phys", ctypes.c_ulonglong),
                ("avail_phys", ctypes.c_ulonglong),
                ("total_page", ctypes.c_ulonglong),
                ("avail_page", ctypes.c_ulonglong),
                ("total_virt", ctypes.c_ulonglong),
                ("avail_virt", ctypes.c_ulonglong),
                ("avail_ext", ctypes.c_ulonglong),
            ]

        state = MemoryStatus()
        state.length = ctypes.sizeof(state)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state))
        return int(state.avail_phys // 2**20)
    try:
        for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def auto_workers() -> int:
    """CPU lanes that leave the browser alone: at most cores-1, 1.6 GiB of free RAM each, at most 3."""
    cores = os.cpu_count() or 2
    return max(1, min(cores - 1, _free_mib() // 1600, 3))


def estimate_minutes(argv: list[str], seeds: int | None) -> float | None:
    """Wall-clock price of a bench command from the measured step times. None when it cannot be priced."""

    def val(flag: str, default: str | None = None) -> str | None:
        if flag in argv and argv.index(flag) + 1 < len(argv):
            return argv[argv.index(flag) + 1]
        return default

    steps, rung = val("--steps"), val("--rung", "micro")
    if not steps or rung not in STEP_MS:
        return None
    try:
        count = int(steps)
    except ValueError:
        return None
    factor = 1.0
    qat = val("--qat")
    if qat and qat != "none":
        if rung not in QAT_FACTOR:
            return None
        factor *= QAT_FACTOR[rung]
    if val("--boundary"):
        factor *= BOUNDARY_FACTOR
    if "--qat-emb4" in argv:  # store_true: val() would return the NEXT flag and price it as a value
        factor *= EMB4_FACTOR
    return STARTUP_MIN + (seeds or 1) * count * STEP_MS[rung] * factor / 1000.0 / 60.0


def _module_file(mod: str) -> tuple[str | None, str]:
    """Import the module once: catches SyntaxError, a missing dependency and a typo in the module name."""
    code = (
        "import importlib, importlib.util, sys\n"
        "spec = importlib.util.find_spec(sys.argv[1])\n"
        "importlib.import_module(sys.argv[1])\n"
        "print('FILE', spec.origin)\n"
    )
    out = proc.run([sys.executable, "-c", code, mod], capture_output=True, text=True, check=False)
    text = out.stdout + out.stderr
    if out.returncode != 0:
        return None, text
    origin = next((ln.split(" ", 1)[1] for ln in text.splitlines() if ln.startswith("FILE ")), "")
    return origin or None, text


def preflight(entry: dict) -> str | None:
    """Everything knowable before a run starts. Returns one loud reason, or None to launch."""
    from bench.data_guard import check_argv  # noqa: PLC0415  (sched must stay import-light)

    argv = _argv(entry)
    if not argv:
        return "empty command"
    try:
        check_argv(argv)
    except SystemExit as exc:
        return str(exc).strip().splitlines()[0]
    mod = next((argv[i + 1] for i, t in enumerate(argv) if t == "-m" and i + 1 < len(argv)), None)
    if mod:
        origin, text = _module_file(mod)
        if origin is None:
            tail = text.strip().splitlines()[-1] if text.strip() else "no output"
            return "`%s` does not import: %s" % (mod, tail[:200])
        source = pathlib.Path(origin).read_text(encoding="utf-8", errors="replace") if origin else ""
        for tok in argv:
            flag = tok.split("=", 1)[0]
            if flag.startswith("--") and flag not in source:
                return "%s takes no %s (its argparse would exit, and a shell chain would continue)" % (mod, flag)
    return None


def rank(entries: list[dict], mode: str) -> list[dict]:
    """Queued entries in the order they should start. Pure: the order is the whole policy."""
    queued = [e for e in entries if e["status"] == "queued"]
    if mode == "auto":
        return sorted(queued, key=lambda e: (cost_of(e), e["id"]))
    return sorted(queued, key=lambda e: (e.get("prio", 0.0), e["id"]))


def pick(entries: list[dict], mode: str, offline: bool, running: list[dict], cap: dict) -> list[dict]:
    """Entries that can start now, with the reason for every entry that was passed over."""
    busy = {k: sum(1 for e in running if e["kind"] == k) for k in ("gpu", "cpu")}
    out = []
    for entry in rank(entries, mode):
        kind = entry["kind"]
        if busy[kind] >= cap.get(kind, 1):
            continue
        if entry.get("needs_net") and offline:
            continue  # network is down; local work keeps the machine warm
        out.append(entry)
        busy[kind] += 1
    return out


def why_skipped(entries: list[dict], mode: str, offline: bool, running: list[dict], cap: dict) -> list[str]:
    chosen = {e["id"] for e in pick(entries, mode, offline, running, cap)}
    busy = {k: sum(1 for e in running if e["kind"] == k) for k in ("gpu", "cpu")}
    lines = []
    for entry in rank(entries, mode):
        if entry["id"] in chosen:
            reason = "next"
        elif entry.get("needs_net") and offline:
            reason = "needs network, offline"
        elif busy[entry["kind"]] >= cap.get(entry["kind"], 1):
            reason = "%s lane busy" % entry["kind"]
        else:
            reason = "waiting"
        lines.append(
            "%4d %-24s %-4s %7.1f min  %s" % (entry["id"], entry["name"], entry["kind"], cost_of(entry), reason)
        )
    return lines


def reconcile(doc: dict) -> list[str]:
    """Repair after a crash, outage or takeover. Adopts live children, retries dead ones, parks repeats."""
    notes = []
    for entry in doc["entries"]:
        if entry["status"] != "running":
            continue
        if alive(entry.get("pid")):
            # Say it ONCE per launch. The serve loop reconciles every tick, and a note per tick buried
            # every real event in 2,000 identical "adopted" lines.
            if not entry.get("adopted"):
                entry["adopted"] = True
                notes.append(
                    "%s (id %d) is still running as pid %s -- adopted"
                    % (entry["name"], entry["id"], entry["pid"])
                )
            continue
        entry["attempts"] = entry.get("attempts", 0) + 1
        if entry["attempts"] >= MAX_ATTEMPTS:
            entry["status"] = "parked"
            entry["note"] = "parked after %d attempts without a clean exit" % entry["attempts"]
        else:
            entry["status"] = "queued"
            entry["note"] = "interrupted at %s (attempt %d)" % (entry.get("t_end") or "unknown", entry["attempts"])
        entry["pid"] = None
        notes.append("%s (id %d): %s" % (entry["name"], entry["id"], entry["status"]))
    if notes:
        save(doc)  # the caller holds `locked()`
    return notes


def verdict_of(log: pathlib.Path) -> str:
    try:
        text = log.read_text(encoding="utf-8", errors="replace")[-20000:]
    except OSError:
        return ""
    found = VERDICT_LINE.findall(text)
    return found[-1].strip() if found else ""


def _argv(entry: dict) -> list[str]:
    if entry.get("job"):
        argv = [sys.executable, "-u", "-m", "tools.jobs", "run", entry["job"], "--yes"]
        if entry.get("seeds"):
            argv += ["--seeds", str(entry["seeds"])]
        if entry.get("steps"):
            argv += ["--steps", str(entry["steps"])]
        return argv
    return [str(tok) for tok in entry["raw"]]


def launch(eid: int) -> tuple[subprocess.Popen, pathlib.Path] | None:
    """Persist `running` BEFORE spawning, so a power cut leaves an entry that reconcile can repair.

    The row is re-read under the queue lock: a `rm` or `set --park` that landed since the tick read the queue
    must not be overwritten by the tick's stale copy of the document.
    """

    def claim(doc: dict) -> tuple[dict, pathlib.Path] | None:
        entry = next((e for e in doc["entries"] if e["id"] == eid), None)
        if entry is None or entry["status"] != "queued":
            return None
        JOB_LOGS.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        log = JOB_LOGS / ("%s-id%d-%s.log" % (log_name(entry["name"]), entry["id"], stamp))
        entry.update(
            status="running", t_start=_now(), t_end=None, rc=None, verdict="", log=str(log), pid=None, adopted=False
        )
        return entry, log

    with locked():
        doc = load()
        claimed = claim(doc)
        if claimed is None:
            return None
        entry, log = claimed
        save(doc)
    # unbuffered: a job whose stdout is a file otherwise shows nothing until it finishes (id 10 ran blind)
    env = dict(os.environ, PYTHONPATH=".", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with log.open("w", encoding="utf-8") as f:
        child = proc.popen(
            _argv(entry),
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=str(pathlib.Path.cwd()),
            env=env,
        )
    _update(eid, pid=child.pid)
    return child, log


def _finish_locked(eid: int, rc: int | None) -> dict:
    """Record one child's exit under the lock, on a freshly read document."""
    with locked():
        doc = load()
        entry = next(e for e in doc["entries"] if e["id"] == eid)
        finish(doc, entry, rc)
        save(doc)
        return entry


def finish(doc: dict, entry: dict, rc: int | None) -> None:
    entry["t_end"] = _now()
    entry["rc"] = rc
    entry["verdict"] = verdict_of(pathlib.Path(entry["log"])) if entry.get("log") else ""
    ok = rc == 0 if rc is not None else bool(entry["verdict"])
    entry["status"] = "done" if ok else "failed"
    entry["pid"] = None
    if not ok and entry.get("needs_net"):
        OFFLINE.parent.mkdir(parents=True, exist_ok=True)
        OFFLINE.write_text("a network job failed at %s; local jobs continue\n" % _now(), encoding="utf-8")
        entry["note"] = "failure set the offline flag; network jobs are parked until it is cleared"
    if entry["status"] == "failed" and failure_streak(doc) >= MAX_FAILURES:
        pause(
            "%d consecutive job failures, the last was %s (id %d)" % (failure_streak(doc), entry["name"], entry["id"])
        )


# ---------------------------------------------------------------- commands


def _priced(args: argparse.Namespace, entry: dict) -> tuple[float | None, str | None]:
    """The entry's cost, or the reason it cannot be priced. Never guesses silently."""
    if args.name:
        return cost_of(entry), None
    if args.cost is not None:
        return args.cost, None
    guess = estimate_minutes(entry["raw"] or [], entry["seeds"])
    if guess is None:
        return None, "a raw command needs --cost, or --steps (and --rung) so the measured step times can price it"
    print("priced at %.1f min from the measured %s step time" % (guess, "--rung/--steps"))
    return round(guess, 1), None


def cmd_add(args: argparse.Namespace) -> int:  # noqa: PLR0911, PLR0912 - one exit per refusal reason, each names its fix
    name = args.name or (_raw_name(split_argv(args.raw)) if args.raw else "")
    if not name:
        print("add needs a job name or --raw", file=sys.stderr)
        return 2
    if args.name and args.name not in JOBS:
        print("unknown job %r; known: %s" % (name, ", ".join(sorted(JOBS))), file=sys.stderr)
        return 2
    entry = {
        "id": None,  # assigned under the lock: two racing adds used to draw the same id
        "name": name,
        "kind": args.kind or ("gpu" if args.name else "cpu"),
        "job": args.name,
        "raw": split_argv(args.raw) if args.raw else None,
        "seeds": args.seeds,
        "steps": args.steps,
        "cost": args.cost,
        "prio": args.prio,
        "needs_net": args.needs_net,
        "why": args.why,
        "status": "queued",
        "attempts": 0,
        "added": _now(),
        "note": "",
    }
    if args.name and not re.search(r"[0-9]", JOBS[args.name].gate):
        print("job %r has no numeric gate, so no run of it can return a verdict" % args.name, file=sys.stderr)
        return 2
    if entry["raw"] is not None and not entry["raw"]:
        print("--raw produced an empty command", file=sys.stderr)
        return 2
    cost, why = _priced(args, entry)
    if why:
        print(why, file=sys.stderr)
        print("nothing was queued.", file=sys.stderr)
        return 2
    entry["cost"] = cost
    if args.force:
        print("!! preflight skipped (--force); a bad flag will fail at launch instead of here", file=sys.stderr)
    else:
        problem = preflight(entry)
        if problem:
            print("refused: %s" % problem, file=sys.stderr)
            print("nothing was queued. Fix the command, or pass --force to accept the failure.", file=sys.stderr)
            return 2
    with locked():
        doc = load()
        if entry["raw"] is not None:
            # a byte-identical command already in the queue is not a second experiment: id 115 was queued as an
            # "AdamW baseline" with no --opt adamw, so it re-ran id 99 and only cost time by being caught by eye
            twin = next(
                (e for e in doc["entries"] if e.get("raw") == entry["raw"] and e["status"] in ("queued", "running")),
                None,
            )
            if twin:
                print(
                    "refused: identical command already queued as id %d; an arm that reproduces another arm "
                    "cannot answer a second question" % twin["id"],
                    file=sys.stderr,
                )
                return 2
        entry["id"] = doc["next_id"]
        doc["next_id"] += 1
        if args.front:
            doc["entries"].insert(0, entry)
        elif args.after is not None:
            at = next((i for i, e in enumerate(doc["entries"]) if e["id"] == args.after), len(doc["entries"]))
            doc["entries"].insert(at + 1, entry)
        else:
            doc["entries"].append(entry)
        save(doc)
    print("queued id %d: %s (%s, %.1f min)" % (entry["id"], entry["name"], entry["kind"], entry["cost"]))
    return 0


def _find(doc: dict, ref: str) -> dict | None:
    for entry in doc["entries"]:
        if entry["name"] == ref:
            return entry
    for entry in doc["entries"]:
        if str(entry["id"]) == ref:
            return entry
    return None


def cmd_rm(args: argparse.Namespace) -> int:
    with locked():
        doc = load()
        entry = _find(doc, args.ref)
        if not entry:
            print("no such entry %r" % args.ref, file=sys.stderr)
            return 1
        if entry["status"] == "running" and not args.force:
            print("id %d is running; --force marks it cancelled anyway" % entry["id"], file=sys.stderr)
            return 1
        entry["status"] = "cancelled"
        entry["note"] = "cancelled by %s" % _now()
        save(doc)
        print("cancelled id %d (%s)" % (entry["id"], entry["name"]))
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    with locked():
        doc = load()
        entry = _find(doc, args.ref)
        if not entry:
            print("no such entry %r" % args.ref, file=sys.stderr)
            return 1
        if args.park:
            entry["status"] = "parked"
            entry["note"] = args.why or "parked"
        if args.unpark:
            entry["status"] = "queued"
            entry["attempts"] = 0
            entry["note"] = "unparked"
        if args.prio is not None:
            entry["prio"] = args.prio
        if args.cost is not None:
            entry["cost"] = args.cost
        save(doc)
        print(
            "id %d %s: %s prio %s cost %s"
            % (entry["id"], entry["name"], entry["status"], entry["prio"], entry["cost"])
        )
    return 0


def cmd_mode(args: argparse.Namespace) -> int:
    with locked():
        doc = load()
        if args.value:
            doc["mode"] = args.value
            save(doc)
        print("mode:", doc["mode"])
    return 0


def cmd_pause(args: argparse.Namespace) -> int:
    pause(args.why or "paused by hand")
    print("paused:", PAUSED)
    return 0


def cmd_resume(_args: argparse.Namespace) -> int:
    PAUSED.unlink(missing_ok=True)
    print("resumed")
    return 0


def cmd_offline(args: argparse.Namespace) -> int:
    if args.value == "on":
        OFFLINE.parent.mkdir(parents=True, exist_ok=True)
        OFFLINE.write_text("set by hand at %s\n" % _now(), encoding="utf-8")
    elif args.value == "off":
        OFFLINE.unlink(missing_ok=True)
    print("offline:", is_offline())
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    doc = load()
    if args.json:
        print(
            json.dumps(
                {"mode": doc["mode"], "offline": is_offline(), "beat_age": heartbeat_age(), "entries": doc["entries"]},
                indent=1,
            )
        )
        return 0
    print("mode %s | offline %s | supervisor beat %.0fs ago" % (doc["mode"], is_offline(), heartbeat_age()))
    order = ["running", "queued", "failed", "parked", "done", "cancelled"]
    for status in order:
        rows = [e for e in doc["entries"] if e["status"] == status]
        if not rows:
            continue
        print("\n%s (%d):" % (status, len(rows)))
        for e in rows:
            tail = e.get("verdict") or e.get("note") or ""
            print(
                "  %4d %-26s %-4s %6.1f min  att %d  %s %s"
                % (
                    e["id"],
                    e["name"],
                    e["kind"],
                    cost_of(e),
                    e.get("attempts", 0),
                    e.get("t_end") or e.get("t_start") or "",
                    tail[:90],
                )
            )
    queued = [e for e in doc["entries"] if e["status"] == "queued"]
    if queued:
        print("\nqueued ETA: %.1f min for %d entries" % (sum(cost_of(e) for e in queued), len(queued)))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    doc = load()
    cap = {"gpu": 1, "cpu": auto_workers() if str(args.cpu_workers) == "auto" else int(args.cpu_workers)}
    running = [e for e in doc["entries"] if e["status"] == "running"]
    lines = why_skipped(doc["entries"], doc["mode"], is_offline(), running, cap)
    if args.json:
        print(json.dumps({"order": rank(doc["entries"], doc["mode"]), "lines": lines}, indent=1))
        return 0
    print("\n".join(lines[: args.n]) if lines else "queue empty")
    return 0


def cmd_tail(args: argparse.Namespace) -> int:
    doc = load()
    entry = _find(doc, args.ref)
    if not entry or not entry.get("log"):
        print("no log for %r" % args.ref, file=sys.stderr)
        return 1
    text = pathlib.Path(entry["log"]).read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(text[-args.lines :]))
    return 0


def cmd_reconcile(_args: argparse.Namespace) -> int:
    with locked():
        notes = reconcile(load())
    print("\n".join(notes) if notes else "nothing to repair")
    return 0


def cmd_kill(_args: argparse.Namespace) -> int:
    doc = load()
    hit = 0
    for entry in doc["entries"]:
        if entry["status"] == "running" and alive(entry.get("pid")):
            if sys.platform == "win32":
                proc.run(["taskkill", "/F", "/T", "/PID", str(entry["pid"])], capture_output=True, check=False)
            else:
                os.kill(entry["pid"], 15)
            _finish_locked(entry["id"], rc=None)
            _update(entry["id"], status="failed", note="killed at %s" % _now())
            hit += 1
    print("killed %d running job(s)" % hit)
    return 0 if hit else 1


def cmd_halt(_args: argparse.Namespace) -> int:
    HALT.parent.mkdir(parents=True, exist_ok=True)
    HALT.write_text("halt requested at %s; finishing the current job\n" % _now(), encoding="utf-8")
    print("halt flag set; the supervisor exits after the running job")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    if heartbeat_age() < HEARTBEAT_STALE and alive(_beat_pid()):
        print("a supervisor is already alive (beat %.0fs)" % heartbeat_age())
        return 1
    JOB_LOGS.mkdir(parents=True, exist_ok=True)
    out = (JOB_LOGS / "supervisor.log").open("a", encoding="utf-8")
    flags = 0
    if sys.platform == "win32":
        flags = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    child = proc.popen(
        [sys.executable, "-u", "-m", "tools.sched", "serve", "--cpu-workers", str(args.cpu_workers)],
        stdout=out,
        stderr=subprocess.STDOUT,
        creationflags=flags,
        start_new_session=sys.platform != "win32",
        env=dict(os.environ, PYTHONPATH=".", PYTHONIOENCODING="utf-8"),
    )
    print("supervisor started, pid %d, log %s" % (child.pid, JOB_LOGS / "supervisor.log"))
    return 0


def _beat_pid() -> int:
    try:
        return int(json.loads(HEARTBEAT.read_text(encoding="utf-8"))["pid"])
    except (OSError, ValueError, KeyError):
        return 0


def _reap(procs: dict[int, subprocess.Popen]) -> None:
    """Collect finished children into the queue file. The only place a job's rc is known."""
    for eid in list(procs):
        rc = procs[eid].poll()
        if rc is None:
            continue
        entry = _finish_locked(eid, rc)
        del procs[eid]
        print("%s: %s rc=%s %s" % (entry["name"], entry["status"], rc, entry["verdict"][:100]), flush=True)


def _start_ready(doc: dict, procs: dict[int, subprocess.Popen], cap: dict, max_minutes: float) -> int:
    running = [e for e in doc["entries"] if e["status"] == "running"]
    todo = pick(doc["entries"], doc["mode"], is_offline(), running, cap)
    if max_minutes:
        todo = [e for e in todo if cost_of(e) <= max_minutes]
    started = 0
    for entry in todo:
        # Two unpriced RAM arms once took this 16 GB box to 30 GB of commit and left it swapping. Wait for the
        # running arms instead of stacking a third one: the queue is patient, the machine is not.
        from tools.mem import available_mib  # noqa: PLC0415  (sched must stay import-light)

        if available_mib() < 800.0:
            print(
                "waiting: only %.0f MiB of commit free, not starting %s (id %d)"
                % (available_mib(), entry["name"], entry["id"]),
                flush=True,
            )
            break
        try:
            from bench.data_guard import check_argv  # noqa: PLC0415  (sched must stay import-light)

            check_argv(_argv(entry))
        except SystemExit as exc:
            print("refused %s (id %d): %s" % (entry["name"], entry["id"], exc), file=sys.stderr, flush=True)
            _update(entry["id"], status="parked")
            continue
        fresh = load()
        if {e["id"]: e["status"] for e in fresh["entries"]}.get(entry["id"]) != "queued":
            continue  # another writer started or cancelled it since this tick read the queue
        # count LIVE children, not just `running` rows: a lost save once left four trainers on one GPU
        live = sum(1 for e in fresh["entries"] if e["status"] == "running" and alive(e.get("pid")))
        if live >= cap.get(entry["kind"], 1):
            break
        started_entry = launch(entry["id"])
        if started_entry is None:
            continue  # cancelled or started by another writer while this tick was deciding
        procs[entry["id"]], log = started_entry
        started += 1
        print(
            "started %s (id %d, %.1f min) -> %s" % (entry["name"], entry["id"], cost_of(entry), log),
            flush=True,
        )
    return started


def _other_supervisor() -> int:
    """Pid of a live supervisor that is not this process, or 0.

    Two supervisors each keep their own `procs` dict, so both can start the same entry: on 2026-11-28 that
    ran two GPU jobs at once and the queue recorded the pid of the one that was *not* training, so `kill`
    stopped the wrong process and the real job kept going as an orphan. One lock, at the root.
    """
    pid = _beat_pid()
    return pid if pid and pid != os.getpid() and alive(pid) else 0


def cmd_serve(args: argparse.Namespace) -> int:  # noqa: PLR0912 - the loop is the four threat branches
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    JOB_LOGS.mkdir(parents=True, exist_ok=True)
    other = _other_supervisor()
    if other:
        print(
            "refusing to serve: supervisor pid %d is already alive (two would run two jobs)" % other,
            file=sys.stderr,
            flush=True,
        )
        return 3
    workers = auto_workers() if str(args.cpu_workers) == "auto" else int(args.cpu_workers)
    if str(args.cpu_workers) == "auto":
        print("cpu workers auto: %d (%d MiB free, %d cores)" % (workers, _free_mib(), os.cpu_count() or 0), flush=True)
    cap = {"gpu": 1, "cpu": workers}
    procs: dict[int, subprocess.Popen] = {}
    started = 0
    print("supervisor pid %d, mode %s, cpu workers %d" % (os.getpid(), load()["mode"], workers), flush=True)
    heartbeat("idle")  # claim the single-supervisor lock before the first launch
    with locked():
        doc = load()
        notes = reconcile(doc)
    for note in notes:
        print(note, flush=True)
    while True:
        heartbeat("running" if procs else "idle")
        doc = load()
        _reap(procs)
        if is_paused() and not procs:
            print("paused: %s" % PAUSED.read_text(encoding="utf-8").strip().splitlines()[0], flush=True)
            if args.once:
                return 0
            time.sleep(args.poll)
            continue
        if HALT.exists():
            if not procs:
                HALT.unlink(missing_ok=True)
                print("halted with an empty queue", flush=True)
                return 0
            time.sleep(2)
            continue
        with locked():
            notes = reconcile(load())
        for note in notes:
            print(note, flush=True)
        if not (args.once and started):
            started += _start_ready(doc, procs, cap, args.max_minutes)
        if args.once and started:
            while procs:
                heartbeat("running")
                _reap(procs)
                time.sleep(2)
            return 0
        if not procs and not pick(doc["entries"], doc["mode"], is_offline(), [], cap):
            print("queue empty", flush=True)
            if args.once:
                return 0
        time.sleep(args.poll)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - one flat verb table
    ap = argparse.ArgumentParser(description="durable CPU+GPU queue (see the module docstring)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    add = sub.add_parser("add", help="queue a registry job, or a raw command with --raw")
    add.add_argument("name", nargs="?", help="a job name from tools/jobs.py")
    add.add_argument("--raw", help="shell-ish command to run instead of a registry job")
    add.add_argument("--kind", choices=["gpu", "cpu"], default=None)
    add.add_argument("--seeds", type=int, default=None)
    add.add_argument("--steps", type=int, default=None)
    add.add_argument("--cost", type=float, default=None, help="minutes; estimated from --steps/--rung if omitted")
    add.add_argument("--force", action="store_true", help="skip the preflight (loud, and you own the failure)")
    add.add_argument("--prio", type=float, default=0.0, help="manual-mode order, lower first")
    add.add_argument("--needs-net", action="store_true")
    add.add_argument("--why", default="")
    add.add_argument("--front", action="store_true")
    add.add_argument("--after", type=int, default=None, help="insert after this id")

    rm = sub.add_parser("rm", help="cancel an entry")
    rm.add_argument("ref", help="name or id")
    rm.add_argument("--force", action="store_true")

    st = sub.add_parser("set", help="park, unpark, re-prioritise or re-cost an entry")
    st.add_argument("ref")
    st.add_argument("--park", action="store_true")
    st.add_argument("--unpark", action="store_true")
    st.add_argument("--prio", type=float, default=None)
    st.add_argument("--cost", type=float, default=None)
    st.add_argument("--why", default="")

    md = sub.add_parser("mode", help="auto (shortest first) or manual (prio)")
    md.add_argument("value", nargs="?", choices=["auto", "manual"])

    off = sub.add_parser("offline", help="defer --needs-net entries")
    off.add_argument("value", nargs="?", choices=["on", "off"])

    s = sub.add_parser("status", help="queue, running job, heartbeat")
    s.add_argument("--json", action="store_true")

    pl = sub.add_parser("plan", help="the order jobs will start in, with reasons")
    pl.add_argument("--n", type=int, default=8)
    pl.add_argument("--cpu-workers", default="2", help="2 | auto (from free RAM, never more than 3)")
    pl.add_argument("--json", action="store_true")

    t = sub.add_parser("tail", help="last lines of an entry's log")
    t.add_argument("ref")
    t.add_argument("--lines", type=int, default=20)

    sub.add_parser("reconcile", help="repair state after a crash (also runs at serve start)")
    sub.add_parser("resume", help="clear the paused flag")
    pz = sub.add_parser("pause", help="stop starting new jobs (the running one finishes)")
    pz.add_argument("--why", default="")
    sub.add_parser("kill", help="stop the running job and mark it interrupted")
    sub.add_parser("halt", help="finish the current job, then exit the supervisor")

    start = sub.add_parser("start", help="start the supervisor detached")
    start.add_argument("--cpu-workers", default="2", help="2 | auto (from free RAM, never more than 3)")

    sv = sub.add_parser("serve", help="run the supervisor in this terminal")
    sv.add_argument("--cpu-workers", default="2", help="2 | auto (from free RAM, never more than 3)")
    sv.add_argument("--poll", type=float, default=5.0)
    sv.add_argument("--max-minutes", type=float, default=0.0, help="do not start a job longer than this")
    sv.add_argument("--once", action="store_true", help="start at most one job, wait for it, exit")

    args = ap.parse_args(argv)
    handlers = {
        "add": cmd_add,
        "rm": cmd_rm,
        "set": cmd_set,
        "mode": cmd_mode,
        "offline": cmd_offline,
        "status": cmd_status,
        "plan": cmd_plan,
        "tail": cmd_tail,
        "reconcile": cmd_reconcile,
        "pause": cmd_pause,
        "resume": cmd_resume,
        "kill": cmd_kill,
        "halt": cmd_halt,
        "start": cmd_start,
        "serve": cmd_serve,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
