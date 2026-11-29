"""Data-aware discovery runner: route each recorded table to the tools whose assumptions fit it.

    python -m bench.discover --mode fast      # ~15-30 s, no Julia, no neural nets
    python -m bench.discover --mode deep      # 3-6 min, adds PySR / pykan / DML / dowhy
    python -m bench.discover --list           # what would run, per table
    python -m bench.discover --table curve_slope --only gbm,ebm

The point is not to run 22 libraries on everything.  Each table is profiled first (size, feature
count, ordered or tabular), and only the tools whose assumptions match are scheduled: changepoint
detection on a series, rule learners on a tabular table, a Kriging surrogate only on small smooth
tables.  Every tool is timed, capped, and reported as fit / signal / null / timeout / skipped, so
a NULL from a well-posed tool is as useful as a fit.

Tables come from the repo's own records (`logs/*.json` curves, `bench.lever_time` arms) plus any
`--csv PATH` (last column is the target).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from bench.adapters import ADAPTERS, Finding, Table

# Per-tool data requirements.  This table IS the router: a tool is scheduled only when the
# profiled table satisfies it, which is what keeps a fast run to 15-30 s.
ROUTE: dict[str, dict] = {
    "pyoperon": {"kind": ("tabular", "series"), "n_min": 30, "f_min": 1, "f_max": 4},
    "gplearn": {"kind": ("tabular", "series"), "n_min": 40, "f_min": 1, "f_max": 4},
    "pysr": {"kind": ("tabular", "series"), "n_min": 40, "f_min": 1, "f_max": 3, "mode": "deep"},
    "pykan": {"kind": ("tabular",), "n_min": 60, "f_min": 1, "f_max": 4, "mode": "deep"},
    "imodels": {"kind": ("tabular",), "n_min": 60, "f_min": 2, "needs_lowcard": 1},
    "treegam": {"kind": ("tabular",), "n_min": 60, "f_min": 2, "f_max": 4},
    "ebm": {"kind": ("tabular",), "n_min": 60, "f_min": 1, "cost": 25},
    "pygam": {"kind": ("tabular",), "n_min": 40, "f_min": 1, "f_max": 3},
    "statsmodels": {"kind": ("tabular",), "n_min": 30, "f_min": 1},
    "smt": {"kind": ("tabular",), "n_min": 8, "n_max": 300, "f_min": 2, "f_max": 5, "cost": 20},
    "gbm": {"kind": ("tabular",), "n_min": 80, "f_min": 2},
    "scipy": {"kind": ("series",), "n_min": 20},
    # a small feature set is what makes a form findable; the bruteforce scores every
    # candidate on a holdout split so a longer expression must earn its extra terms
    "bruteforce": {"kind": ("tabular",), "n_min": 40, "n_max": 800, "f_min": 1, "f_max": 5,
                   "cost": 20},
    "ruptures": {"kind": ("series",), "n_min": 40},
    "stumpy": {"kind": ("series",), "n_min": 64, "mode": "deep"},
    "tsfresh": {"kind": ("series",), "n_min": 50},
    "lifelines": {"kind": ("series",), "n_min": 20},
    "structure": {"kind": ("tabular",), "n_min": 50, "f_min": 2, "cost": 20},
    "causal-learn": {"kind": ("tabular",), "n_min": 50, "f_min": 2, "f_max": 8},
    "dowhy": {"kind": ("tabular",), "n_min": 50, "f_min": 2, "f_max": 6, "needs_flags": 1, "mode": "deep"},
    "econml": {"kind": ("tabular",), "n_min": 100, "f_min": 2, "f_max": 8, "needs_flags": 1, "mode": "deep"},
    "mlxtend": {"kind": ("tabular",), "n_min": 30, "f_min": 2, "f_max": 8, "needs_flags": 2},
    "sympy": {"kind": ("series",), "n_min": 20},
}

PROFILES = {"fast": {"budget_scale": 1.0, "wall": 120.0, "table_wall": 45.0},
            "deep": {"budget_scale": 4.0, "wall": 420.0, "table_wall": 180.0}}

# A native tool that segfaults on this interpreter is remembered, so later runs skip it instead
# of paying for the crash again (pyoperon 0.3.x dies on py3.14 with 0xC0000005).
PROBE = Path("_sched/tool_probe.json")


def probe_state() -> dict:
    try:
        return json.loads(PROBE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def remember_crash(name: str, why: str) -> None:
    st = probe_state()
    st[name] = f"crash: {why}"
    PROBE.parent.mkdir(parents=True, exist_ok=True)
    PROBE.write_text(json.dumps(st, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ tables
def _curves(limit_per_rule: int = 3, points: int = 200) -> list[tuple[str, list]]:
    """Every recorded (rule, seed) [step, loss] curve, thinned to `points`."""
    out = []
    seen: dict[str, int] = {}
    for f in sorted(glob.glob("logs/*.json")):
        try:
            doc = json.loads(Path(f).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        runs = doc.get("runs") if isinstance(doc, dict) else None
        if not isinstance(runs, dict):
            continue
        for rule, rows in runs.items():
            if seen.get(rule, 0) >= limit_per_rule:
                continue
            for i, r in enumerate(rows if isinstance(rows, list) else []):
                c = r.get("curve") if isinstance(r, dict) else None
                if not isinstance(c, list) or len(c) < 20:
                    continue
                pts = []
                for k, p in enumerate(c):
                    pts.append((float(p), float(k + 1)) if np.isscalar(p) else (float(p[1]), float(p[0])))
                # log-spaced: the loss falls most of its range inside the first few % of steps,
                # so uniform thinning would hide the part every law is fitted on
                idx = np.unique(np.round(np.geomspace(1, len(pts), points)).astype(int)) - 1
                out.append((f"{rule}#{i}", [pts[j] for j in idx]))
            seen[rule] = seen.get(rule, 0) + 1
    return out


def table_curve_level(limit: int = 3, points: int = 60) -> Table:
    cs = _curves(limit, points)
    X, y, groups, order = [], [], [], []
    for gi, (_name, c) in enumerate(cs):
        for s, v in c:
            X.append([float(s)])
            y.append(float(v))
            groups.append(gi)
            order.append(float(s))
    return Table(
        "curve_level",
        np.array(X),
        np.array(y),
        ["step"],
        "series",
        np.array(order),
        np.array(groups),
        f"{len(cs)} curves, loss vs step",
    )


def table_curve_slope(max_curves: int = 400) -> Table:
    """One row per curve: can metadata predict how fast the curve still falls (its slope b)?"""
    rows, labels = [], []
    for name, c in _curves(limit_per_rule=99, points=10_000):
        if len(c) < 50:
            continue
        s = np.array([p[0] for p in c], dtype=float)
        v = np.array([p[1] for p in c], dtype=float)
        keep = s >= 0.25 * s[-1]
        if keep.sum() < 20:
            continue
        slope = -float(np.polyfit(np.log(s[keep]), v[keep], 1)[0])
        rows.append(
            [
                math.log10(s[-1]),
                float(v[0] - v[-1]),
                float(v[-1]),
                1.0 if "muon" in name else 0.0,
                1.0 if "bnd" in name or "boundary" in name else 0.0,
                1.0 if "gctrl" in name else 0.0,
            ]
        )
        labels.append(slope)
        if len(rows) >= max_curves:
            break
    feats = ["log10_steps", "total_fall", "final_val", "is_muon", "has_boundary", "has_gctrl"]
    return Table(
        "curve_slope",
        np.array(rows),
        np.array(labels),
        feats,
        "tabular",
        note=f"{len(rows)} curves, target = dL/d ln s",
    )


def table_arms() -> Table:
    """Equal-step gain vs the step-cost ratio of every lever, from bench.lever_time."""
    from bench import lever_time  # noqa: PLC0415 -- heavy import, only for this table

    rows = []
    for rule, g, r, _n in lever_time.aggregate(lever_time.per_log()):
        rows.append({"gain": g, "x": [r, math.log(r), 1.0 if "muon" in rule else 0.0]})
    gain = np.array([x["gain"] for x in rows])
    X = np.array([x["x"] for x in rows])
    return Table(
        "arms",
        X,
        gain,
        ["step_ratio", "ln_step_ratio", "is_muon"],
        "tabular",
        note="target = equal-step gain in nats; law 1.29 says gain = A + B ln r",
    )


def table_from_csv(path: str) -> Table:
    with open(path, newline="", encoding="utf-8") as fh:
        rd = list(csv.reader(fh))
    head, body = rd[0], [r for r in rd[1:] if r]
    X = np.array([[float(v) for v in r[:-1]] for r in body], dtype=float)
    y = np.array([float(r[-1]) for r in body], dtype=float)
    return Table(Path(path).stem, X, y, head[:-1], "tabular", note=head[-1])


def all_tables(which: str, quick: bool) -> list[Table]:
    named = {
        "curve_level": lambda: table_curve_level(limit=2 if quick else 3, points=40 if quick else 60),
        "curve_slope": lambda: table_curve_slope(max_curves=200 if quick else 400),
        "arms": table_arms,
    }
    if which == "all":
        return [fn() for fn in named.values()]
    if which.startswith("csv:"):
        return [table_from_csv(which[4:])]
    if which in named:
        return [named[which]()]
    raise SystemExit(f"unknown table {which!r}; choose all, {', '.join(named)}, or csv:PATH")


# ------------------------------------------------------------------ routing
def column_types(t: Table) -> list[dict]:
    """Semantic type per column: flag (2 levels), count (<=12 integer levels), continuous.

    This is what decides whether a tool's assumptions hold -- rule learners want something to
    split on, association rules want flags, a surrogate wants few smooth columns.
    """
    out = []
    for j in range(t.f):
        col = t.X[:, j]
        u = np.unique(col)
        if len(u) <= 2:
            kind = "flag"
        elif np.allclose(col, np.round(col)) and len(u) <= 12:
            kind = "count"
        else:
            kind = "continuous"
        mono = bool(np.all(np.diff(col) >= 0) or np.all(np.diff(col) <= 0))
        out.append(
            {"name": t.features[j], "type": kind, "levels": len(u), "monotone": mono, "sd": float(col.std())}
        )
    return out


def profiled(t: Table) -> dict:
    """What the table actually is: this is what the router reads."""
    cols = column_types(t)
    return {
        "kind": t.kind,
        "n": t.n,
        "f": t.f,
        "ordered": bool(t.order is not None),
        "groups": len(np.unique(t.groups)) if t.groups is not None else 1,
        "y_sd": float(t.y.std()),
        "y_range": float(t.y.max() - t.y.min()),
        "lowcard": sum(1 for c in cols if c["type"] in ("flag", "count")),
        "flags": sum(1 for c in cols if c["type"] == "flag"),
        "monotone_cols": sum(1 for c in cols if c["monotone"]),
    }


def plan(t: Table, mode: str, only: set[str] | None, skip: set[str]) -> list[str]:
    prof = profiled(t)
    bad = {k for k, v in probe_state().items() if str(v).startswith("crash")}
    out = []
    for name, req in ROUTE.items():
        if name in skip or name in bad or (only is not None and name not in only):
            continue
        if req.get("mode") == "deep" and mode != "deep":
            continue
        if prof["kind"] not in req["kind"]:
            continue
        if prof["n"] < req.get("n_min", 0) or prof["f"] < req.get("f_min", 0):
            continue
        if "f_max" in req and prof["f"] > req["f_max"]:
            continue
        if "n_max" in req and prof["n"] > req["n_max"]:
            continue
        if prof["lowcard"] < req.get("needs_lowcard", 0):
            continue
        if prof["flags"] < req.get("needs_flags", 0):
            continue
        out.append(name)
    return sorted(out, key=lambda n: (0 if n == "bruteforce" else 1, ADAPTERS[n][1]))


# A symbolic regressor does not need 13k rows to find a form, and a Kriging surrogate cannot
# invert 13k.  These caps are the difference between a 25 s run and a four-minute one.
CAP = {"pyoperon": 600, "gplearn": 400, "pysr": 400, "pykan": 400, "smt": 300, "gbm": 5000,
       "imodels": 5000, "ebm": 5000, "treegam": 5000, "pygam": 3000, "statsmodels": 5000,
       "structure": 800, "causal-learn": 2000, "dowhy": 2000, "econml": 2000, "mlxtend": 2000,
       "scipy": 400}


def _subset(t: Table, n: int) -> Table:
    if t.n <= n:
        return t
    if t.groups is not None:  # keep whole series: drop series, never points inside one
        keys = np.unique(t.groups)[: max(3, n // 40)]
        m = np.isin(t.groups, keys)
        return Table(t.name, t.X[m], t.y[m], t.features, t.kind,
                     t.order[m] if t.order is not None else None, t.groups[m], t.note)
    stride = int(np.ceil(t.n / n))
    m = np.zeros(t.n, dtype=bool)
    m[::stride] = True
    return Table(t.name, t.X[m], t.y[m], t.features, t.kind,
                 t.order[m] if t.order is not None else None,
                 t.groups[m] if t.groups is not None else None, t.note)


def _run_one(name: str, t: Table, budget: float, workdir: Path) -> Finding:
    """One tool per process: a native crash (interpret and numba each ship their own OpenMP)
    becomes one row, and a timeout really kills the tree."""
    workdir.mkdir(parents=True, exist_ok=True)
    t = _subset(t, CAP.get(name, 5000))
    # name the cache by content: a stale file from an older subset size mixed X (2,437 rows) with
    # y/pred (3,278) and the residual stage read it as one table. Same bug class as control_cache.
    stamp = hashlib.sha1(t.X.tobytes() + t.y.tobytes()).hexdigest()[:10]
    tpath = workdir / f"{t.name}-{stamp}.npz"
    if not Path(str(tpath) + ".json").exists():
        t.save(str(tpath))
    out = workdir / f"{name}-{t.name}-{stamp}.json"
    if out.exists():
        out.unlink()
    cmd = [sys.executable, "-m", "bench.adapters", "--tool", name, "--table", str(tpath),
           "--budget", f"{budget:.0f}", "--out", str(out)]
    t0 = time.perf_counter()
    limit = max(8.0, budget)
    # no output pipes: a grandchild holding one makes wait() hang for minutes
    p = subprocess.Popen(cmd)
    try:
        rc = p.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        # kill the TREE: numba/llvm children outlive TerminateProcess on the parent
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(timeout=5)
        return Finding(name, t.name, "timeout", f"killed after {limit:.0f}s")
    took = time.perf_counter() - t0
    if not out.exists():
        why = f"exit {rc}, no result file"
        remember_crash(name, why)
        return Finding(name, t.name, "crash", why, None, {"sec": round(took, 1), "rc": rc})
    f = Finding(**json.loads(out.read_text(encoding="utf-8")))
    f.detail.setdefault("sec", round(took, 1))
    return f


def residual_table(t: Table, f: Finding) -> Table | None:
    """The misfit of the best fit, as its own table: error is data (user, 2026-11-28)."""
    d = f.detail or {}
    if "pred" not in d or "y" not in d or "X" not in d:
        return None
    y = np.asarray(d["y"], float)
    p = np.asarray(d["pred"], float)
    n = min(len(y), len(p))
    X = np.asarray(d["X"], float)[:n]
    r = y[:n] - p[:n]
    if not np.all(np.isfinite(r)) or float(np.std(r)) == 0.0:
        return None
    return Table(f"{t.name}_resid", X, r, t.features, "tabular", None, None,
                 note=f"{f.tool} residual (sd {r.std():.4g})")


def discover(
    tables: list[Table], mode: str, only: set[str] | None, skip: set[str], quiet: bool = False
) -> list[Finding]:
    prof = dict(PROFILES[mode], workdir="_tmp/discover_tables")
    found: list[Finding] = []
    t_start = time.perf_counter()
    for t in tables:
        names = plan(t, mode, only, skip)
        t_table = time.perf_counter()
        if not quiet:
            print(f"\n[{t.name}] n={t.n} f={t.f} {t.kind} | {t.note}", flush=True)
            print(f"  routed {len(names)} tools: {', '.join(names)}", flush=True)
        for name in names:
            left = prof["wall"] - (time.perf_counter() - t_start)
            if left < 3:
                found.append(Finding(name, t.name, "skipped", "run wall budget exhausted"))
                continue
            left = min(left, prof["table_wall"] - (time.perf_counter() - t_table))
            if left < 3:
                found.append(Finding(name, t.name, "skipped", "table budget exhausted"))
                continue
            cost = ROUTE[name].get("cost", ADAPTERS[name][1])
            budget = min(cost * prof["budget_scale"], left)
            f = _run_one(name, t, budget, Path(prof["workdir"]))
            found.append(f)
            if not quiet:
                print(f"  {f.tool:16s} {f.verdict:8s} {f.summary}", flush=True)
        fits = [f for f in found if f.table == t.name and f.verdict == "fit"]
        fits = [f for f in fits if f.metric is not None and "pred" in (f.detail or {})]
        if fits:
            best = max(fits, key=lambda f: f.metric)
            rt = residual_table(t, best)
            if rt is not None:
                f = _run_one("residual", rt, min(20.0, prof["table_wall"]),
                             Path(prof["workdir"]))
                found.append(f)
                if not quiet:
                    print(f"  {'residual(' + best.tool + ')':16s} {f.verdict:8s} {f.summary}", flush=True)
    return found


# ------------------------------------------------------------------ report
def report(found: list[Finding], out_dir: str = "_tmp") -> Path:
    lines = ["# Discovery report", "", "| table | tool | verdict | metric | finding |", "|---|---|---|---:|---|"]
    for f in found:
        metric = "" if f.metric is None else f"{f.metric:.4g}"
        lines.append(f"| {f.table} | {f.tool} | {f.verdict} | {metric} | {f.summary.replace('|', '/')} |")
    md = "\n".join(lines) + "\n"
    p = Path(out_dir) / "discover_report.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(md, encoding="utf-8")
    Path("logs/discover.json").write_text(json.dumps([f.__dict__ for f in found], indent=1), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=sorted(PROFILES), default="fast")
    ap.add_argument("--table", default="all", help="all | curve_level | curve_slope | arms | csv:PATH")
    ap.add_argument("--only", default=None, help="comma-separated tool names")
    ap.add_argument("--skip", default="")
    ap.add_argument("--quick", action="store_true", help="thin the tables (first look)")
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--out", default="_tmp")
    ap.add_argument("--reset-probe", action="store_true", help="forget remembered native crashes")
    a = ap.parse_args(argv)

    if a.reset_probe and PROBE.exists():
        PROBE.unlink()
    tables = all_tables(a.table, a.quick)
    only = {s.strip() for s in a.only.split(",")} if a.only else None
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    if a.list:
        for t in tables:
            p = profiled(t)
            print(
                f"{t.name}: n={p['n']} f={p['f']} {p['kind']} groups={p['groups']} -> "
                f"{', '.join(plan(t, a.mode, only, skip))}"
            )
        return 0
    t0 = time.perf_counter()
    found = discover(tables, a.mode, only, skip)
    path = report(found, a.out)
    kinds = {
        v: sum(1 for f in found if f.verdict == v) for v in ("fit", "signal", "null", "timeout", "skipped", "error")
    }
    print(
        f"\n{len(found)} findings in {time.perf_counter() - t0:.1f}s: "
        + ", ".join(f"{k} {v}" for k, v in kinds.items() if v)
    )
    print(f"report: {path} | logs/discover.json")
    return 0 if not any(f.verdict == "error" for f in found) else 1


if __name__ == "__main__":
    raise SystemExit(main())
