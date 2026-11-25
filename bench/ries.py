"""RIES-class inverse constant search: given a number, find a short closed form for it.

The point is falsification, not fitting: a constant that HAS a short closed form should be found by a
bounded bottom-up enumeration, and a constant that has none should come back empty at a complexity
where genuine closed forms are found.  The search is numeric (values deduped by rounding), which is
the trick that makes the enumeration affordable, and it is bounded in nodes and in wall time, so an
empty result is a statement about that bound only.

Self-test (`python -m bench.ries --selftest`): 2.506628 must come back as sqrt(2*pi).
"""

from __future__ import annotations

import argparse
import math
import random
import time

CAP = 40000
BASE = [(float(i), str(i)) for i in range(1, 13)]
BASE += [(100.0, "100"), (math.pi, "pi"), (math.e, "e"), (math.log(2), "ln2"),
         (math.sqrt(2), "sqrt2"), (2 * math.pi, "2pi")]


def _fmt(v):
    """Shortest plain decimal for a float, so a matched string is readable and copy-pasteable."""
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return "%.10g" % v


def _key(v):
    return round(v, 11)


def _keep(v):
    if not isinstance(v, float) or not math.isfinite(v):
        return False
    return 1e-9 <= abs(v) <= 1e9


def _binaries(a, sa, na, b, sb, nb, out):
    n = na + nb
    for sym, v in (("+", a + b), ("-", a - b), ("*", a * b)):
        if _keep(v):
            out.setdefault(_key(v), (v, "(%s%s%s)" % (sa, sym, sb), n))
    for num, den, sn, sd in ((a, b, sa, sb), (b, a, sb, sa)):
        if abs(den) > 1e-12 and _keep(num / den):
            out.setdefault(_key(num / den), (num / den, "(%s/%s)" % (sn, sd), n))
    if abs(a) < 1e-6:
        return
    for e in (-2, -1, 2, 3):
        try:
            v = a ** e
        except (OverflowError, ZeroDivisionError):
            continue
        if _keep(v):
            out.setdefault(_key(v), (v, "(%s^%d)" % (sa, e), n))


def _unary(a, sa, na, n, out):
    if na + 1 > n:
        return
    small = na + 1
    if a > 0:
        for sym, v in (("sqrt", math.sqrt(a)), ("log", math.log(a))):
            if _keep(v):
                out.setdefault(_key(v), (v, "%s(%s)" % (sym, sa), small))
    if a < 700:
        v = math.exp(a)
        if _keep(v):
            out.setdefault(_key(v), (v, "exp(%s)" % sa, small))


def _step(pool, base, out, nodes):
    """Combine every pool entry with every base entry (both directions) and add unaries."""
    for a, sa, na in pool:
        for b, sb, nb in base:
            if na + nb <= nodes:
                _binaries(a, sa, na, b, sb, nb, out)
        _unary(a, sa, na, nodes, out)


def search(target, tol=1e-3, nodes=7, seconds=90.0, verbose=False):
    """Bottom-up enumeration; returns [(abs_err_rel, expr, nodes)] sorted by error then size."""
    base = [(v, s, 1) for v, s in BASE]
    level = list(base)
    hits = []
    t0 = time.time()
    for depth in range(1, 4):
        out = {}
        _step(level, base, out, nodes)
        level = sorted(out.values(), key=lambda r: (r[2], abs(math.log(abs(r[0]) + 1e-30))))
        if len(level) > CAP:
            level = level[:CAP]
        if verbose:
            print("depth %d  pool %d  %.1fs" % (depth, len(level), time.time() - t0))
        for v, s, n in level:
            err = abs(v - target) / max(abs(target), 1e-30)
            if err <= tol:
                hits.append((err, s, n))
        for v, s, n in base:
            err = abs(v - target) / max(abs(target), 1e-30)
            if err <= tol:
                hits.append((err, s, n))
        if hits or time.time() - t0 > seconds:
            break
    hits.sort(key=lambda r: (r[0], r[2], len(r[1])))
    return hits[:12]


def report(constants, tol=1e-3, nodes=7, seconds=90.0):
    rows = []
    for name, value in constants:
        hits = search(value, tol=tol, nodes=nodes, seconds=seconds)
        row = {"name": name, "value": value, "tol": tol, "nodes": nodes, "hits": hits}
        rows.append(row)
        if hits:
            err, s, n = hits[0]
            print("%-14s %-12s  ->  %s   (rel err %.2e, %d nodes)" % (name, _fmt(value), s, err, n))
        else:
            print("%-14s %-12s  ->  none under %d nodes" % (name, _fmt(value), nodes))
    return rows


# Constants the measured stack actually produced; a closed form here would be a real result.
def control(n=12, tol=1e-3, nodes=7, seconds=60.0, seed=0):
    """Random targets of the same magnitude: the hit rate that the search produces by chance.

    Any nonzero hit rate here means a match at this tolerance is not evidence of a closed form.
    """
    rng = random.Random(seed)
    hits = 0
    for _ in range(n):
        target = math.exp(rng.uniform(math.log(0.05), math.log(200.0)))
        found = search(target, tol=tol, nodes=nodes, seconds=seconds)
        hits += bool(found)
    return {"n": n, "tol": tol, "nodes": nodes, "hits": hits, "rate": hits / n}


MEASURED = [
    ("rule_c", 0.1119),
    ("rule_b", 4.2017),
    ("rule_a", 0.9027),
    ("cap_cb", 0.1119 * 4.2017),
    ("crossover", 5.0723),
    ("peak_r", 1.1050),
    ("chooser_t", 1.2005471),
    ("chooser_sl", 70.61975),
    ("chooser_c", 1.707917),
    ("flip_near", 0.3555),
    ("flip_p", 0.826),
    ("flip_q", 0.671),
    ("m9_gain", 0.9887 - 0.7662),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--nodes", type=int, default=7)
    ap.add_argument("--seconds", type=float, default=90.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--control", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        hits = search(2.5066282746310002, tol=1e-6, nodes=7, seconds=60.0, verbose=True)
        print("selftest 2.506628 ->", hits[:3])
        ok = any(h[1] in ("sqrt((2*pi))", "sqrt((pi*2))", "sqrt(2pi)") for h in hits)
        print("SELFTEST", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    if a.control:
        for tol in (1e-3, 1e-6, 1e-9):
            row = control(n=a.control, tol=tol, nodes=a.nodes, seconds=a.seconds)
            print("control tol %.0e  %d/%d random targets matched  rate %.2f"
                  % (tol, row["hits"], row["n"], row["rate"]))
        return 0
    rows = MEASURED
    if a.only:
        rows = [r for r in rows if a.only in r[0]]
    report(rows, tol=a.tol, nodes=a.nodes, seconds=a.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
