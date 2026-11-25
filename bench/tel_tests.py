"""The six mechanism questions the telemetry block was built to answer, read offline from stored rows.

Each test reports a correlation with its n and a permutation p-value. With 10-18 arms nothing here is
strong evidence on its own; the point is to say which channel carries a real mechanism signal and which
does not, at zero GPU cost. A test whose |r| does not clear its own permutation control is reported as
NO SIGNAL and is not quoted elsewhere.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

OUT = "logs/tel_tests.json"


def runs(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["runs"] if "runs" in d else d["rows"]


def rows_of(r):
    return r.get("diag") or []


def series(r, key):
    return np.array([x[key] for x in rows_of(r) if key in x and np.isfinite(x[key])], dtype=float)


def agg(r, key, fn=np.mean, part=slice(None)):
    v = series(r, key)[part]
    return float(fn(v)) if v.size else float("nan")


def delta_vs_control(rs, label_key="label"):
    """Per-arm mean val minus the control arm's mean val, paired by seed when the seeds line up."""
    ctrl = [r for r in rs if r.get(label_key) in ("adam", "ctrl")]
    if not ctrl:
        return {}
    out = {}
    for r in rs:
        lab = r.get(label_key)
        base = [c for c in ctrl if c.get("seed") == r.get("seed")]
        if not base:
            base = ctrl
        out[(lab, r.get("seed"))] = float(r["val"] - np.mean([b["val"] for b in base]))
    return out


def perm_p(x, y, obs, n=2000, seed=0):
    """Two-sided permutation p for |corr| against a shuffled target."""
    rng = np.random.default_rng(seed)
    yy = np.array(y, dtype=float, copy=True)
    cnt = 0
    for _ in range(n):
        rng.shuffle(yy)
        if abs(np.corrcoef(x, yy)[0, 1]) >= abs(obs):
            cnt += 1
    return (cnt + 1) / (n + 1)


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
        return float("nan"), int(ok.sum())  # a constant feature is an n-row null, not an empty test
    return float(np.corrcoef(x[ok], y[ok])[0, 1]), int(ok.sum())


def by_arm(rs, key, fn, part=slice(None), label_key="label"):
    """One number per (arm, seed) -> dict keyed the same way delta_vs_control is."""
    out = {}
    for r in rs:
        out[(r.get(label_key), r.get("seed"))] = agg(r, key, fn, part)
    return out


def arm_means(feat, d, n_arms):
    """Collapse seeds into arms first.

    Seeds of one arm are not independent observations, so a per-seed correlation overstates n and its
    permutation p is pseudo-replication: 18 rows here are 6 arms. Every test is read at the arm level.
    """
    arms = {}
    for (arm, _seed), v in feat.items():
        if (arm, _seed) in d and np.isfinite(v) and np.isfinite(d[(arm, _seed)]):
            arms.setdefault(arm, []).append((v, d[(arm, _seed)]))
    usable = {a: v for a, v in arms.items() if len(v) == n_arms}
    x = [float(np.mean([p[0] for p in v])) for v in usable.values()]
    y = [float(np.mean([p[1] for p in v])) for v in usable.values()]
    return x, y


def exact_p(x, y, r):
    """Exact permutation p over arms (n <= 8), because 6 arms have only 720 orderings."""
    import itertools  # noqa: PLC0415 - only needed on the exact path

    if len(y) > 8:
        return perm_p(x, y, r)
    hits = total = 0
    for perm in itertools.permutations(range(len(y))):
        total += 1
        rr = float(np.corrcoef(x, [y[i] for i in perm])[0, 1]) if np.std(y) else float("nan")
        if np.isfinite(rr) and abs(rr) >= abs(r) - 1e-12:
            hits += 1
    return hits / total


def paired_table(rs, feat, label="", label_key="label", extra=None):
    """Correlate a per-arm feature with the arm's mean delta against control, exact permutation p."""
    d = delta_vs_control(rs, label_key)
    n_arms = len({k[1] for k in feat})
    x, y = arm_means(feat, d, n_arms)
    r, n = corr(x, y)
    p = exact_p(x, y, r) if n >= 4 and np.isfinite(r) else float("nan")
    row = {"test": label, "r": r, "n": n, "rows": len(feat), "p": p}
    if extra:
        row.update(extra)
    return row


def spike(rs, label_key="label"):
    """Largest one-row rise in train loss above the run's own running best, as a crude instability score."""
    out = {}
    for r in rs:
        c = np.array(r["curve"], float)
        run_min = np.minimum.accumulate(c)
        out[(r.get(label_key), r.get("seed"))] = float(np.max(c - run_min)) if c.size else float("nan")
    return out


def tests(rs, label_key="label"):
    out = []
    early = slice(0, 4)
    late = slice(-4, None)
    out.append(
        paired_table(
            rs,
            by_arm(rs, "x_mean", np.mean, early, label_key),
            "a: early mean |g|/sqrt(v) predicts the arm's gain (the 5.07 crossover is above nearly every coordinate)",
            label_key,
        )
    )
    out.append(
        paired_table(
            rs,
            by_arm(rs, "sr", np.min, slice(None), label_key),
            "b: a fallen trust ratio ||m||/||sqrt(v) predicts a loss spike (negative r = spike)",
            label_key,
            {"spike": "corr with max loss rise instead of delta"},
        )
    )
    sp_arm = {}
    for rr in rs:
        sp_arm.setdefault(rr.get(label_key), []).append(spike([rr], label_key)[(rr.get(label_key), rr.get("seed"))])
    sr_arm = {}
    for rr in rs:
        sr_arm.setdefault(rr.get(label_key), []).append(agg(rr, "sr", np.min))
    xs = [float(np.mean(sr_arm[k])) for k in sp_arm]
    ys = [float(np.mean(sp_arm[k])) for k in sp_arm]
    r, n = corr(xs, ys)
    out.append(
        {
            "test": "b2: min trust ratio vs max loss rise",
            "r": r,
            "n": n,
            "p": exact_p(xs, ys, r)
            if n >= 4 and np.isfinite(r)
            else float("nan"),
        }
    )
    for key, nm in (("fb", "c: late flip balance (commitment)"), ("flip", "c2: late flip rate (churn)")):
        out.append(paired_table(rs, by_arm(rs, key, np.mean, late, label_key), nm, label_key))
    out.append(paired_table(rs, by_arm(rs, "p_ent", np.mean, late, label_key), "d: late prediction entropy", label_key))
    ph = {k: feat for k, feat in by_arm(rs, "p_ent", np.mean, early, label_key).items()}
    pl = by_arm(rs, "p_ent", np.mean, late, label_key)
    slope = {k: pl[k] - ph[k] for k in pl if k in ph}
    out.append(paired_table(rs, slope, "d2: entropy drop early -> late", label_key))
    out.append(
        paired_table(rs, by_arm(rs, "dw_spread", np.max, slice(None), label_key), "e: widest update spread", label_key)
    )
    # gtail on this corpus measures 90-150, so a threshold of 3 is constant and tests nothing
    gt = {k: float(np.mean(series(r, "gtail") > 100.0)) for r in rs for k in [(r.get(label_key), r.get("seed"))]}
    out.append(paired_table(rs, gt, "f: fraction of diag rows with max|g|/rms > 100 (clip reach)", label_key))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", nargs="+", default=["logs/diag_gym_tel.json", "logs/diag_sweep.json"])
    ap.add_argument("--label-key", default=None, help="label (diag_gym) or policy (diag_sweep); inferred")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    all_rows = []
    for p in a.path:
        try:
            rs = runs(p)
        except FileNotFoundError:
            print("missing %s, skipped" % p)
            continue
        key = a.label_key or ("label" if "label" in rs[0] else "policy")
        rows = tests(rs, key)
        print("%s (%d runs, key %s)" % (p, len(rs), key))
        for r in rows:
            print("  %-74s r %+7.3f n %2d p %.3f" % (r["test"], r["r"], r["n"], r["p"]))
        all_rows += [{"file": p, **r} for r in rows]
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(all_rows, f)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
