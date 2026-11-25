"""Is a training curve three numbers? Exponential vs power law, and how early the numbers appear.

The run already stores its curve (700 floats), which is cheap. This asks a different question: whether a
3-parameter law fits it well enough that a run could store three numbers, and whether the same three
numbers estimated from the first k steps predict the ones estimated from all 700.

    python -m bench.decay_law
"""

import glob
import json
import pathlib

import numpy as np

from trainer.sketch import fit_decay

SKIP = {"rule_ts_small"}
POWERS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7)


def power_fit(ts, ys):
    """`y = a + b*t**-p` for the best p; linear in (a, b) once p is fixed."""
    ts = np.asarray(ts, dtype=float)
    ys = np.asarray(ys, dtype=float)
    best = None
    floor = float(ys.min())
    for p in POWERS:
        x = np.power(np.maximum(ts, 1.0), -p)
        a_mat = np.stack([np.ones_like(x), x], axis=1)
        (a, b), *_ = np.linalg.lstsq(a_mat, ys, rcond=None)
        a = min(a, floor)
        b = float(x @ (ys - a)) / float(x @ x)
        rmse = float(np.sqrt(np.mean((a + b * x - ys) ** 2)))
        if best is None or rmse < best["rmse"]:
            best = {"p": float(p), "a": float(a), "b": float(b), "rmse": rmse}
    return best


def rows(paths=None):
    out = []
    for path in paths or sorted(glob.glob("logs/rule_*.json")):
        if pathlib.Path(path).stem in SKIP:
            continue
        for rule, runs in json.loads(pathlib.Path(path).read_text(encoding="utf-8"))["runs"].items():
            for r in runs:
                if len(r.get("curve", [])) >= 200:
                    out.append({"file": pathlib.Path(path).stem, "rule": rule, "run": r})
    return out


def law_table(rs, ks=(50, 100, 200, 400)):
    out = []
    for e in rs:
        curve = np.asarray(e["run"]["curve"], dtype=float)
        ts = np.arange(1, curve.size + 1, dtype=float)
        full_e = fit_decay(ts, curve)
        full_p = power_fit(ts, curve)
        row = {
            "file": e["file"],
            "rule": e["rule"],
            "curve_sd": float(np.std(curve)),
            "tau_full": full_e["tau"],
            "rmse_exp": full_e["rmse"],
            "rmse_pow": full_p["rmse"],
            "p_full": full_p["p"],
        }
        for k in ks:
            row[f"tau@{k}"] = fit_decay(ts[:k], curve[:k])["tau"]
            row[f"rmse@{k}"] = fit_decay(ts[:k], curve[:k])["rmse"]
        out.append(row)
    return out


def summary(rows_, ks=(50, 100, 200, 400)):
    print(f"runs {len(rows_)}")
    print(f"  exponential rmse / curve sd : {np.mean([r['rmse_exp'] / r['curve_sd'] for r in rows_]):.4f}")
    print(f"  power-law   rmse / curve sd : {np.mean([r['rmse_pow'] / r['curve_sd'] for r in rows_]):.4f}")
    for k in ks:
        same = np.mean([r[f"tau@{k}"] == r["tau_full"] for r in rows_])
        far = np.mean([abs(np.log2(r[f"tau@{k}"] / r["tau_full"])) for r in rows_])
        print(f"  first {k:3d} steps: tau matches full {100 * same:5.1f}% of runs, mean |log2 tau ratio| {far:.3f}")
    return rows_


def main():
    rs = rows()
    table = law_table(rs)
    summary(table)
    pathlib.Path("logs/decay_law.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    print("wrote logs/decay_law.json")


if __name__ == "__main__":
    main()
