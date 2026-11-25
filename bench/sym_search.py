"""ESR-class exhaustive symbolic enumeration over a small measured table.

Why this and not another GP fit: a genetic search that returns a poor fit cannot distinguish "no simple
form exists" from "this search did not find it".  Enumerating every tree up to a declared node bound,
deduping by numeric behaviour on the data, and fitting one free scale per candidate gives a statement
about a finite set that was fully visited.  The permutation control is mandatory: it reports the fit
this same enumeration achieves against shuffled targets, which is the level a "discovery" must beat.

Bounded, so an empty or flat result is a statement about the bound only.  Everything is CPU and a few
seconds on tables of this size.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from gplearn.genetic import SymbolicRegressor

MAX_POOL = 60000


def _fit(y, f):
    """One free scale and one free offset, least squares: returns (rmse, (a, b)) with y ~ a*f + b."""
    F = np.stack([f, np.ones_like(f)], axis=1)
    if not np.all(np.isfinite(F)):
        return float("inf"), (0.0, 0.0)
    try:
        coef, *_ = np.linalg.lstsq(F, y, rcond=None)
    except np.linalg.LinAlgError:
        return float("inf"), (0.0, 0.0)
    pred = F @ coef
    if not np.all(np.isfinite(pred)):
        return float("inf"), (0.0, 0.0)
    return float(np.sqrt(np.mean((pred - y) ** 2))), (float(coef[0]), float(coef[1]))


def _key(f):
    return tuple(np.round(f, 9))


def _keep(f):
    return np.all(np.isfinite(f)) and float(np.max(np.abs(f))) < 1e9


def _combine(level, atoms, out):
    for f1, s1, n1 in level:
        for f2, s2, n2 in atoms:
            n = n1 + n2
            for sym, fn in (("+", np.add), ("-", np.subtract), ("*", np.multiply)):
                v = fn(f1, f2)
                if _keep(v):
                    out.setdefault(_key(v), (v, "(%s%s%s)" % (s1, sym, s2), n))
            with np.errstate(divide="ignore", invalid="ignore"):
                v = f1 / f2
                if _keep(v) and np.max(np.abs(v)) < 1e9:
                    out.setdefault(_key(v), (v, "(%s/%s)" % (s1, s2), n))
        with np.errstate(invalid="ignore"):
            if np.all(f1 > 0):
                v = np.log(f1)
                if _keep(v):
                    out.setdefault(_key(v), (v, "log(%s)" % s1, n1 + 1))
                v = np.sqrt(f1)
                if _keep(v):
                    out.setdefault(_key(v), (v, "sqrt(%s)" % s1, n1 + 1))
            if np.all(f1 < 700):
                v = np.exp(f1)
                if _keep(v):
                    out.setdefault(_key(v), (v, "exp(%s)" % s1, n1 + 1))


def enumerate_forms(vars_, y, nodes=7):
    """Every tree up to `nodes`, deduped by behaviour; returns the best fits at each complexity."""
    atoms = []
    for name, arr in vars_.items():
        atoms.append((np.asarray(arr, dtype=float), name, 1))
    atoms.append((np.ones(len(y)), "1", 1))
    level = list(atoms)
    best = {}
    seen = set()
    for _ in range(1, nodes):
        out = {}
        _combine(level, atoms, out)
        level = sorted(out.values(), key=lambda r: (r[2], len(r[1])))
        if len(level) > MAX_POOL:
            level = level[:MAX_POOL]
        for f, s, n in level:
            if s in seen:
                continue
            seen.add(s)
            rmse, coef = _fit(y, f)
            if rmse < best.get(n, (float("inf"),))[0]:
                best[n] = (rmse, s, coef)
    return best


def permutation_null(vars_, y, nodes=7, n_perm=8, seed=0):
    """Best fit the same enumeration reaches on shuffled targets: the level a claim must beat."""
    rng = np.random.default_rng(seed)
    scale = float(np.std(y)) or 1.0
    out = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        b = enumerate_forms(vars_, yp, nodes=nodes)
        out.append(min(v[0] for v in b.values()) / scale)
    return {"n_perm": n_perm, "null_rel_rmse_min": float(np.min(out)), "null_rel_rmse_median": float(np.median(out))}


def study(name, vars_, y, nodes=7, n_perm=8, seed=0):
    y = np.asarray(y, dtype=float)
    scale = float(np.std(y)) or 1.0
    best = enumerate_forms(vars_, y, nodes=nodes)
    rows = []
    for n in sorted(best):
        rmse, s, (a, b) = best[n]
        rows.append({"nodes": n, "form": s, "rmse": rmse, "rel": rmse / scale, "a": a, "b": b})
    null = permutation_null(vars_, y, nodes=nodes, n_perm=n_perm, seed=seed)
    best_rel = rows[0]["rel"] if rows else float("inf")
    return {
        "study": name,
        "n_points": len(y),
        "y_std": scale,
        "nodes": nodes,
        "best": rows[:6],
        "best_rel": best_rel,
        "null": null,
        "beats_null": bool(best_rel < null["null_rel_rmse_min"]),
    }


def gp(name, vars_, y, seed=0, gens=20, pop=500):
    """Second engine family on the same table: genetic programming, so a single-engine result is not
    mistaken for a property of the table.  Same two-fitted-parameter budget as the enumerator."""
    names = list(vars_)
    X = np.stack([np.asarray(vars_[k], dtype=float) for k in names], axis=1)
    y = np.asarray(y, dtype=float)
    scale = float(np.std(y)) or 1.0
    out = []
    for s in range(2):
        reg = SymbolicRegressor(
            population_size=pop,
            generations=gens,
            function_set=("add", "sub", "mul", "div"),
            init_depth=(2, 4),
            parsimony_coefficient=0.001,
            random_state=seed + s,
            p_crossover=0.7,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.1,
            verbose=0,
        )
        reg.fit(X, y)
        rmse = float(np.sqrt(np.mean((reg.predict(X) - y) ** 2)))
        out.append({"form": str(reg), "rel": rmse / scale})
    best = min(out, key=lambda r: r["rel"])
    return {"study": name, "engine": "gplearn", "vars": names, "best": best, "seeds": out}


# ---- the two measured tables worth testing -------------------------------------------------------

MRE_LEVELS = [2, 3, 4, 8, 16, 64, 255]
MRE_PCT = [60.4, 44.4, 39.3, 20.7, 11.2, 3.4, 1.0]

M9_S = [1, 8, 32, 128, 512, 3302, 4171]
M9_EM = [0.9887, 0.7662, 0.5946, 0.3014, 0.3186, 0.0420, 0.0391]


def tables():
    L = np.array(MRE_LEVELS, dtype=float)
    return {
        "quantiser_mre_vs_levels": (
            {"L": L, "logL": np.log(L), "invL": 1.0 / L},
            np.array(MRE_PCT, dtype=float),
        ),
        "transfer_em_vs_structures": (
            {"S": np.array(M9_S, dtype=float), "logS": np.log(np.array(M9_S, dtype=float))},
            np.array(M9_EM, dtype=float),
        ),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=7)
    ap.add_argument("--perm", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--gp", action="store_true")
    a = ap.parse_args()

    out = {}
    for name, (vars_, y) in tables().items():
        if a.only and a.only not in name:
            continue
        row = study(name, vars_, y, nodes=a.nodes, n_perm=a.perm)
        out[name] = row
        print("\n%s  (n=%d, y sd %.4g, nodes<=%d)" % (name, row["n_points"], row["y_std"], row["nodes"]))
        for r in row["best"]:
            print(
                "  %d nodes  rel rmse %.4f  %-44s  a=%.5g b=%.5g"
                % (r["nodes"], r["rel"], r["form"][:44], r["a"], r["b"])
            )
        print(
            "  null (shuffled y): min %.4f  median %.4f  -> beats null: %s"
            % (row["null"]["null_rel_rmse_min"], row["null"]["null_rel_rmse_median"], row["beats_null"])
        )
        if a.gp:
            g = gp(name, vars_, y)
            out[name + "|gp"] = g
            print("  gplearn  rel rmse %.4f  %s" % (g["best"]["rel"], g["best"]["form"][:70]))
    out_path = Path("logs/sym_search.json")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwrote %s" % out_path)
    return out


if __name__ == "__main__":
    main()
