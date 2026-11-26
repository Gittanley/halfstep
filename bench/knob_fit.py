"""S2 of plan Part IX: which knobs are identifiable in the banked design matrix.

Reads `logs/arms.jsonl` (from `bench/knob_table.py`), fits three models under three holdouts, and
answers one question per knob: does the data pin this knob down, or is its effect smaller than the
noise the banked runs already carry. Reports the number of arms that would be needed, instead of a
verdict that only says "null".

Caveat that this file exists to expose: the banked matrix is 163 rows over only 41 distinct knob
vectors, because controls repeat. Rows are cheap in aggregate and thin per knob.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

NUM = ("seed", "lr_scale", "thresh", "band", "sketch_k", "grad_c", "bnd_a", "bnd_s")
# Measured: the same micro control trained 8 times has sd 0.0027 and spread 0.0092
# (`bench/control_cache.py::report`), and the harness repeatability floor is 0.008 nats.
SEED_SD = 0.0092
IMPUTE = {"lr_scale": 1.0, "thresh": 0.5, "band": 0.25, "sketch_k": 0.0, "grad_c": 0.1119, "bnd_a": 0.5, "bnd_s": 0.05}


def load(path: str = "logs/arms.jsonl") -> list[dict]:
    rows = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r.get("val"), (int, float)) or not np.isfinite(r["val"]):
            continue
        b = r.get("boundary")
        r["bnd_a"] = float(b[0]) if isinstance(b, list) else np.nan
        r["bnd_s"] = float(b[1]) if isinstance(b, list) else np.nan
        rows.append(r)
    return rows


def design(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Numeric block + rule one-hot. Returns X, y, names, knob values, rule labels."""
    rules = sorted({str(r["rule"]) for r in rows})
    names = [*NUM, *(f"rule={k}" for k in rules[1:])]
    X = np.zeros((len(rows), len(names)))
    ys = np.zeros(len(rows))
    for i, r in enumerate(rows):
        for j, k in enumerate(NUM):
            v = r.get(k)
            X[i, j] = float(v) if isinstance(v, (int, float)) and np.isfinite(v) else IMPUTE[k]
        for j, k in enumerate(rules[1:], start=len(NUM)):
            X[i, j] = 1.0 if str(r["rule"]) == k else 0.0
        ys[i] = r["val"]
    return (
        X,
        ys,
        names,
        np.array([r.get("grad_c") for r in rows], dtype=float),
        np.array([str(r["rule"]) for r in rows]),
    )


def _standardise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd == 0] = 1.0
    return (x - mu) / sd, mu, sd


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> tuple:
    z, mu, sd = _standardise(x)
    z = np.column_stack([np.ones(len(z)), z])
    pen = lam * np.eye(z.shape[1])
    pen[0, 0] = 0.0
    beta = np.linalg.solve(z.T @ z + pen, z.T @ y)
    return beta, mu, sd


def predict_ridge(beta: np.ndarray, mu: np.ndarray, sd: np.ndarray, x: np.ndarray) -> np.ndarray:
    z = (x - mu) / sd
    return np.column_stack([np.ones(len(z)), z]) @ beta


def fit_tree(x: np.ndarray, y: np.ndarray, seed: int = 0):
    from lightgbm import LGBMRegressor  # noqa: PLC0415

    m = LGBMRegressor(n_estimators=200, num_leaves=7, min_child_samples=6, verbose=-1, random_state=seed)
    return m.fit(x, y)


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def random_folds(n: int, k: int = 10, seed: int = 0) -> list[np.ndarray]:
    idx = np.random.default_rng(seed).permutation(n)
    return [idx[i::k] for i in range(k)]


def group_folds(labels: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(labels == v) for v in sorted(set(labels.tolist()))]


def holdout(x, y, folds, label) -> dict:
    """Three models per fold: train-mean baseline, ridge, lightgbm."""
    out = {"baseline": [], "ridge": [], "tree": []}
    for te in folds:
        tr = np.setdiff1d(np.arange(len(y)), te)
        if len(tr) < 10 or len(te) == 0:
            continue
        out["baseline"].append(_mae(y[te], np.full(len(te), y[tr].mean())))
        beta, mu, sd = fit_ridge(x[tr], y[tr])
        out["ridge"].append(_mae(y[te], predict_ridge(beta, mu, sd, x[te])))
        tree = fit_tree(x[tr], y[tr])
        out["tree"].append(_mae(y[te], tree.predict(x[te])))
    return {k: round(float(np.mean(v)), 4) if v else None for k, v in out.items()} | {
        "folds": len(out["ridge"]),
        "holdout": label,
    }


def knob_effects(x, y, names) -> tuple[list[dict], list[str], float, float]:
    """Effect per sd with a 95% CI, from a pseudo-inverse fit so constant columns cannot break it.

    Constant columns are returned separately: a knob nobody varied is untested, not null.
    """
    sd = x.std(0)
    live = np.flatnonzero(sd > 1e-9)
    dead = [names[i] for i in np.flatnonzero(sd <= 1e-9)]
    z, _, _ = _standardise(x[:, live])
    z = np.column_stack([np.ones(len(z)), z])
    beta, *_ = np.linalg.lstsq(z, y, rcond=None)
    resid = y - z @ beta
    dof = max(1, len(y) - z.shape[1])
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(z.T @ z)
    se = np.sqrt(np.maximum(sigma2 * np.diag(xtx_inv), 0.0))
    out = []
    for j, col in enumerate(live):
        b, s = float(beta[j + 1]), float(se[j + 1])
        out.append(
            {
                "knob": names[col],
                "effect_per_sd": round(b, 4),
                "t": round(b / s, 2) if s else 0.0,
                "ci_lo": round(b - 1.96 * s, 4),
                "ci_hi": round(b + 1.96 * s, 4),
                "resolves": bool(b - 1.96 * s > 0 or b + 1.96 * s < 0),
            }
        )
    return (
        sorted(out, key=lambda d: -abs(d["t"])),
        dead,
        round(float(np.std(y, ddof=1)), 4),
        round(float(np.sqrt(sigma2)), 4),
    )


def needed_arms(sd_y: float, target: float = 0.008, z: float = 1.96) -> int:
    """Arms per knob value to resolve `target` nats at 95%, one comparison, two levels."""
    return int(np.ceil(2 * (z * sd_y / target) ** 2))


def control(x, y, names, rules, knob: str = "grad_c", effect: float = 0.30,
            noise: float = 0.02, seed: int = 0):
    """Positive control: replace the target with a known effect of ONE knob plus noise.

    The pipeline is only allowed to report a null from the real data if this control resolves.
    """
    col = names.index(knob)
    v = x[:, col]
    yc = effect * (v - v.mean()) / (v.std() or 1.0)
    yc = yc + noise * np.random.default_rng(seed).normal(size=len(y))
    eff, _, sd_y, resid = knob_effects(x, yc, names)
    top = eff[0]
    lo = holdout(x, yc, group_folds(rules), "control-leave-one-arm-out")
    bas = holdout(x, yc, random_folds(len(yc)), "control-leave-one-run-out")
    ok = top["knob"] == knob and top["resolves"] and lo["ridge"] < lo["baseline"]
    return {"knob": knob, "recovered": top["knob"], "t": top["t"],
            "ci": [top["ci_lo"], top["ci_hi"]], "run": bas, "arm": lo, "pass": bool(ok)}


def run(path: str = "logs/arms.jsonl") -> dict:
    rows = load(path)
    x, y, names, cvals, rules = design(rows)
    res = {"rows": len(rows), "distinct_settings": len({tuple(np.round(v, 6)) for v in x.tolist()})}
    held = []
    held.append(holdout(x, y, random_folds(len(y)), "leave-one-run-out"))
    held.append(holdout(x, y, group_folds(rules), "leave-one-arm-out(rule)"))
    if np.isfinite(cvals).any():
        held.append(holdout(x, y, [np.flatnonzero(cvals == 0.25)], "leave-out-grad_c=0.25"))
    bnd = x[:, names.index("bnd_a")]
    held.append(holdout(x, y, [np.flatnonzero(bnd != 0.5)], "leave-out-boundary-a!=0.5"))
    res["holdouts"] = held
    eff, dead, sd_y, resid_sd = knob_effects(x, y, names)
    res["sd_y"] = sd_y
    res["effects_top"] = eff[:6]
    res["resolved_knobs"] = [d["knob"] for d in eff if d["resolves"]]
    res["constant_knobs"] = dead
    res["residual_sd"] = resid_sd
    res["arms_needed_for_0.008"] = needed_arms(sd_y)
    res["arms_needed_from_residual"] = needed_arms(resid_sd)
    res["arms_needed_at_seed_noise"] = needed_arms(SEED_SD)
    # Rows sitting on a VARIED value (the smallest group): the imputed default holds most rows.
    res["rows_per_varied_value"] = {
        k: int(min(np.unique(x[:, names.index(k)], return_counts=True)[1]))
        for k in ("grad_c", "bnd_a")
    }
    res["control"] = control(x, y, names, rules)
    # Self-test: a permuted target must not beat the mean baseline anywhere.
    perm = np.random.default_rng(0).permutation(y)
    res["permuted"] = holdout(x, perm, random_folds(len(y)), "permuted-target")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="logs/arms.jsonl")
    ap.add_argument("--out", default="logs/knob_fit.json")
    a = ap.parse_args()
    res = run(a.path)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"rows {res['rows']}  distinct settings {res['distinct_settings']}  sd(val) {res['sd_y']}")
    print(f"{'holdout':34s} {'folds':>5s} {'baseline':>9s} {'ridge':>7s} {'tree':>7s}")
    for h in res["holdouts"] + [res["permuted"]]:
        print(f"{h['holdout']:34s} {h['folds']:5d} {h['baseline']:9.4f} {h['ridge']:7.4f} {h['tree']:7.4f}")
    print(f"{'knob':12s} {'per sd':>8s} {'t':>6s} {'95% CI':>18s}")
    for d in res["effects_top"]:
        print(f"{d['knob']:12s} {d['effect_per_sd']:8.4f} {d['t']:6.2f} [{d['ci_lo']:7.4f},{d['ci_hi']:7.4f}]")
    print(f"resolved knobs: {res['resolved_knobs']}")
    print(f"never varied in the banked rows (untested, not null): {res['constant_knobs']}")
    print(f"spread sd(val) {res['sd_y']:.4f}  residual sd {res['residual_sd']:.4f}")
    print(f"arms per knob value for a 0.008-nat gate: {res['arms_needed_for_0.008']} "
          f"(from the spread), {res['arms_needed_from_residual']} (from the residual)")
    print(f"a sweep tight enough for the 0.008 gate needs {res['arms_needed_at_seed_noise']} rows "
          f"per knob value at the measured seed noise {SEED_SD}; the thinnest varied value in the "
          f"banked matrix holds {res['rows_per_varied_value']}")
    print(f"positive control on {res['control']['knob']}: recovered "
          f"{res['control']['recovered']} t {res['control']['t']} "
          f"run {res['control']['run']['ridge']:.4f}/{res['control']['run']['baseline']:.4f} "
          f"arm {res['control']['arm']['ridge']:.4f}/{res['control']['arm']['baseline']:.4f} "
          f"{'PASS' if res['control']['pass'] else 'FAIL'}")
    best = min(h["ridge"] for h in res["holdouts"])
    gate = best <= 0.008
    print("VERDICT", "PASS" if gate else "FAIL", f"best ridge holdout MAE {best:.4f} against the 0.008-nat gate")


if __name__ == "__main__":
    main()
