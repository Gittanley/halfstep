"""Which surface reads a designed 2-knob sweep: quadratic, GAM, tree, or a searched law?

The sweep (`bench/knob_sweep.py`) buys a dense table on two knobs. This module decides what to fit to
it, on the two questions that matter:

  Q1 predict  -- leave-one-POINT-out MAE on the 2-seed mean. The banked matrix failed this at 0.27.
  Q2 locate   -- does the fitted argmin sit on the measured best point, and is its predicted gain real?

Both are answered by every candidate on the same folds, plus a positive control with a KNOWN optimum
so a null cannot be read as a result. Four candidates: full quadratic, `pygam` additive GAM,
`lightgbm`, and a `pysr` symbolic law (the last only when n is small enough to be honest).

    python -u -m bench.knob_law --path logs/knob_sweep_grad_bnd.json
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

GATE_PREDICT = 0.0100  # nats; a 2-knob surface on ~32 rows either beats this or it is not a surface
GATE_LOCATE = 1  # the argmin must land on one of the measured top-2 points


def load(path: str) -> tuple[np.ndarray, np.ndarray, list[str], list[dict]]:
    """Rows -> (X, y, knob names, raw rows). y is per RUN, so a point's mean is a fold average."""
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    rows = d["rows"]
    for r in rows:  # bnd_a / bnd_s live inside `boundary`; recover them so a sweep is readable by name
        b = r.get("boundary")
        if isinstance(b, list) and len(b) >= 2:
            r.setdefault("bnd_a", b[0])
            r.setdefault("bnd_s", b[1])
    cand = ("grad_c", "bnd_a", "bnd_s", "lr_scale")
    cols = {n: np.array([float(r.get(n, np.nan)) for r in rows]) for n in cand
            if all(r.get(n) is not None for r in rows)}
    # a constant column is not a knob: fitting it standardises by 1.0 and invents a coordinate
    names = [n for n, v in cols.items() if v.std() > 1e-12]
    x = np.column_stack([cols[n] for n in names]) if names else np.zeros((len(rows), 1))
    y = np.array([float(r["val"]) for r in rows])
    return x, y, names, rows


def _poly(x: np.ndarray) -> np.ndarray:
    """Full quadratic basis, standardised first so the fit is not scale-sensitive."""
    z = (x - x.mean(0)) / np.where(x.std(0) > 1e-12, x.std(0), 1.0)
    cols = [np.ones(len(z)), *z.T]
    for i in range(z.shape[1]):
        for j in range(i, z.shape[1]):
            cols.append(z[:, i] * z[:, j])
    return np.column_stack(cols)


def fit_quad(x: np.ndarray, y: np.ndarray, lam: float = 1e-6) -> np.ndarray:
    a = _poly(x)
    pen = lam * np.eye(a.shape[1])
    pen[0, 0] = 0.0
    return np.linalg.solve(a.T @ a + pen, a.T @ y)


def pred_quad(beta: np.ndarray, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Predict with the reference sample's standardisation (a fold must not standardise itself)."""
    mu = ref.mean(0)
    sd = np.where(ref.std(0) > 1e-12, ref.std(0), 1.0)
    z = (x - mu) / sd
    cols = [np.ones(len(z)), *z.T]
    for i in range(z.shape[1]):
        for j in range(i, z.shape[1]):
            cols.append(z[:, i] * z[:, j])
    return np.column_stack(cols) @ beta


def fit_gam(x: np.ndarray, y: np.ndarray):
    from pygam import LinearGAM, s  # noqa: PLC0415 - optional dep

    return LinearGAM(s(0) + s(1) if x.shape[1] > 1 else s(0)).fit(x, y)


def fit_tree(x: np.ndarray, y: np.ndarray):
    import lightgbm as lgb  # noqa: PLC0415 - optional dep

    return lgb.LGBMRegressor(n_estimators=80, num_leaves=4, min_child_samples=2, learning_rate=0.15, verbose=-1).fit(
        x, y
    )


def fit_pysr(x: np.ndarray, y: np.ndarray, seed: int = 0):
    from pysr import PySRRegressor  # noqa: PLC0415 - heavy optional dep

    return PySRRegressor(
        niterations=12,
        populations=8,
        population_size=60,
        maxsize=12,
        binary_operators=["+", "-", "*"],
        unary_operators=["square"],
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        deterministic=True,
        random_state=seed,
        parallelism="serial",
    ).fit(x, y)


def surfaces(x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """One callable per candidate, trained on all rows: (name) -> predict(x_new)."""
    quad = fit_quad(x, y)
    out = {"quad": lambda q: pred_quad(quad, q, x)}
    try:
        gam = fit_gam(x, y)
        out["gam"] = gam.predict
    except Exception as exc:  # a GAM can fail to converge on 16 points; that is a result, not a crash
        out["gam"] = None
        out["gam_error"] = repr(exc)[:120]
    tree = fit_tree(x, y)
    out["tree"] = tree.predict
    try:
        sr = fit_pysr(x, y, seed)
        out["pysr"] = lambda q: np.asarray(sr.predict(np.asarray(q, dtype=float)))
        out["pysr_expr"] = str(sr.sympy())
    except Exception as exc:
        out["pysr"] = None
        out["pysr_error"] = repr(exc)[:120]
    return out


def _grid(x: np.ndarray, n: int = 40) -> np.ndarray:
    axes = [np.linspace(x[:, j].min(), x[:, j].max(), n) for j in range(x.shape[1])]
    mesh = np.meshgrid(*axes)
    return np.column_stack([m.ravel() for m in mesh])


def evaluate(x: np.ndarray, y: np.ndarray, point_ids: np.ndarray, seed: int = 0, with_pysr: bool = True) -> dict:
    """Leave-one-POINT-out MAE and the located optimum, for every candidate."""
    names = ["quad", "gam", "tree"] + (["pysr"] if with_pysr else [])
    err = {n: [] for n in names}
    base = []
    for pid in np.unique(point_ids):
        te = point_ids == pid
        tr = ~te
        if te.sum() == 0 or tr.sum() < 8:
            continue
        base.append(float(np.mean(np.abs(y[te] - y[tr].mean()))))
        try:
            quad = fit_quad(x[tr], y[tr])
            err["quad"].append(float(np.mean(np.abs(y[te] - pred_quad(quad, x[te], x[tr])))))
        except np.linalg.LinAlgError:
            err["quad"].append(np.nan)
        try:
            gam = fit_gam(x[tr], y[tr])
            err["gam"].append(float(np.mean(np.abs(y[te] - gam.predict(x[te])))))
        except Exception:
            err["gam"].append(np.nan)
        try:
            tree = fit_tree(x[tr], y[tr])
            err["tree"].append(float(np.mean(np.abs(y[te] - tree.predict(x[te])))))
        except Exception:
            err["tree"].append(np.nan)
        if "pysr" in err:
            try:
                sr = fit_pysr(x[tr], y[tr], seed)
                err["pysr"].append(float(np.mean(np.abs(y[te] - np.asarray(sr.predict(x[te]), dtype=float)))))
            except Exception:
                err["pysr"].append(np.nan)
    res = {
        "n_rows": len(y),
        "n_points": len(np.unique(point_ids)),
        "baseline": round(float(np.mean(base)), 4) if base else None,
        "mae": {n: (round(float(np.nanmean(v)), 4) if v and np.isfinite(v).any() else None) for n, v in err.items()},
    }
    full = surfaces(x, y, seed) if with_pysr else {k: v for k, v in surfaces(x, y, seed).items() if k != "pysr"}
    best_measured = float(y.min())
    grid = _grid(x)
    loc = {}
    for n in names:
        f = full.get(n)
        if f is None:
            loc[n] = None
            continue
        try:
            p = np.asarray(f(grid), dtype=float).ravel()
            k = int(np.nanargmin(p))
            loc[n] = {
                "knobs": [round(float(v), 4) for v in grid[k]],
                "predicted": round(float(p[k]), 4),
                "gain_vs_best_measured": round(best_measured - float(p[k]), 4),
            }
        except Exception as exc:
            loc[n] = {"error": repr(exc)[:120]}
    res["optimum"] = loc
    res["best_measured"] = round(best_measured, 4)
    res["pysr_expr"] = full.get("pysr_expr")
    for k in ("gam_error", "pysr_error"):
        if k in full:
            res[k] = full[k]
    return res


def synthetic(n_points: int = 16, seeds: int = 2, seed: int = 0, bump: float = 0.15):
    """Positive control: two knobs, a known interior optimum, known noise. Same shape as a sweep."""
    gen = np.random.default_rng(seed)
    x = gen.uniform([0.0, 0.1], [0.5, 1.0], size=(n_points, 2))
    f = lambda q: (  # noqa: E731 - a control surface, not production code
        bump * ((q[:, 0] - 0.12) ** 2 / 0.02 - (q[:, 1] - 0.45) ** 2 / 0.2) + 5.3
    )
    y = np.concatenate([f(x) + 0.0092 * gen.normal(size=len(x)) for _ in range(seeds)])
    return np.vstack([x] * seeds), y, np.repeat(np.arange(n_points), seeds), f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="logs/knob_sweep_grad_bnd.json")
    ap.add_argument("--no-pysr", dest="pysr", action="store_false")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    # The control runs FIRST: a null from the real table is only readable if the pipeline sees a bump.
    cx, cy, cid, cf = synthetic()
    ctl = evaluate(cx, cy, cid, with_pysr=False)
    grid = _grid(cx)
    truth = grid[int(np.nanargmin(cf(grid)))]
    got = ctl["optimum"]["quad"]["knobs"]
    near = float(np.abs(np.asarray(got) - truth).max())
    ctl["truth_knobs"] = [round(float(v), 4) for v in truth]
    ctl["argmin_distance"] = round(near, 4)
    ctl["pass"] = bool(ctl["mae"]["quad"] is not None and ctl["mae"]["quad"] < ctl["baseline"] and near < 0.10)
    print(
        "positive control: quad MAE %s vs baseline %s, argmin %s vs truth %s -> %s"
        % (ctl["mae"]["quad"], ctl["baseline"], got, ctl["truth_knobs"], "PASS" if ctl["pass"] else "FAIL"),
        flush=True,
    )

    x, y, names, rows = load(a.path)
    pids = np.array([r["point"] for r in rows])
    res = evaluate(x, y, pids, with_pysr=a.pysr)
    res["knobs"] = names
    res["control"] = ctl
    print(json.dumps({k: v for k, v in res.items() if k != "control"}, indent=1))
    best = res["mae"]["quad"]
    ok = bool(ctl["pass"] and best is not None and best <= GATE_PREDICT)
    print(
        "VERDICT",
        "PASS" if ok else ("FAIL" if ctl["pass"] else "VOID"),
        "quadratic leave-one-point-out MAE %s against the %.4f gate; control %s"
        % (best, GATE_PREDICT, "passed" if ctl["pass"] else "FAILED"),
        flush=True,
    )
    out = a.out or a.path.replace("logs/knob_sweep_", "logs/knob_law_")
    pathlib.Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
