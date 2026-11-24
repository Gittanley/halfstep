"""A symbolic law in place of the chooser MLP: can (early curve, setting) -> endpoint be written
as a few terms, and does it beat the measured surrogate (no-diag LOO 0.0250 at K=200)?

The gate is leave-one-SETTING-out, the same protocol the MLP was judged on, so the two numbers
are comparable. Two baselines first, because a law that only re-derives the tail is not a law:
  tail    predict the K-step tail itself (no extrapolation)
  extr    linear extrapolation to the full 700-step horizon from the tail window's slope
Then PySR for the best form; every constant is refit inside each fold, so the LOO number is not
the search's own optimism.

    python -m bench.symbolic_chooser            # baselines + ridge + PySR form
    python -m bench.symbolic_chooser --no-search
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import scipy.optimize as so
import sympy as sp
from pysr import PySRRegressor

from bench.advisor import curve_feats, load

K = 200
STEPS = 700
SETTING = ("rule", "a", "s", "c", "rung")


def feats(row, k=K):
    tail, slope, spread, _ = curve_feats(row["curve"], k)
    return [tail, slope, spread] + [float(row[s]) for s in SETTING]


def targets(rows):
    return np.array([r["target"] for r in rows], dtype=float)


def groups(rows):
    return [tuple(r[s] for s in SETTING) for r in rows]


def loo_ridge(X, y, g):
    """Leave-one-setting-out least squares per fold. lstsq, not a solve: the setting columns are
    collinear (s is zero whenever a is zero), and a normal-equation solve on collinear columns
    produced a 6x worse synthetic LOO than the same fit by lstsq."""
    pred = np.zeros_like(y)
    for key in sorted(set(g)):
        te = np.array([x == key for x in g])
        if te.all() or not te.any():
            continue
        Xtr, ytr = X[~te], y[~te]
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
        coef, *_ = np.linalg.lstsq(A, ytr, rcond=None)
        pred[te] = np.c_[(X[te] - mu) / sd, np.ones(te.sum())] @ coef
    return pred


def baseline_tail(rows):
    return np.array([feats(r)[0] for r in rows])


def baseline_extr(rows, k=K):
    return np.array([feats(r)[0] + feats(r)[1] * (STEPS - k) for r in rows])


def mae(p, y):
    return float(np.mean(np.abs(p - y)))


def search(X, y, niterations=80, maxsize=14):
    """PySR over the whole database, once, for the form. Grouped CV comes from PySR itself."""
    names = ["t", "sl", "sp", "rule", "a", "s", "c", "rung"]
    model = PySRRegressor(
        niterations=niterations,
        populations=8,
        population_size=40,
        maxsize=maxsize,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "log", "exp"],
        constraints={"sqrt": 4, "log": 4, "exp": 3},
        model_selection="best",
        progress=False,
        verbosity=0,
        temp_equation_file=True,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y, variable_names=names)
    return model


def loo_form(X, y, g, expr):
    """LOO-by-setting with the form fixed and its numeric constants refit in each fold.

    Every literal float AND every free symbol outside the feature names is a constant, so the
    same code refits a searched law (literal constants) and a hand-written one (c1, c2, ...).
    """
    syms = sp.symbols("t sl sp rule a s c rung")
    # literals are Numbers, not Symbols: a searched law carries floats, a hand-written one symbols
    consts = sorted(expr.atoms(sp.Float) | (expr.free_symbols - set(syms)), key=str)
    sub = {z: sp.Symbol("k%d" % i) for i, z in enumerate(consts)}
    fn = sp.lambdify([*syms, *[sub[z] for z in consts]], expr.subs(sub), "numpy")
    cols = list(zip(*X, strict=True))
    base = [float(z) if isinstance(z, sp.Float) else 1.0 for z in consts]

    def build(p, rows_sel):
        args = [np.asarray(c, dtype=float)[rows_sel] for c in cols]
        return np.asarray(fn(*args, *p), dtype=float)

    pred = np.zeros_like(y)
    folds = []
    for key in sorted(set(g)):
        te = np.array([x == key for x in g])
        if te.all() or not te.any():
            continue
        tr = ~te
        fit = so.least_squares(lambda p, tr=tr: build(p, tr) - y[tr], np.array(base), max_nfev=400)
        pred[te] = build(fit.x, te)
        folds.append(fit.x)
    if len(folds) > 1:
        spread = np.ptp(np.array(folds), axis=0)
        print("constant spread across folds: %s" % np.array2string(spread, precision=4))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--form", default=None, help="a sympy-parseable law; skips the search")
    ap.add_argument("--k", type=int, default=K)
    a = ap.parse_args()
    rows = [r for r in load() if len(r["curve"]) >= STEPS]
    y, g = targets(rows), groups(rows)
    X = np.array([feats(r, a.k) for r in rows], dtype=float)
    print("%d runs, %d settings, K=%d" % (len(rows), len(set(g)), a.k))
    print("%-18s %8s" % ("predictor", "LOO MAE"))
    print("%-18s %8.4f" % ("tail (naive)", mae(baseline_tail(rows), y)))
    print("%-18s %8.4f" % ("linear extrap", mae(baseline_extr(rows, a.k), y)))
    print("%-18s %8.4f" % ("ols all feats", mae(loo_ridge(X, y, g), y)))
    if a.no_search:
        return
    best = None
    if a.form:
        best = {"complexity": -1, "score": float("nan"), "equation": a.form, "sympy_format": sp.sympify(a.form)}
    if best is None:
        model = search(X, y)
        best = model.get_best()
    print("best form (complexity %d, R2 %.4f):" % (best["complexity"], best["score"]))
    print("  %s" % best["equation"])
    p = loo_form(X, y, g, best["sympy_format"])
    print("%-18s %8.4f" % ("symbolic LOO", mae(p, y)))
    print("%-18s %8.4f" % ("  as a floor: ols", mae(loo_ridge(X, y, g), y)))


if __name__ == "__main__":
    main()
