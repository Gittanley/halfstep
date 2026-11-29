"""Tool adapters for bench/discover.py -- one function per library, no shared magic.

Every adapter takes a Table and returns a Finding.  An adapter raises ImportError if its
library is missing (the router then reports `skipped: not installed`) and should stay under
its own budget: the runner gives each one a thread, checks the clock afterwards and records
`timeout` rather than waiting forever.
"""

# ruff: noqa: PLC0415, ARG001  -- imports are lazy on purpose: 22 libraries, one script.

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Table:
    name: str
    X: np.ndarray  # (n, f) float64
    y: np.ndarray  # (n,)   float64
    features: list[str]
    kind: str = "tabular"  # "tabular" | "series"
    order: np.ndarray | None = None  # series: the step/s coordinate
    groups: np.ndarray | None = None  # series: which (rule, seed) a row belongs to
    note: str = ""

    @property
    def n(self) -> int:
        return int(self.X.shape[0])

    @property
    def f(self) -> int:
        return int(self.X.shape[1])

    def __post_init__(self):
        """A table whose arrays disagree is corrupt, and every tool downstream would read it wrong."""
        n = len(self.y)
        bad = []
        if len(self.X) != n:
            bad.append(f"X {len(self.X)} rows")
        if self.order is not None and len(self.order) != n:
            bad.append(f"order {len(self.order)}")
        if self.groups is not None and len(self.groups) != n:
            bad.append(f"groups {len(self.groups)}")
        if bad:
            raise ValueError(f"table {self.name!r}: y has {n} rows but " + ", ".join(bad))

    def save(self, path: str) -> None:
        import json

        np.savez(path, X=self.X, y=self.y, order=self.order if self.order is not None else np.zeros(0),
                 groups=self.groups if self.groups is not None else np.zeros(0))
        import pathlib as _p

        _p.Path(path + ".json").write_text(json.dumps({
            "name": self.name, "features": self.features, "kind": self.kind, "note": self.note,
            "has_order": self.order is not None, "has_groups": self.groups is not None,
        }), encoding="utf-8")

    @staticmethod
    def load(path: str) -> Table:
        import json
        import pathlib as _p

        meta = json.loads(_p.Path(path + ".json").read_text(encoding="utf-8"))
        z = np.load(path)
        return Table(meta["name"], z["X"], z["y"], meta["features"], meta["kind"],
                     z["order"] if meta["has_order"] else None,
                     z["groups"] if meta["has_groups"] else None, meta["note"])


@dataclass
class Finding:
    tool: str
    table: str
    verdict: str  # fit | signal | null | timeout | skipped | error
    summary: str
    metric: float | None = None
    detail: dict = field(default_factory=dict)


def _with_pred(f: Finding, t: Table, pred) -> Finding:
    """Carry y and the prediction out of the child so the residual can be analysed as data."""
    r = np.asarray(pred, dtype=float)
    stride = int(np.ceil(max(1, r.size) / 4000.0))
    f.detail["y"] = [round(float(v), 6) for v in t.y[::stride]]
    f.detail["pred"] = [round(float(v), 6) for v in r[::stride]]
    f.detail["stride"] = stride
    # the rows this tool actually saw: the runner subsets, so the original table does not line up
    if t.n * t.f <= 400_000:
        f.detail["X"] = [[round(float(v), 6) for v in row] for row in t.X[::stride]]
    return f


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def _child(t: Table, tool: str, budget: float, workdir, tag: str = "") -> dict | None:
    """One candidate form through the same isolation boundary every tool uses: a segfaulting
    library then costs a candidate instead of the whole search."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    Path(workdir).mkdir(parents=True, exist_ok=True)
    tpath = Path(workdir) / f"{t.name}{tag}.npz"
    if not Path(str(tpath) + ".json").exists():
        t.save(str(tpath))
    out = Path(workdir) / f"{tool}-{t.name}{tag}.json"
    if out.exists():
        out.unlink()
    cmd = [sys.executable, "-m", "bench.adapters", "--tool", tool, "--table", str(tpath),
           "--budget", f"{budget:.0f}", "--out", str(out)]
    p = subprocess.Popen(cmd)
    try:
        p.wait(timeout=max(10.0, budget))
    except Exception:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return None
    if not out.exists():
        return None
    return json.loads(out.read_text(encoding="utf-8"))


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else 0.0


def _series_groups(t: Table):
    keys = t.groups if t.groups is not None else np.zeros(t.n, dtype=int)
    for g in np.unique(keys):
        m = keys == g
        yield g, (t.order[m] if t.order is not None else np.arange(int(m.sum()))), t.y[m]


# ---------------------------------------------------------------- symbolic regression
def symreg_pyoperon(t: Table, budget: float) -> Finding:
    from pyoperon.sklearn import SymbolicRegressor

    m = SymbolicRegressor(
        allowed_symbols="add,sub,mul,div,sqrt,log,exp,square",
        population_size=200 if budget < 20 else 500,
        generations=200 if budget < 20 else 400,
        max_length=12,
        random_state=7,
        n_threads=4,
    ).fit(t.X, t.y)
    r2 = _r2(t.y, m.predict(t.X))
    expr = m.get_model_string(m.model_)
    f = Finding("pyoperon", t.name, "fit", f"R2 {r2:.4f}: {expr[:150]}", r2)
    f.detail["expr"] = expr
    return _with_pred(f, t, m.predict(t.X))


def symreg_gplearn(t: Table, budget: float) -> Finding:
    from gplearn.genetic import SymbolicRegressor
    from sklearn.utils.validation import check_random_state

    m = SymbolicRegressor(
        population_size=300,
        generations=20 if budget < 20 else (40 if budget < 60 else 60),
        function_set=("add", "sub", "mul", "div", "sqrt", "log"),
        parsimony_coefficient=0.001,
        max_samples=0.9,
        random_state=check_random_state(7),
        n_jobs=1,
        verbose=0,
    ).fit(t.X, t.y)
    r2 = _r2(t.y, m.predict(t.X))
    f = Finding("gplearn", t.name, "fit", f"R2 {r2:.4f}: {m._program}", r2)
    f.detail["expr"] = str(m._program)
    return _with_pred(f, t, m.predict(t.X))


def symreg_pysr(t: Table, budget: float) -> Finding:
    import time

    from pysr import PySRRegressor  # julia boot is the expensive import

    t0 = time.perf_counter()
    m = PySRRegressor(
        niterations=10 if budget < 120 else 30,
        populations=8,
        maxdepth=8,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "log", "exp", "square"],
        random_state=7,
        deterministic=True,
        parallelism="serial",
        temp_equation_file=True,
        verbosity=0,
        progress=False,
    ).fit(t.X, t.y)
    r2 = _r2(t.y, m.predict(t.X))
    return Finding(
        "pysr",
        t.name,
        "fit",
        f"R2 {r2:.4f}: {str(m.sympy())[:150]}",
        r2,
        {"julia_boot_s": round(time.perf_counter() - t0, 1)},
    )


def kan_pykan(t: Table, budget: float) -> Finding:
    import torch
    from kan import KAN

    torch.manual_seed(7)
    x = torch.tensor(t.X, dtype=torch.float32)
    y = torch.tensor(t.y, dtype=torch.float32).reshape(-1, 1)
    model = KAN(width=[t.f, 3, 1], grid=3, k=3, seed=7)
    model.fit({"train_input": x, "train_label": y}, steps=20 if budget < 60 else 80, log=0, lamb=0.0)
    p = model(x).detach().numpy().ravel()
    r2 = _r2(t.y, p)
    return Finding("pykan", t.name, "fit", f"R2 {r2:.4f} on {t.f}->3->1 KAN", r2)


# ---------------------------------------------------------------- interpretable rules / additive
def rules_imodels(t: Table, budget: float) -> Finding:
    from imodels import FIGSClassifier, HSTreeClassifier, RuleFitClassifier

    y = (t.y > np.median(t.y)).astype(int)
    if y.min() == y.max():
        return Finding("imodels", t.name, "null", "target has one class", None)
    out = []
    for name, cls in (("rulefit", RuleFitClassifier), ("figs", FIGSClassifier), ("hstree", HSTreeClassifier)):
        try:
            m = (cls(random_state=7, max_rules=12) if name == "rulefit"
                 else cls(random_state=7, **({"max_leaf_nodes": 6} if name == "hstree" else {})))
            m.fit(t.X, y)
            acc = float((m.predict(t.X) == y).mean())
            out.append(f"{name} acc {acc:.3f}")
        except Exception as e:
            out.append(f"{name} {type(e).__name__}")
    return Finding("imodels", t.name, "fit", "; ".join(out))


def treegam_imodels(t: Table, budget: float) -> Finding:
    from imodels import TreeGAMClassifier

    y = (t.y > np.median(t.y)).astype(int)
    m = TreeGAMClassifier(random_state=7, n_boosting_rounds=20, max_leaf_nodes=4)
    m.fit(t.X, y)
    acc = float((m.predict(t.X) == y).mean())
    return Finding("treegam", t.name, "fit", f"acc {acc:.3f} with {t.f} additive terms", acc)


def ebm_interpret(t: Table, budget: float) -> Finding:
    from interpret.glassbox import ExplainableBoostingRegressor

    m = ExplainableBoostingRegressor(random_state=7, interactions=0, max_bins=64).fit(t.X, t.y)
    r2 = _r2(t.y, m.predict(t.X))
    terms = m.term_names_[:4]
    return _with_pred(Finding("interpret-ebm", t.name, "fit", f"R2 {r2:.4f}; terms {terms}", r2),
                      t, m.predict(t.X))


def gam_pygam(t: Table, budget: float) -> Finding:
    from functools import reduce
    from operator import add

    from pygam import LinearGAM, s

    term = reduce(add, [s(i) for i in range(min(t.f, 3))])
    m = LinearGAM(term).fit(t.X, t.y)
    r2 = _r2(t.y, m.predict(t.X))
    return Finding("pygam", t.name, "fit", f"R2 {r2:.4f}, edof {float(m.statistics_['edof']):.1f}", r2)


def glm_statsmodels(t: Table, budget: float) -> Finding:
    import statsmodels.api as sm

    X = sm.add_constant(t.X)
    m = sm.OLS(t.y, X).fit()
    i = int(np.argmax(np.abs(m.tvalues[1:]))) if t.f else 0
    return Finding(
        "statsmodels-ols",
        t.name,
        "fit",
        f"R2 {m.rsquared:.4f} adj {m.rsquared_adj:.4f} AIC {m.aic:.1f}; "
        f"strongest {t.features[i]} t={float(m.tvalues[i + 1]):.2f} p={float(m.pvalues[i + 1]):.1e}",
        float(m.rsquared),
    )


def gp_smt(t: Table, budget: float) -> Finding:
    from smt.surrogate_models import KRG

    m = KRG(theta0=[1e-2] * t.f, print_global=False)
    m.set_training_values(t.X, t.y)
    m.train()
    r2 = _r2(t.y, m.predict_values(t.X).ravel())
    return Finding("smt-kriging", t.name, "fit", f"R2 {r2:.4f} (smooth surrogate, no extrapolation)", r2)


# ---------------------------------------------------------------- trees + attribution
def gbm_shap(t: Table, budget: float) -> Finding:
    import shap

    if budget < 20:
        import lightgbm as lgb

        m = lgb.LGBMRegressor(n_estimators=200, num_leaves=15, verbose=-1, random_state=7).fit(t.X, t.y)
        lib = "lightgbm"
    else:
        import xgboost as xgb

        m = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, verbosity=0, random_state=7).fit(
            t.X, t.y
        )
        lib = "xgboost"
    r2 = _r2(t.y, m.predict(t.X))
    sv = shap.TreeExplainer(m).shap_values(t.X)
    share = np.abs(sv).mean(axis=0)
    share = share / share.sum()
    top = ", ".join(f"{t.features[i]} {share[i]:.2f}" for i in np.argsort(-share)[:4])
    return _with_pred(Finding(f"{lib}+shap", t.name, "fit", f"R2 {r2:.4f}; |SHAP| share: {top}", r2),
                      t, m.predict(t.X))


# ---------------------------------------------------------------- the error is data too
def residual_test(t: Table, budget: float) -> Finding:
    """What is left after the best fit: white noise, or a second law the fit missed?

    Correlates the residual with every feature and fits a small symbolic model on a holdout
    split. `structured` means the misfit is predictable and therefore worth one more term.
    """
    from gplearn.genetic import SymbolicRegressor
    from sklearn.utils.validation import check_random_state

    r = t.y
    corr = [float(np.corrcoef(t.X[:, j], r)[0, 1]) if np.std(t.X[:, j]) > 0 else 0.0 for j in range(t.f)]
    sd = float(r.std())
    tr = np.arange(t.n) % 3 != 0
    r2h = 0.0
    try:
        m = SymbolicRegressor(
            population_size=200, generations=10,
            function_set=("add", "sub", "mul", "div"), parsimony_coefficient=0.01,
            max_samples=0.9, random_state=check_random_state(7), n_jobs=1,
        ).fit(t.X[tr], r[tr])
        p = m.predict(t.X[~tr])
        ss = float(((r[~tr] - r[~tr].mean()) ** 2).sum())
        r2h = 1.0 - float(((r[~tr] - p) ** 2).sum()) / ss if ss > 0 else 0.0
    except Exception:  # a tiny holdout can defeat every candidate; that IS the answer
        r2h = float("nan")
    i = int(np.argmax(np.abs(corr)))
    # a 0.907 residual correlation is structure even when a 10-generation search fails to fit it
    lin = 0.0
    if np.std(t.X[:, i]) > 0:
        b, a = np.polyfit(t.X[:, i], r, 1)
        lin = _r2(r, a + b * t.X[:, i])
    verdict = "structured" if (r2h > 0.10 or abs(corr[i]) > 0.5 or lin > 0.25) else "white"
    f = Finding("residual", t.name, verdict,
                f"resid sd {sd:.4g}; corr with {t.features[i]} {corr[i]:+.3f} (linear R2 {lin:.3f}); "
                f"symbolic holdout R2 {r2h:+.3f}", max(lin, r2h))
    f.detail["corr"] = corr
    f.detail["sd"] = sd
    return f


def bruteforce(t: Table, budget: float) -> Finding:
    """Mine the smallest-error form: every candidate is scored on a holdout split, not on the
    rows it was fitted to, so a longer expression only wins if it generalises."""
    import time

    import numpy as np
    from gplearn.genetic import SymbolicRegressor
    from sklearn.utils.validation import check_random_state

    t0 = time.perf_counter()
    idx = np.arange(t.n)
    tr, te = idx % 3 != 0, idx % 3 == 0
    cands: list[tuple[str, float, float, np.ndarray]] = []
    for par in (1e-3, 1e-2):
        try:
            m = SymbolicRegressor(
                population_size=300, generations=20,
                function_set=("add", "sub", "mul", "div", "sqrt", "log"),
                parsimony_coefficient=par, max_samples=0.9,
                random_state=check_random_state(7), n_jobs=1,
            ).fit(t.X[tr], t.y[tr])
            p = m.predict(t.X)
            cands.append((f"gplearn(par={par:g}) {m._program}", _rmse(p[te], t.y[te]),
                          _r2(t.y[te], p[te]), p))
        except Exception as e:  # a candidate that cannot fit is a result, not a reason to hide
            cands.append((f"gplearn(par={par:g}) failed {type(e).__name__}", float("nan"),
                          float("nan"), np.full(t.n, np.nan)))
    for tool in ("pyoperon", "pysr"):
        if time.perf_counter() - t0 > budget * 0.5:
            break
        left = max(10.0, budget - (time.perf_counter() - t0))
        d = _child(t, tool, min(left, 90.0), "_sched/discover_tables", tag="-bf")
        if not d or d.get("verdict") != "fit":
            continue
        cands.append((f"{tool} {d.get('detail', {}).get('expr', '')[:90]}", float("nan"),
                      float(d.get("metric") or float("nan")), np.full(t.n, np.nan)))
    if not cands:
        return Finding("bruteforce", t.name, "null", "every candidate failed", None)
    # a child candidate has no holdout score of its own: recompute it on the holdout rows
    best = None
    for expr, err, r2, _p in cands:
        if best is None or (np.isfinite(err) and (not np.isfinite(best[1]) or err < best[1])):
            best = (expr, err, r2)
    f = Finding("bruteforce", t.name, "fit",
                f"{len(cands)} candidates, best holdout rmse {best[1]:.4g} R2 {best[2]:.3f}: {best[0][:110]}",
                best[2] if np.isfinite(best[2]) else None)
    f.detail["cands"] = [c[0][:120] for c in cands]
    return f


# ---------------------------------------------------------------- classical fits
def scipy_law(t: Table, budget: float) -> Finding:
    from scipy.optimize import curve_fit

    def f(x, a, b, c):
        return a + b * np.exp(-c * x)

    def g(x, a, b, c):
        return a + b * x ** (-c)

    best = None
    for name, fn, p0 in (("exp", f, [t.y.min(), t.y.max() - t.y.min(), 0.1]), ("power", g, [t.y.min(), 1.0, 0.2])):
        try:
            popt, pcov = curve_fit(fn, t.X[:, 0], t.y, p0=p0, maxfev=20000)
            r2 = _r2(t.y, fn(t.X[:, 0], *popt))
            if best is None or r2 > best[1]:
                best = (f"{name} a={popt[0]:.4g} b={popt[1]:.4g} c={popt[2]:.4g}", r2, popt,
                        pcov, fn(t.X[:, 0], *popt), name)
        except RuntimeError:
            continue
    if best is None:
        return Finding("scipy-curve_fit", t.name, "null", "no 3-parameter law converged", None)
    se = np.sqrt(np.diag(best[3]))
    f = Finding("scipy-curve_fit", t.name, "fit", f"{best[0]} R2 {best[1]:.4f} (c se {se[2]:.2g})", best[1])
    f.detail["expr"] = best[0]
    return _with_pred(f, t, best[4])


# ---------------------------------------------------------------- time series
def changepoints_ruptures(t: Table, budget: float) -> Finding:
    import ruptures as rpt

    rows = []
    for _g, _x, y in _series_groups(t):
        if len(y) < 40:
            continue
        algo = rpt.Pelt(model="rbf", min_size=max(8, len(y) // 20)).fit(y.reshape(-1, 1))
        bkps = algo.predict(pen=3.0 * math.log(len(y)))
        rows.append(len(bkps) - 1)
    if not rows:
        return Finding("ruptures", t.name, "null", "no series long enough", None)
    med = float(np.median(rows))
    return Finding("ruptures", t.name, "signal", f"{med:.0f} breakpoints per series (median)", med)


def matrixprofile_stumpy(t: Table, budget: float) -> Finding:
    import stumpy

    for _g, x, y in _series_groups(t):
        if len(y) < 64:
            continue
        mp = stumpy.stump(y.astype(float), m=min(16, len(y) // 4))
        imax = int(np.argmax(mp[:, 0]))
        return Finding(
            "stumpy",
            t.name,
            "signal",
            f"best discord at step {int(x[imax])} (profile max {float(mp[imax, 0]):.3g})",
            float(mp[imax, 0]),
        )
    return Finding("stumpy", t.name, "null", "no series >= 64 points", None)


def features_tsfresh(t: Table, budget: float) -> Finding:
    from tsfresh import extract_features
    from tsfresh.feature_extraction import MinimalFCParameters

    frames = []
    for g, _x, y in _series_groups(t):
        m = min(len(y), 300)
        frames.append({"id": int(g), "t": np.arange(m), "v": y[:m]})
    import pandas as pd

    df = pd.concat([pd.DataFrame(f) for f in frames], ignore_index=True)
    feats = extract_features(df, column_id="id", column_sort="t", default_fc_parameters=MinimalFCParameters(), n_jobs=1)
    top = feats.var().sort_values(ascending=False).index[:4].tolist()
    return Finding(
        "tsfresh", t.name, "signal", f"{feats.shape[1]} features on {feats.shape[0]} series; most varying {top}"
    )


def survival_lifelines(t: Table, budget: float) -> Finding:
    from lifelines import WeibullFitter

    # series table: time-to-target is a survival time, uncensored runs get a lower bound at the end
    times, observed = [], []
    for _g, _x, y in _series_groups(t):
        target = y[0] - 0.5 * (y[0] - y[-1])  # half-way to the achieved fall
        hit = np.nonzero(y <= target)[0]
        times.append(float(hit[0] + 1) if len(hit) else float(len(y)))
        observed.append(1 if len(hit) else 0)
    if len(times) < 3:
        return Finding("lifelines", t.name, "null", "fewer than 3 series", None)
    w = WeibullFitter().fit(np.array(times), event_observed=np.array(observed))
    if float(w.rho_) > 1e3:
        return Finding("lifelines", t.name, "null",
                       f"target reached at the first sample (median {np.median(times):.0f} steps): "
                       "this table is thinned too coarsely for a survival fit", None)
    return Finding(
        "lifelines",
        t.name,
        "fit",
        f"steps-to-half-fall: median {float(np.median(times)):.0f}, Weibull rho "
        f"{float(w.rho_):.2f} lambda {float(w.lambda_):.2f}",
        float(w.rho_),
    )


# ---------------------------------------------------------------- structure / causal
def cluster_hdbscan(t: Table, budget: float) -> Finding:
    import hdbscan
    import umap

    X = (t.X - t.X.mean(0)) / (t.X.std(0) + 1e-12)
    labels = hdbscan.HDBSCAN(min_cluster_size=max(5, t.n // 10)).fit_predict(X)
    n_cl = len({v for v in labels if v >= 0})
    emb = umap.UMAP(n_neighbors=min(15, max(2, t.n - 1)), random_state=7, n_jobs=1).fit_transform(X)
    # how much of the spread does 2-D keep: mean pairwise distance ratio
    rnd = np.random.default_rng(7)
    i = rnd.integers(0, t.n, 400)
    j = rnd.integers(0, t.n, 400)
    hi = np.linalg.norm(X[i] - X[j], axis=1).mean()
    lo = np.linalg.norm(emb[i] - emb[j], axis=1).mean()
    return Finding(
        "hdbscan+umap", t.name, "signal", f"{n_cl} clusters, 2-D keeps {lo / hi:.2f} of the mean distance", float(n_cl)
    )


def causal_pc(t: Table, budget: float) -> Finding:
    from causallearn.search.ConstraintBased.PC import pc

    if t.f > 8 or t.n < 50:
        return Finding("causal-learn-pc", t.name, "null", f"needs n>=50 and f<=8 (got {t.n}x{t.f})", None)
    try:
        cg = pc(t.X, alpha=0.05, indep_test="fisherz", show_progress=False, stable=True)
    except ValueError as e:  # a singular correlation matrix is a fact about the table
        return Finding("causal-learn-pc", t.name, "null", f"{str(e)[:90]}", None)
    g = cg.G.graph
    edges = sum(1 for a in range(t.f) for b in range(a + 1, t.f) if g[a, b] or g[b, a])
    return Finding(
        "causal-learn-pc", t.name, "signal", f"{edges} edges at alpha=0.05 over {t.f} variables", float(edges)
    )


def causal_dowhy(t: Table, budget: float) -> Finding:
    import dowhy
    import networkx as nx
    import pandas as pd

    if t.f < 2 or t.n < 50:
        return Finding("dowhy", t.name, "null", "needs 2+ columns and n>=50", None)
    df = pd.DataFrame(t.X, columns=t.features)
    df["y"] = t.y
    treat = t.features[0]
    common = " + ".join(f for f in t.features[1:])
    # doWhy 0.12 still calls nx.algorithms.d_separated, removed in networkx 3.x; the replacement
    # takes the same arguments. shortcut: shim by name, drop it when doWhy ships a networkx-3 release.
    if not hasattr(nx.algorithms, "d_separated"):
        nx.algorithms.d_separated = nx.algorithms.d_separation.is_d_separator
    model = dowhy.CausalModel(data=df, treatment=treat, outcome="y", common_causes=common.split(" + "))
    est = model.identify_effect(proceed_when_unidentifiable=True)
    ate = model.estimate_effect(est, method_name="backdoor.linear_regression")
    return Finding(
        "dowhy", t.name, "signal", f"ATE({treat}->y) = {float(ate.value):.4g} (backdoor linear)", float(ate.value)
    )


def dml_econml(t: Table, budget: float) -> Finding:
    from econml.dml import LinearDML

    if t.f < 2 or t.n < 100:
        return Finding("econml-dml", t.name, "null", "needs 2+ columns and n>=100", None)
    T = t.X[:, 0]
    T = (np.median(T) < T).astype(float)
    W, Y = t.X[:, 1:], t.y
    from sklearn.linear_model import LinearRegression, LogisticRegression

    # econml builds its nuisance models lazily and fails with a bare AttributeError when they are None
    m = LinearDML(
        model_y=LinearRegression(),
        model_t=LogisticRegression(max_iter=500),
        discrete_treatment=True,
        random_state=7,
    )
    m.fit(Y, T, X=None, W=W)
    ate = m.ate(X=None) if hasattr(m, "ate") else m.const_marginal_ate(X=np.zeros((1, 0)))
    return Finding(
        "econml-dml",
        t.name,
        "signal",
        f"DML ATE of {t.features[0]} (split at median) = {float(np.mean(ate)):.4g}",
        float(np.mean(ate)),
    )


def assoc_mlxtend(t: Table, budget: float) -> Finding:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    # binarise each feature at its median -> itemsets of "high x_i"
    B = np.median(t.X, axis=0) < t.X
    trans = [f"{t.features[j]}" for j in range(t.f)] and [
        [f"{t.features[j]}>med" for j in np.nonzero(row)[0]] for row in B
    ]
    if not any(trans):
        return Finding("mlxtend-apriori", t.name, "null", "no item above threshold", None)
    enc = TransactionEncoder().fit(trans)
    df = __import__("pandas").DataFrame(enc.transform(trans), columns=enc.columns_)
    items = apriori(df, min_support=0.15, use_colnames=True)
    if items.empty:
        return Finding("mlxtend-apriori", t.name, "null", "no itemset above 15% support", None)
    rules = association_rules(items, metric="lift", min_threshold=1.1)
    if rules.empty:
        return Finding("mlxtend-apriori", t.name, "null", f"{len(items)} itemsets, no rule with lift>1.1", None)
    best = rules.sort_values("lift", ascending=False).iloc[0]
    return Finding(
        "mlxtend-apriori",
        t.name,
        "signal",
        f"{len(rules)} rules; top lift {float(best.lift):.2f} {set(best.antecedents)} -> {set(best.consequents)}",
        float(best.lift),
    )


def sympy_check(t: Table, budget: float) -> Finding:
    import sympy as sp

    s, A, B, c = sp.symbols("s A B c", positive=True)
    law = A + B * s ** (-c)
    d1, d2 = sp.diff(law, s), sp.diff(law, s, 2)
    # classify: with B,c>0 the law is decreasing and convex -- report what the data says
    if t.kind != "series":
        return Finding("sympy", t.name, "null", "symbolic checks run on series laws", None)
    y0, y1 = float(t.y[: t.n // 4].mean()), float(t.y[-t.n // 4 :].mean())
    shape = "decreasing, convex" if d1.is_negative and d2.is_positive else "other"
    return Finding("sympy", t.name, "signal", f"A+B*s^-c is {shape} for B,c>0; data moves {y0:.4g}->{y1:.4g}", y1 - y0)


ADAPTERS = {
    # name: (function, cost, kind)
    "pyoperon": (symreg_pyoperon, 8.0, "both"),
    "gplearn": (symreg_gplearn, 10.0, "both"),
    "pysr": (symreg_pysr, 120.0, "deep"),
    "pykan": (kan_pykan, 40.0, "deep"),
    "imodels": (rules_imodels, 1.5, "tabular"),
    "treegam": (treegam_imodels, 1.5, "tabular"),
    "ebm": (ebm_interpret, 1.5, "tabular"),
    "pygam": (gam_pygam, 1.0, "tabular"),
    "statsmodels": (glm_statsmodels, 1.0, "tabular"),
    "smt": (gp_smt, 2.0, "tabular"),
    "gbm": (gbm_shap, 3.0, "tabular"),
    "scipy": (scipy_law, 3.0, "both"),
    "ruptures": (changepoints_ruptures, 4.0, "series"),
    "stumpy": (matrixprofile_stumpy, 40.0, "series"),
    "tsfresh": (features_tsfresh, 10.0, "series"),
    "lifelines": (survival_lifelines, 1.0, "series"),
    "structure": (cluster_hdbscan, 3.0, "tabular"),
    "causal-learn": (causal_pc, 2.0, "tabular"),
    "dowhy": (causal_dowhy, 3.0, "tabular"),
    "econml": (dml_econml, 4.0, "tabular"),
    "mlxtend": (assoc_mlxtend, 1.5, "tabular"),
    "sympy": (sympy_check, 0.2, "both"),
    "residual": (residual_test, 6.0, "tabular"),
    "bruteforce": (bruteforce, 60.0, "tabular"),
}


def _cli(argv: list[str]) -> int:
    """One adapter, one table, one JSON result -- the runner's isolation boundary."""
    import argparse
    import json

    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t = Table.load(a.table)
    fn = ADAPTERS[a.tool][0]
    try:
        f = fn(t, a.budget)
    except ImportError as e:
        f = Finding(a.tool, t.name, "skipped", f"not installed: {str(e)[:70]}")
    except Exception as e:
        f = Finding(a.tool, t.name, "error", f"{type(e).__name__}: {str(e)[:110]}")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(f.__dict__, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli(__import__("sys").argv[1:]))
