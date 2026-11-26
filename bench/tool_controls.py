"""Which of the tools we used to report a null can see a known effect at the n we have?

The recurring failure in this repo is a null produced by a tool that could never have produced
anything else: UMAP+HDBSCAN, causal-learn and apriori all returned "no structure" until their own
positive control said they had no power at n = 36. Every tool below is run twice on the same
synthetic design matrix: once on data with a known effect in it (power) and once with the labels
permuted (false-positive rate). A tool whose power on an effect shape matches its false-positive
rate has no claim on that shape, whatever it reported on real data.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from imodels import RuleFitRegressor
from pygam import LinearGAM, s
from sklearn.model_selection import KFold

N, K = 36, 6  # rows, features: the arm databases this repo has
SEEDS = 8
PERMS = 19  # 19 permutations resolve p <= 0.05 and nothing finer; more would cost more than they say
ALPHA = 0.05
BUDGET_S = 900


def synth(effect: str, n: int = N, k: int = K, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """`effect` names the shape of a 0.15-unit response hiding in a 6-feature design."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k))
    noise = rng.normal(scale=0.10, size=n)
    if effect == "none":
        y = noise
    elif effect == "linear":
        y = 0.15 * x[:, 0] + noise
    elif effect == "interaction":
        y = 0.15 * x[:, 0] * x[:, 1] + noise
    elif effect == "step":
        y = 0.15 * (x[:, 0] > 0.0).astype(float) + noise
    elif effect == "nonlinear":
        y = 0.15 * np.tanh(3.0 * x[:, 0]) + noise
    else:
        raise ValueError(f"unknown effect {effect!r}")
    return x, y


def _ridge(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> np.ndarray:
    return np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)


def _loo(x: np.ndarray, y: np.ndarray, lam: float = 1.0) -> float:
    """Leave-one-out mean absolute error from the hat matrix, no refit per row."""
    h = x @ np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T)
    resid = y - h @ y
    return float(np.mean(np.abs(resid / np.clip(1.0 - np.diag(h), 1e-3, None))))


def _standard(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return np.c_[(x - x.mean(axis=0)) / np.where(sd > 1e-12, sd, 1.0)]


def fit_ridge(x: np.ndarray, y: np.ndarray) -> float:
    return _loo(np.c_[np.ones(len(y)), _standard(x)], y)


def fit_ridge2(x: np.ndarray, y: np.ndarray) -> float:
    """Same ridge with the pairwise products added: the cheap fix for an interaction effect."""
    z = _standard(x)
    pairs = [z[:, i] * z[:, j] for i in range(z.shape[1]) for j in range(i + 1, z.shape[1])]
    return _loo(np.c_[np.ones(len(y)), z, np.array(pairs).T], y, lam=2.0)


def fit_tree(x: np.ndarray, y: np.ndarray) -> float:
    errs = []
    for tr, te in KFold(n_splits=4, shuffle=True, random_state=0).split(x):
        m = lgb.LGBMRegressor(n_estimators=60, num_leaves=4, min_child_samples=2, verbosity=-1)
        m.fit(x[tr], y[tr])
        errs.append(np.abs(m.predict(x[te]) - y[te]))
    return float(np.mean(np.concatenate(errs)))


def fit_rulefit(x: np.ndarray, y: np.ndarray) -> float:
    errs = []
    for tr, te in KFold(n_splits=4, shuffle=True, random_state=0).split(x):
        m = RuleFitRegressor(random_state=0, max_rules=20)
        m.fit(x[tr], y[tr])
        errs.append(np.abs(m.predict(x[te]) - y[te]))
    return float(np.mean(np.concatenate(errs)))


def fit_gam(x: np.ndarray, y: np.ndarray) -> float:
    z = _standard(x)
    terms = s(0, n_splines=5)
    for i in range(1, z.shape[1]):
        terms = terms + s(i, n_splines=5)
    gam = LinearGAM(terms).fit(z, y)
    return float(np.mean(np.abs(gam.predict(z) - y)))


def fit_kridge(x: np.ndarray, y: np.ndarray) -> float:
    """Random-Fourier-feature ridge: what `bench/tel_mine.py` used."""
    z = _standard(x)
    rng = np.random.default_rng(0)
    w = rng.normal(scale=0.5, size=(z.shape[1], 64))
    phi = np.c_[np.ones(len(y)), np.cos(z @ w)]
    errs = []
    for tr, te in KFold(n_splits=4, shuffle=True, random_state=0).split(phi):
        b = np.linalg.solve(phi[tr].T @ phi[tr] + 0.1 * np.eye(phi.shape[1]), phi[tr].T @ y[tr])
        errs.append(np.abs(phi[te] @ b - y[te]))
    return float(np.mean(np.concatenate(errs)))


def fit_knn_level(x: np.ndarray, y: np.ndarray) -> float:
    """1-NN on the row mean, leaving one out: the shape `bench/pattern_mine.py` found real."""
    level = x.mean(axis=1)
    err = []
    for i in range(len(y)):
        j = int(np.argmin(np.abs(level - level[i]) + (np.arange(len(y)) == i) * 1e9))
        err.append(abs(level[j] - level[i]) * 0.0 + abs(y[j] - y[i]) if j != i else abs(y[i] - np.median(y)))
    return float(np.mean(err))


def fit_corr_best(x: np.ndarray, y: np.ndarray) -> float:
    """Negative |corr| of the best single feature: the multiple-comparison trap, priced."""
    r = np.array([abs(np.corrcoef(x[:, i], y)[0, 1]) for i in range(x.shape[1])])
    return -float(np.max(r))


TOOLS = {
    "ridge": fit_ridge,
    "ridge2": fit_ridge2,
    "tree": fit_tree,
    "gam": fit_gam,
    "kridge": fit_kridge,
    "knn_level": fit_knn_level,
    "corr_best": fit_corr_best,
}
# RuleFit is measured at 8.47 s/fit here: 19 perms x 5 effects x 8 seeds = 86 min, which is 6x the
# whole budget for one tool. Priced and excluded rather than run at a resolution that cannot resolve p.
HEAVY = {"rulefit": fit_rulefit}
EFFECTS = ("none", "linear", "interaction", "step", "nonlinear")


def perm_p(fit, x: np.ndarray, y: np.ndarray, perms: int = PERMS, seed: int = 0) -> float:
    """One-sided permutation p: lower is better for every tool above (each returns an error or a negated score)."""
    obs = fit(x, y)
    rng = np.random.default_rng(seed)
    null = np.array([fit(x, rng.permutation(y)) for _ in range(perms)])
    return float((1.0 + np.sum(null <= obs)) / (1.0 + perms))


def rate(effect: str, tool: str, seeds: int = SEEDS) -> float:
    ps = [perm_p(TOOLS[tool], *synth(effect, seed=s), seed=s) for s in range(seeds)]
    return float(np.mean(np.asarray(ps) <= ALPHA))


def cost(fit, x: np.ndarray, y: np.ndarray) -> float:
    """One timed call: the number that must exist before any sweep is launched."""
    t0 = time.perf_counter()
    fit(x, y)
    return time.perf_counter() - t0


def estimate(tools=tuple(TOOLS), effects=EFFECTS, seeds: int = SEEDS, perms: int = PERMS) -> dict:
    x, y = synth("linear", seed=0)
    out = {}
    for t in tools:
        fits = (perms + 1) * len(effects) * seeds
        out[t] = fits * cost(TOOLS[t], x, y)
    return out


def table(effects=EFFECTS, tools=tuple(TOOLS), seeds: int = SEEDS) -> dict:
    out = {"n": N, "k": K, "seeds": seeds, "perms": PERMS, "alpha": ALPHA, "power": {}, "fpr": 0.0}
    for t in tools:
        out["power"][t] = {e: rate(e, t, seeds) for e in effects if e != "none"}
    out["fpr"] = {t: rate("none", t, seeds) for t in tools}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=SEEDS)
    ap.add_argument("--out", default="logs/tool_controls.json")
    args = ap.parse_args(argv)
    est = estimate(seeds=args.seeds)
    x, y = synth("linear")
    for t, fit in HEAVY.items():
        est[t] = (PERMS + 1) * len(EFFECTS) * args.seeds * cost(fit, x, y)
    total = sum(est[t] for t in TOOLS)
    print("cost estimate (one timed fit each): " + " ".join(f"{t} {est[t]:.0f}s" for t in est))
    print(f"total for the {len(TOOLS)}-tool suite: {total:.0f} s of {BUDGET_S} s budget")
    if total > BUDGET_S:
        raise SystemExit(f"refusing to launch: {total:.0f} s estimated against a {BUDGET_S} s budget")
    res = table(seeds=args.seeds)
    cols = [e for e in EFFECTS if e != "none"]
    print(f"n={res['n']} k={res['k']} seeds={res['seeds']} perms={res['perms']} alpha={res['alpha']}")
    print(f"{'tool':10s} {'null':>6s} " + " ".join(f"{c:>11s}" for c in cols) + "   verdict")
    for t in TOOLS:
        hits = [res["power"][t][c] for c in cols]
        best = max(hits)
        verdict = (
            "NO POWER"
            if best <= res["fpr"][t]
            else (
                "blind spot: " + ",".join(c for c, h in zip(cols, hits, strict=True) if h <= res["fpr"][t])
                if any(h <= res["fpr"][t] for h in hits)
                else "sees every shape"
            )
        )
        print(f"{t:10s} {res['fpr'][t]:6.2f} " + " ".join(f"{h:11.2f}" for h in hits) + f"   {verdict}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
