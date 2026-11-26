"""Structure mining on the telemetry database: is the run -> outcome map linear, or is there shape?

The five suggested finders (imodels rules, mlxtend itemsets, umap+hdbscan clusters, causal-learn PC,
stumpy discords) each get a synthetic positive control, because a null from a finder that cannot see a
known effect is not evidence. Every number below is CPU-only and reproducible from files on disk.

    python -m bench.tel_mine            # both databases, all finders
    python -m bench.tel_mine --db logs/diag_gym_all.json --which rules kridge
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

DBS = (Path("logs/diag_gym_tel.json"), Path("logs/diag_gym_all.json"))
OUT = Path("logs/tel_mine.json")
DROP = {"step", "loss", "score", "sketch", "upd", "vp"}  # bookkeeping / curve columns, not channels


def load(path):
    runs = json.loads(Path(path).read_text(encoding="utf-8"))["runs"]
    chans = sorted(set(runs[0]["diag"][0]) - DROP)
    for r in runs:
        rows = r["diag"]
        r["mean"] = np.array([np.nanmean([row[c] for row in rows]) for c in chans])
        r["early"] = np.array([np.nanmean([row[c] for row in rows[:3]]) for c in chans])
        r["series"] = np.array([[row[c] for row in rows] for c in chans])
    ctrl = float(np.mean([r["val"] for r in runs if r["label"] == "adam"]))
    for r in runs:
        r["delta"] = r["val"] - ctrl
    return runs, chans


def feats(runs, blocks=("mean", "early")):
    X = np.stack([np.concatenate([r[b] for b in blocks]) for r in runs])
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _ridge(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    return Z @ np.linalg.solve(A, Z.T @ y)


def _ridge_loo(X, y, lam=1.0):
    """Closed-form LOO for ridge (hat-matrix diagonal), so n=18 needs no refit loop."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    A = Z.T @ Z + lam * np.eye(Z.shape[1])
    H = Z @ np.linalg.solve(A, Z.T)
    pred = H @ y
    res = (y - pred) / (1.0 - np.diag(H))
    return float(np.mean(np.abs(res)))


def _rff(X, y, n_feat=64, gamma=0.02, lam=0.1):
    """Kernel ridge via random Fourier features: smooth nonlinearity the linear model cannot express."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    W = np.random.default_rng(0).normal(0.0, np.sqrt(2.0 * gamma), size=(Z.shape[1], n_feat))
    b = np.random.default_rng(1).uniform(0.0, 2 * np.pi, size=n_feat)
    F = np.cos(Z @ W + b)
    return _ridge_loo(F, y, lam)


def kridge(runs, y):
    grid = list(itertools.product((0.002, 0.01, 0.05, 0.2), (0.01, 0.1, 1.0)))
    got = [(gam, lam, _rff(feats(runs), y, gamma=gam, lam=lam)) for gam, lam in grid]
    gam, lam, mae = min(got, key=lambda t: t[2])
    return {"mae": mae, "gamma": gam, "lam": lam, "grid": len(got)}


def linear_vs_rules(runs, y):
    X = feats(runs)
    lin = _ridge_loo(X, y)
    from imodels import RuleFitRegressor  # noqa: PLC0415

    errs = []
    for i in range(len(runs)):
        keep = np.arange(len(runs)) != i
        rf = RuleFitRegressor(max_rules=10, random_state=0).fit(X[keep], y[keep])
        errs.append(abs(float(rf.predict(X[i : i + 1])[0]) - y[i]))
    rf_mae = float(np.mean(errs))
    kr = kridge(runs, y)
    return {"linear_mae": lin, "rulefit_mae": rf_mae, "kridge": kr, "n": len(runs)}


def arm_holdout(runs, y):
    """The honest test: fit on every arm but one, predict the held-out arm's delta.

    Leave-one-RUN-out on 3 runs per arm mostly asks "can the telemetry name the arm", which a rule fit
    answers by memorising. Holding out a whole arm asks whether the map generalises to a rule it has
    never seen.
    """
    from imodels import RuleFitRegressor  # noqa: PLC0415

    X = feats(runs)
    labels = np.array([r["label"] for r in runs])
    lin_err, rf_err = [], []
    for lab in sorted(set(labels)):
        hold = labels == lab
        keep = ~hold
        mu, sd = X[keep].mean(0), X[keep].std(0) + 1e-12
        A = ((X[keep] - mu) / sd).T @ ((X[keep] - mu) / sd) + np.eye(X.shape[1])
        w = np.linalg.solve(A, ((X[keep] - mu) / sd).T @ y[keep])
        lin_err += list(np.abs(((X[hold] - mu) / sd) @ w - y[hold]))
        rf = RuleFitRegressor(max_rules=10, random_state=0).fit(X[keep], y[keep])
        rf_err += list(np.abs(rf.predict(X[hold]) - y[hold]))
    return {
        "linear_mae": float(np.mean(lin_err)),
        "rulefit_mae": float(np.mean(rf_err)),
        "arms": len(set(labels)),
        "n": len(runs),
    }


def cluster(runs, strength=0.0):
    """UMAP + HDBSCAN on the telemetry means; `strength` writes a known per-arm offset as control."""
    from hdbscan import HDBSCAN  # noqa: PLC0415
    from sklearn.metrics import adjusted_rand_score  # noqa: PLC0415
    from umap import UMAP  # noqa: PLC0415

    X = feats(runs)
    labels = [r["label"] for r in runs]
    if strength:
        off = {lab: strength * k for k, lab in enumerate(sorted(set(labels)))}
        X = X + np.array([off[lab] for lab in labels])[:, None] * X.std(0)
    Z = UMAP(n_components=4, n_neighbors=8, min_dist=0.1, random_state=0).fit_transform(
        (X - X.mean(0)) / (X.std(0) + 1e-12)
    )
    cl = HDBSCAN(min_cluster_size=3).fit_predict(Z)
    ok = cl >= 0
    ar = float(adjusted_rand_score(labels, cl)) if ok.sum() >= 4 and len(set(cl[ok])) > 1 else 0.0
    return {"adjusted_rand": ar, "noise": int((~ok).sum()), "clusters": int(len(set(cl[ok])) if ok.any() else 0)}


def causal(runs, y, strength=0.0, k=8):
    """PC on the k channels most correlated with the target: any edge INTO the target?"""
    from causallearn.search.ConstraintBased.PC import pc  # noqa: PLC0415

    X = feats(runs)
    keep = np.argsort(-np.abs([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])]))[:k]
    D = X[:, keep]
    if strength:  # positive control: a direct cause of the target
        D = np.hstack([D, (D[:, 0] > np.median(D[:, 0])).astype(float)[:, None] * strength])
        y = y + D[:, -1]
    D = np.hstack([D, y[:, None]])
    D = (D - D.mean(0)) / (D.std(0) + 1e-12)
    g = pc(D, alpha=0.05, indep_test="fisherz", show_progress=False).G.graph
    into = int(np.sum((g[:-1, -1] == 1) | (g[-1, :-1] == 1)))
    return {"edges_into_target": into, "vars": D.shape[1], "n": len(runs)}


def apriori(runs, y, cut=-0.05):
    """Itemsets of (channel, half) that precede a win, against a label-permutation null."""
    import pandas as pd  # noqa: PLC0415
    from mlxtend.frequent_patterns import apriori as fpgrowth  # noqa: PLC0415
    from mlxtend.frequent_patterns import association_rules  # noqa: PLC0415

    X = feats(runs)
    names = [f"{j}hi" for j in range(X.shape[1])] + [f"{j}lo" for j in range(X.shape[1])]
    M = np.hstack([np.median(X, 0) < X, np.median(X, 0) >= X]).astype(bool)
    win = (y <= cut)[:, None].repeat(2, 1)
    df = pd.DataFrame(M, columns=names).assign(win=win[:, 0])

    def best(frame):
        f = fpgrowth(frame, min_support=0.2, use_colnames=True)
        if f.empty:
            return 0.0, []
        r = association_rules(f, metric="confidence", min_threshold=0.0)
        r = r[r["consequents"].apply(lambda s: "win" in s)]
        if r.empty:
            return 0.0, []
        return float(r["lift"].max()), sorted(r.sort_values("lift", ascending=False)["antecedents"].iloc[0])

    real, items = best(df)
    rng = np.random.default_rng(4)
    null = [best(df.assign(win=rng.permutation(df["win"].to_numpy())))[0] for _ in range(30)]
    return {
        "best_lift": real,
        "items": items,
        "null_p95": float(np.quantile(null, 0.95)),
        "n_wins": int(df["win"].sum()),
        "pass": bool(real > float(np.quantile(null, 0.95)) and real > 0),
    }


def discord_rank(runs):
    """stumpy matrix-profile discord height per channel series: does any channel's SHAPE rank arms?"""
    from stumpy import stump  # noqa: PLC0415

    labels = [r["label"] for r in runs]
    arms = sorted(set(labels))
    arm_y = [float(np.mean([r["delta"] for r, lab in zip(runs, labels, strict=True) if lab == a])) for a in arms]
    best = {"rho": 0.0, "channel": None}
    for j in range(runs[0]["series"].shape[0]):
        hs = []
        for r in runs:
            s = r["series"][j]
            if not np.all(np.isfinite(s)) or np.std(s) < 1e-12:
                hs.append(np.nan)
                continue
            mp = stump(s, m=4, ignore_trivial=True)
            hs.append(float(np.nanmax(mp[:, 0])))
        hs = np.array(hs)
        per_arm = [np.nanmean([h for h, lab in zip(hs, labels, strict=True) if lab == a]) for a in arms]
        if not np.all(np.isfinite(per_arm)) or np.std(per_arm) < 1e-12:
            continue
        rho = float(np.corrcoef(per_arm, arm_y)[0, 1])
        if abs(rho) > abs(best["rho"]):
            best = {"rho": rho, "channel": int(j)}
    return best


def run(path, which):
    runs, chans = load(path)
    y = np.array([r["delta"] for r in runs])
    res = {"db": str(path), "n_runs": len(runs), "n_channels": len(chans), "arms": len({r["label"] for r in runs})}
    if "rules" in which:
        res["linear_vs_rules"] = linear_vs_rules(runs, y)
        res["linear_vs_rules_control"] = linear_vs_rules(runs, y + _inject_effect(runs))
        res["arm_holdout"] = arm_holdout(runs, y)
    if "cluster" in which:
        res["cluster"] = cluster(runs)
        res["cluster_control"] = cluster(runs, strength=1.0)
    if "causal" in which:
        res["causal"] = causal(runs, y)
        res["causal_control"] = causal(runs, y, strength=1.0)
    if "apriori" in which:
        res["apriori"] = apriori(runs, y)
    if "discord" in which:
        res["discord"] = discord_rank(runs)
    return res


def _inject_effect(runs):
    """Known nonlinear effect on one channel: a step at its median. RuleFit must beat the linear model."""
    c = 0
    v = feats(runs)[:, c]
    return 3.0 * (v > np.median(v)).astype(float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", nargs="*", default=[str(p) for p in DBS if Path(p).exists()])
    ap.add_argument("--which", nargs="*", default=["rules", "cluster", "causal", "apriori", "discord"])
    a = ap.parse_args(argv)
    out = [run(p, a.which) for p in a.db]
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for r in out:
        print("\n== %s  n=%d arms=%d channels=%d" % (r["db"], r["n_runs"], r["arms"], r["n_channels"]))
        if "linear_vs_rules" in r:
            lr, ct = r["linear_vs_rules"], r["linear_vs_rules_control"]
            print(
                "  linear %.4f | rulefit %.4f | kridge %.4f (g %.3f)  [control: linear %.4f | rulefit %.4f]"
                % (
                    lr["linear_mae"],
                    lr["rulefit_mae"],
                    lr["kridge"]["mae"],
                    lr["kridge"]["gamma"],
                    ct["linear_mae"],
                    ct["rulefit_mae"],
                )
            )
        if "arm_holdout" in r:
            ah = r["arm_holdout"]
            print(
                "  arm-holdout      linear %.4f | rulefit %.4f over %d arms"
                % (ah["linear_mae"], ah["rulefit_mae"], ah["arms"])
            )
        for k in ("cluster", "cluster_control", "causal", "causal_control", "apriori", "discord"):
            if k in r:
                print("  %-16s %s" % (k, json.dumps(r[k])))
    print("\nVERDICT written to %s" % OUT)


if __name__ == "__main__":
    main()
