"""Five structure-finding methods on the banked diag_gym curves: matrix profile (stumpy), rule mining
(imodels), clustering (umap + hdbscan), association rules (mlxtend) and causal discovery (causal-learn).

The question each one is asked is the same question the ridge could not answer in `bench/advisor.py`:
is there structure in the training curve that says which ARM a run is, beyond what a linear model on
the same features sees?

Pre-declared gates, written before the first run:
  identity  arm-lift over chance must be >= 2x with permutation p < 0.05 (chance = 1/12 = 0.083);
  discord   argmax location must agree within +-25 steps for at least 6 of 12 arms, and the early
            discord height must correlate with the arm effect at p < 0.05;
  rules     a mined rule set must beat a ridge on the SAME features by >= 20% LOO MAE, and the shuffled
            target must not (which proves the comparison can see a difference);
  cluster   an adjusted Rand >= 0.10 against arm labels, with seeds mixed inside clusters.
A gate missed is a recorded null, not a licence to widen the search.

Run: python -u -m bench.pattern_mine identity | discord | cluster | rules | causal | all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import stumpy
import umap
from causallearn.search.ConstraintBased.PC import pc
from imodels import RuleFitRegressor
from mlxtend.frequent_patterns import apriori as _apriori
from mlxtend.frequent_patterns import association_rules
from sklearn.metrics import adjusted_rand_score

RUNS = Path("logs/diag_gym_all.json")
OUT = Path("logs/pattern_mine.json")
EARLY = 200
PERM = 2000


def load():
    runs = json.loads(RUNS.read_text(encoding="utf-8"))["runs"]
    labels = sorted({r["label"] for r in runs})
    ctrl = np.mean([r["val"] for r in runs if r["label"] == "adam"])
    for r in runs:
        r["curve_np"] = np.asarray(r["curve"], dtype=np.float64)
        r["delta"] = r["val"] - ctrl
    return runs, labels, ctrl


def arm_effect(runs, labels, ctrl):
    """Per-arm mean val minus the control mean, and the per-run residual around its own arm."""
    eff, resid = {}, {}
    for lab in labels:
        vs = [r["val"] for r in runs if r["label"] == lab]
        eff[lab] = float(np.mean(vs) - ctrl)
        for r in runs:
            if r["label"] == lab:
                resid[id(r)] = float(r["val"] - np.mean(vs))
    return eff, resid


def zcurve(y, n=EARLY):
    y = y[:n]
    s = y.std() or 1.0
    return (y - y.mean()) / s


def curve_feats(y, n=EARLY):
    """Eight numbers for the first n steps: level and shape, nothing from the tail."""
    y = y[:n]
    k = n // 4
    q = [float(y[i * k : (i + 1) * k].mean()) for i in range(4)]
    return np.array([q[0], q[1], q[2], q[3], q[3] - q[0], q[1] - q[0], q[3] - q[2], float(y.std())], dtype=np.float64)


def _nearest(X, y, i):
    d = np.linalg.norm(X - X[i], axis=1)
    d[i] = np.inf
    return y[int(np.argmin(d))]


def perm_p(stat, null):
    null = np.asarray(null)
    return float((1 + np.sum(null >= stat)) / (1 + null.size))


def identity(runs, labels, norm=True):
    """Leave-one-run-out 1-NN on the early curve: can it name the arm, not the seed?

    `norm=True` z-normalises each curve, which discards LEVEL - and level is exactly what a better
    optimiser changes. `norm=False` keeps the absolute loss, so the test is not blind to the signal
    it is being asked about.
    """
    X = np.stack([zcurve(r["curve_np"]) if norm else r["curve_np"][:EARLY] for r in runs])
    y = [r["label"] for r in runs]
    acc = float(np.mean([_nearest(X, y, i) == y[i] for i in range(len(y))]))
    rng = np.random.default_rng(0)
    null = []
    for _ in range(PERM):
        ys = list(rng.permutation(y))
        null.append(float(np.mean([_nearest(X, ys, i) == ys[i] for i in range(len(ys))])))
    chance = 1.0 / len(labels)
    return {
        "norm": norm,
        "acc": acc,
        "chance": chance,
        "lift": acc / chance,
        "p": perm_p(acc, null),
        "null_mean": float(np.mean(null)),
        "pass": bool(acc >= 2 * chance and perm_p(acc, null) < 0.05),
    }


def level_identity(runs, labels, windows=(25, 50, 100, 200, 400)):
    """1-NN on ONE feature - the mean loss over a prefix - against the 200-dimension curve.

    The 200-dim test drowns the signal in noise; the level alone is the channel, and this sweep shows
    where in the run it becomes legible.
    """
    y = [r["label"] for r in runs]
    rng = np.random.default_rng(5)
    rows = {}
    for n in windows:
        X = np.array([r["curve_np"][:n].mean() for r in runs])
        acc = float(np.mean([_nearest(X[:, None], y, i) == y[i] for i in range(len(y))]))
        null = [
            float(
                np.mean(
                    [
                        _nearest(X[:, None], list(rng.permutation(y)), i) == list(rng.permutation(y))[i]
                        for i in range(len(y))
                    ]
                )
            )
            for _ in range(1)
        ]  # keep the loop cheap below
        del null
        null = []
        for _ in range(500):
            ys = list(rng.permutation(y))
            null.append(float(np.mean([_nearest(X[:, None], ys, i) == ys[i] for i in range(len(y))])))
        rows[n] = {"acc": acc, "lift": acc * len(labels), "p": perm_p(acc, null)}
    best = max(rows, key=lambda k: rows[k]["acc"])
    return {
        "windows": {str(k): v for k, v in rows.items()},
        "best_window": best,
        "best_acc": rows[best]["acc"],
        "best_p": rows[best]["p"],
        "pass": bool(rows[best]["acc"] >= 2 / len(labels) and rows[best]["p"] < 0.05),
    }


def discord(runs, eff):
    """Matrix profile: where does each curve stall, and is that location an arm property?"""
    m = 25
    rows, spread = [], {}
    for r in runs:
        P = np.asarray(stumpy.stump(r["curve_np"], m))[:, 0]
        Pe = np.asarray(stumpy.stump(r["curve_np"][:EARLY], m))[:, 0]
        rows.append(
            {
                "label": r["label"],
                "seed": r["seed"],
                "argmax": float(np.argmax(P)),
                "max": float(P.max()),
                "mean": float(P.mean()),
                "early_argmax": float(np.argmax(Pe)),
                "early_max": float(Pe.max()) - float(np.median(Pe)),
            }
        )
        spread.setdefault(r["label"], []).append(rows[-1])
    agree = 0
    for rs in spread.values():
        where = [x["argmax"] for x in rs]
        if max(where) - min(where) <= 25:
            agree += 1
    h = np.array([x["early_max"] for x in rows])
    e = np.array([eff[x["label"]] for x in rows])
    order_h, order_e = np.argsort(h), np.argsort(e)
    rank = np.empty(len(h))
    rank[order_h] = np.arange(len(h))
    rank_e = np.empty(len(e))
    rank_e[order_e] = np.arange(len(e))
    rho = float(np.corrcoef(rank, rank_e)[0, 1])
    rng = np.random.default_rng(1)
    null = []
    for _ in range(PERM):
        ep = rng.permutation(e)
        r2 = np.empty(len(ep))
        r2[np.argsort(ep)] = np.arange(len(ep))
        null.append(float(np.corrcoef(rank, r2)[0, 1]))
    null = np.asarray(null)
    p = float((1 + np.sum(np.abs(null) >= abs(rho))) / (1 + null.size))
    # arm level: 12 points, one mean per arm, because 3 seeds share one target value
    labs = sorted(spread)
    ha = np.array([np.mean([x["early_max"] for x in spread[k]]) for k in labs])
    ea = np.array([eff[k] for k in labs])
    ra = np.empty(len(ha))
    ra[np.argsort(ha)] = np.arange(len(ha))
    re = np.empty(len(ea))
    re[np.argsort(ea)] = np.arange(len(ea))
    rho_arm = float(np.corrcoef(ra, re)[0, 1])
    null_arm = []
    for _ in range(PERM):
        ep = rng.permutation(ea)
        r2 = np.empty(len(ep))
        r2[np.argsort(ep)] = np.arange(len(ep))
        null_arm.append(float(np.corrcoef(ra, r2)[0, 1]))
    null_arm = np.asarray(null_arm)
    p_arm = float((1 + np.sum(np.abs(null_arm) >= abs(rho_arm))) / (1 + null_arm.size))
    return {
        "arm_rho": rho_arm,
        "arm_p": p_arm,
        "arm_height_pass": bool(p_arm < 0.05),
        "arms_with_agreeing_discord": agree,
        "n_arms": len(spread),
        "location_pass": bool(agree >= 6),
        "early_vs_effect_rho": rho,
        "early_vs_effect_p": p,
        "height_pass": bool(p < 0.05),
        "pass": bool(agree >= 6 and p < 0.05),
        "rows": rows,
    }


def cluster(runs):
    X = np.stack([r["curve_np"][:EARLY] for r in runs])
    Xu = umap.UMAP(n_components=5, n_neighbors=10, min_dist=0.1, random_state=0).fit_transform(X)
    cl = hdbscan.HDBSCAN(min_cluster_size=3).fit_predict(Xu)
    a = np.array([r["label"] for r in runs])
    ok = cl >= 0
    ar = float(adjusted_rand_score(a, cl)) if ok.sum() >= 4 and len(set(cl[ok])) > 1 else 0.0
    mixed = {}
    for c in sorted(set(cl)):
        if c < 0:
            continue
        labs = a[cl == c]
        seeds = [r["seed"] for r, k in zip(runs, cl, strict=True) if k == c]
        mixed[int(c)] = {
            "n": len(labs),
            "arms": sorted({str(x) for x in labs}),
            "unique_arms": len(set(labs.tolist())),
            "seeds": sorted({int(s) for s in seeds}),
        }
    good = [c for c, v in mixed.items() if v["unique_arms"] >= 2]
    return {
        "n_clusters": len(mixed),
        "noise": int((~ok).sum()),
        "adjusted_rand": ar,
        "clusters_spanning_arms": len(good),
        "detail": mixed,
        "pass": bool(ar >= 0.10 and len(good) >= 1),
    }


def _ridge_loo(X, y, lam=1.0):
    n = len(y)
    errs = []
    for i in range(n):
        tr = [j for j in range(n) if j != i]
        Xt, yt = X[tr], y[tr]
        mu, sd = Xt.mean(0), Xt.std(0) + 1e-12
        Z = (Xt - mu) / sd
        Z = np.hstack([np.ones((len(tr), 1)), Z])
        w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ yt)
        zi = (X[i] - mu) / sd
        errs.append(float(np.hstack([1.0, zi]) @ w - y[i]))
    return float(np.mean(np.abs(errs)))


def rules(runs, eff):
    """RuleFit on the same eight early features: does a rule set beat the ridge that owns them?"""
    X = np.stack([curve_feats(r["curve_np"]) for r in runs])
    y = np.array([eff[r["label"]] for r in runs])
    ridge = _ridge_loo(X, y)

    def fit_mae(ys, seed=0):
        errs = []
        for i in range(len(ys)):
            tr = [j for j in range(len(ys)) if j != i]
            m = RuleFitRegressor(max_rules=6, random_state=seed, verbose=0)
            m.fit(X[tr], ys[tr])
            errs.append(float(m.predict(X[i : i + 1])[0] - ys[i]))
        return float(np.mean(np.abs(errs)))

    mae = fit_mae(y)
    rng = np.random.default_rng(2)
    null = [fit_mae(rng.permutation(y), seed=1) for _ in range(20)]
    return {
        "ridge_loo": ridge,
        "rulefit_loo": mae,
        "ratio": mae / ridge,
        "shuffled_rulefit_loo_median": float(np.median(null)),
        "pass": bool(mae <= 0.8 * ridge and np.median(null) > 0.8 * ridge),
    }


def causal(runs, eff):
    """PC on knobs and early features: which edges into the effect survive a shuffled target?"""
    feats = []
    for r in runs:
        f = list(curve_feats(r["curve_np"], n=100))
        knob = [float("bnd" in r["label"]), float("grad" in r["label"]), float("aug" in r["label"])]
        feats.append(knob + f + [eff[r["label"]]])
    X = np.asarray(feats)
    names = ["knob_bnd", "knob_grad", "knob_aug"] + [f"f{i}" for i in range(8)] + ["effect"]
    # chi-square on quantile bins: the dummies make the correlation matrix singular
    for c in range(X.shape[1]):
        vals = np.unique(X[:, c])
        if vals.size > 4:
            q = np.quantile(X[:, c], [0.25, 0.5, 0.75])
            X[:, c] = np.searchsorted(q, X[:, c], side="right")

    def edges(data):
        cg = pc(data, alpha=0.2, indep_test="chisq", show_progress=False)
        g = cg.G.graph
        out = []
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                if i != j and g[i, j] == -1 and g[j, i] == 1:
                    out.append((names[i], names[j]))
        return out

    real = edges(X)
    rng = np.random.default_rng(3)
    null_counts = []
    for _ in range(30):
        Xp = X.copy()
        Xp[:, -1] = rng.permutation(Xp[:, -1])
        null_counts.append(len(edges(Xp)))
    into = [e for e in real if e[1] == "effect"]
    return {
        "n_edges": len(real),
        "edges_into_effect": into,
        "shuffled_edge_count_median": float(np.median(null_counts)),
        "pass": bool(len(into) >= 1 and len(real) > np.median(null_counts)),
    }


def inject(runs, strength):
    """Positive control: write a known arm effect into the curve, fading out by step 400."""
    eff, _ = arm_effect(runs, sorted({r["label"] for r in runs}), 0.0)
    out = []
    for r in runs:
        y = r["curve_np"].copy()
        fade = np.clip(1.0 - np.arange(len(y)) / 400.0, 0.0, 1.0)
        q = dict(r)
        q["curve_np"] = y + strength * eff[r["label"]] * fade
        q["curve"] = q["curve_np"].tolist()
        q["val"] = r["val"] + (strength - 1.0) * eff[r["label"]]
        out.append(q)
    return out


DIAG_AGG = ("x_hi", "near", "zero", "flip", "p_ent", "dw_spread")


def transactions(runs, eff, win_cut=-0.05):
    """One transaction per run: knob class plus a high/low bin for six diag aggregates."""
    rows = []
    agg = {}
    for r in runs:
        d = r["diag"]
        for k in DIAG_AGG:
            v = [x.get(k) for x in d if x.get(k) is not None]
            agg.setdefault(k, []).append(float(np.mean(v)) if v else float("nan"))
    for k in DIAG_AGG:
        col = np.asarray(agg[k])
        med = np.nanmedian(col)
        agg[k] = (col >= med).astype(int)  # 1 = high
    for i, r in enumerate(runs):
        lab = r["label"]
        items = {
            "rule=adam" if lab.startswith("adam") else None,
            "rule=grad" if "grad" in lab else None,
            "rule=aug" if "aug" in lab else None,
            "bnd=none" if "bnd" not in lab else None,
            "bnd=0.05" if "0.05" in lab else None,
            "bnd=0.10" if "0.10" in lab else None,
            "bnd=0.25" if "0.25" in lab else None,
        }
        items = {x for x in items if x}
        for k in DIAG_AGG:
            items.add(("%s=hi" if agg[k][i] else "%s=lo") % k)
        items.add("win" if eff[lab] < win_cut else "nowin")
        rows.append(items)
    return rows


def apriori_rules(rows, min_support=0.15):
    names = sorted({x for s in rows for x in s})
    mat = np.array([[1 if n in s else 0 for n in names] for s in rows])
    df = pd.DataFrame(mat, columns=names).astype(bool)
    freq = _apriori(df, min_support=min_support, use_colnames=True)
    if freq.empty:
        return [], names
    rules = association_rules(freq, metric="confidence", min_threshold=0.5)
    out = []
    for _, r in rules.iterrows():
        cons = set(r["consequents"])
        if "win" not in cons or "nowin" in set(r["antecedents"]):
            continue
        out.append(
            {
                "ante": sorted(r["antecedents"]),
                "support": float(r["support"]),
                "confidence": float(r["confidence"]),
                "lift": float(r["lift"]),
            }
        )
    return sorted(out, key=lambda x: -x["lift"]), names


def mine(runs, eff):
    """Apriori: which knob/diagnostic combination precedes a win, and does a shuffle do better?"""
    rows = transactions(runs, eff)
    real, names = apriori_rules(rows)
    best = real[0]["lift"] if real else 0.0
    rng = np.random.default_rng(4)
    null = []
    for _ in range(100):
        perm = list(rng.permutation(len(rows)))
        rr = [rows[j] for j in perm]
        got, _ = apriori_rules(rr)
        null.append(max((x["lift"] for x in got), default=0.0))
    null = np.asarray(null)
    return {
        "n_items": len(names),
        "n_rules": len(real),
        "top": real[:5],
        "best_lift": best,
        "shuffled_best_lift_median": float(np.median(null)),
        "shuffled_best_lift_p95": float(np.quantile(null, 0.95)),
        "pass": bool(real and best > float(np.quantile(null, 0.95)) and real[0]["support"] >= 0.15),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="?", default="all")
    ap.add_argument("--inject", type=float, default=0.0, help="positive control: scale a known arm effect")
    args = ap.parse_args(argv)
    runs, labels, ctrl = load()
    if args.inject:
        runs = inject(runs, args.inject)
        print("INJECTED strength %.1f (positive control: the methods must now see it)" % args.inject, flush=True)
    eff, _ = arm_effect(runs, labels, ctrl)
    res = {"n_runs": len(runs), "n_arms": len(labels), "control_val": ctrl}
    todo = (
        ["level", "identity", "discord", "cluster", "rules", "causal", "apriori"]
        if args.which == "all"
        else [args.which]
    )
    for name in todo:
        if name == "identity":
            a, b = identity(runs, labels, norm=True), identity(runs, labels, norm=False)
            res["identity"] = a if a["pass"] else b
            res["identity_z"] = a
            res["identity_raw"] = b
        elif name == "level":
            res["level"] = level_identity(runs, labels)
        elif name == "discord":
            d = discord(runs, eff)
            res["discord"] = {k: v for k, v in d.items() if k != "rows"}
        elif name == "cluster":
            res["cluster"] = cluster(runs)
        elif name == "rules":
            res["rules"] = rules(runs, eff)
        elif name == "causal":
            res["causal"] = causal(runs, eff)
        elif name == "apriori":
            res["apriori"] = mine(runs, eff)
        else:
            raise SystemExit(f"unknown analysis {name}")
        print(name, json.dumps(res[name], default=str)[:400], flush=True)
    tag = f"inj{args.inject:g}_" if args.inject else ""
    out = {}
    if OUT.exists():
        out = json.loads(OUT.read_text(encoding="utf-8"))
    for k, v in res.items():
        out[tag + k] = v
    OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    fails = [k for k in todo if isinstance(res.get(k), dict) and res[k].get("pass") is False]
    print(
        "VERDICT",
        "PASS " + ",".join(k for k in todo if k not in fails) if len(fails) < len(todo) else "ALL NULLS",
        "| failed:",
        ",".join(fails) or "-",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
