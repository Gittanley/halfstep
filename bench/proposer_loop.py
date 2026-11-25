"""Sequential proposer loop: propose -> train -> early-kill -> refit.

The predictor (`bench/advisor.py`) is only as good as its database, so the loop that grows the
database is the product, not the fit. Mode `replay` judges the POLICY offline: the measured arms
stand in for the GPU, so every proposal's true endpoint is known and the loop is scored on which
settings it finds and what it spends finding them. If replay cannot beat random order among the
measured cells, the live mode is dead before it spends a GPU minute.

Kill rule: a ridge on the run's own first K steps (bench/trajectory.py features) predicts the
endpoint; an arm is kept when its prediction beats the control's prediction by more than KEEP_GATE.
The naive rule (raw 200-step level vs the control's) is reported for contrast: in replay it kills
slow starters that actually end better than the control.

Live mode (not built until replay passes): run `bench.rule_screen` per proposal, merge the rows,
refit. Cost per iteration ~70 s of GPU at micro.
"""

import argparse
import json
import pathlib
import subprocess
import sys

import numpy as np

from bench.advisor import (
    control_feats,
    design,
    fit_net,
    key,
    levels,
    load,
    parse,
    predict_net,
)
from bench.trajectory import features

K = 200  # early-kill horizon, steps
KEEP_GATE = 0.02  # keep an arm whose predicted endpoint beats the control's by more than this
KEEP_MARGIN = 1.5  # A1: at 1.5 se the kill gate kept every true win and killed 3 bad arms (logs/kill_gate.json)
KEEP_CAP = 0.05  # ...but a single-window se is noisier than the banked one, so the gate never exceeds this
FULL = 700.0  # a kept arm costs one full-arm equivalent


def pool(rows, rung=0.0):
    """Micro-rung rows grouped by setting key."""
    by = {}
    for r in rows:
        if r["rung"] != rung:
            continue
        by.setdefault(key(r), []).append(r)
    return by


def mean_val(runs):
    return float(np.mean([r["target"] for r in runs]))


def ridge_fit(X, y, lam=1.0):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def early_pred(train_runs, cand_curve, ctrl_curve):
    """Predicted endpoint from the first K steps, trained on the arms run so far."""
    X = np.array([features(r["curve"], K) for r in train_runs], dtype=float)
    y = np.array([r["target"] for r in train_runs])
    w = ridge_fit(X, y)
    return float(features(cand_curve, K) @ w), float(features(ctrl_curve, K) @ w)


def seed_keys():
    """The first session is the diag_gym invocation: its SETTINGS seed the loop, wherever the
    rows happen to be stored (adam/grad rows are shared with other invocations)."""
    dg = pool([r for r in load() if r["file"] == "diag_gym"])
    return set(dg)


def keep_threshold(deltas):
    """A1: a fixed gate pays for arms that are inside the noise; scale it by the paired se once there is one."""
    d = np.asarray(list(deltas), dtype=float)
    if d.size < 2:
        return KEEP_GATE
    return min(KEEP_CAP, max(KEEP_GATE, KEEP_MARGIN * float(d.std(ddof=1) / np.sqrt(d.size))))


def replay(budget=4.0, seed=0, verbose=True):
    rows = load()
    by = pool(rows)
    train_keys = seed_keys()
    cand_keys = set(by) - train_keys
    ctrl = by[next(k for k in train_keys if k[0] == 0.0)]
    ctrl_val = mean_val(ctrl)
    ctrl_curves = [r["curve"] for r in ctrl]

    def fit_and_score():
        tr = [r for k in train_keys for r in by[k]]
        X, y = design(tr, K), np.array([r["target"] for r in tr])
        net = fit_net(X, y, seed=seed)
        cf, df = control_feats(tr, K, 0.0)
        out = {}
        for k in cand_keys - train_keys:
            f = np.array([list(k) + cf + df], dtype=float)
            m, sd = predict_net(net, f)
            out[k] = (float(m[0]), float(sd[0]))
        return out

    spent, best, best_k = 0.0, ctrl_val, "adam (start)"
    tried, naive_killed_better = [], 0
    while spent < budget and train_keys < set(by):
        scores = fit_and_score()
        if not scores:
            break
        # UCB for a minimisation problem: optimistic lower bound on the endpoint
        pick = min(scores, key=lambda k: scores[k][0] - 0.5 * scores[k][1])
        runs = by[pick]
        pred_c, pred_ctrl = early_pred([r for k in train_keys for r in by[k]], runs[0]["curve"], ctrl_curves[0])
        ctrl_early = float(np.mean([np.mean(c[:K]) for c in ctrl_curves]))
        early = float(np.mean([np.mean(r["curve"][:K]) for r in runs]))
        d_early = [ctrl_early - float(np.mean(r["curve"][:K])) for r in runs]
        keep = (pred_ctrl - pred_c) > keep_threshold(d_early)
        if not keep and mean_val(runs) < ctrl_val:
            naive_killed_better += 1
        cost = 1.0 if keep else K / FULL
        spent += cost
        train_keys |= {pick}
        tried.append((pick, keep, cost, mean_val(runs)))
        if keep and mean_val(runs) < best:
            best, best_k = mean_val(runs), pick
        if verbose:
            m, sd = scores[pick]
            print(
                "  iter %d: %-42s pred %.4f+-%.4f traj %+.4f early %+.4f %s -> val %.4f (cost %.2f, spent %.1f)"
                % (
                    len(tried),
                    str(pick)[:42],
                    m,
                    sd,
                    pred_ctrl - pred_c,
                    ctrl_early - early,
                    "KEEP" if keep else "kill",
                    mean_val(runs),
                    cost,
                    spent,
                )
            )
    return {
        "best": best,
        "best_key": best_k,
        "spent": spent,
        "tried": tried,
        "ctrl": ctrl_val,
        "n_cand": len(cand_keys),
        "naive_killed_better": naive_killed_better,
    }


def baselines(budget=4.0, seed=0, reps=200):
    """Random order under the same kill rule, and full runs, averaged over shuffles."""
    rows = load()
    by = pool(rows)
    start = seed_keys()
    cand = sorted(set(by) - start)
    ctrl = by[next(k for k in start if k[0] == 0.0)]
    ctrl_val, ctrl_curves = mean_val(ctrl), [r["curve"] for r in ctrl]
    all_runs = [r for k in start for r in by[k]]
    vals = []
    for k in cand:
        runs = by[k]
        pred_c, pred_ctrl = early_pred(all_runs, runs[0]["curve"], ctrl_curves[0])
        vals.append((k, mean_val(runs), (pred_ctrl - pred_c) > KEEP_GATE))
    rng = np.random.default_rng(seed)
    rnd_kill, rnd_full = [], []
    for _ in range(reps):
        spent, best = 0.0, ctrl_val
        for i in rng.permutation(len(vals)):
            k, v, keep = vals[i]
            if spent >= budget:
                break
            spent += 1.0 if keep else K / FULL
            if keep:
                best = min(best, v)
        rnd_kill.append(best)
        spent, best = 0.0, ctrl_val
        for i in rng.permutation(len(vals)):
            if spent >= budget:
                break
            best = min(best, vals[i][1])
            spent += 1.0
        rnd_full.append(best)
    return {
        "random+kill": (float(np.mean(rnd_kill)), float(np.std(rnd_kill))),
        "random full": (float(np.mean(rnd_full)), float(np.std(rnd_full))),
        "oracle full": min(v for _, v, _ in vals),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budget", type=float, default=4.0, help="full-arm equivalents")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--live", type=int, default=0, help="run N live iterations (~80 s each)")
    ap.add_argument("--steps", type=int, default=700)
    a = ap.parse_args()
    if a.live:
        live(a.live, a.seed, a.steps)
        return
    r = replay(a.budget, a.seed)
    print(
        "replay: best %.4f (%s) after %.1f arm-equivalents; control %.4f; %d measured candidates;"
        " naive rule would have killed %d better-than-control arms"
        % (r["best"], r["best_key"], r["spent"], r["ctrl"], r["n_cand"], r["naive_killed_better"])
    )
    b = baselines(a.budget, a.seed)
    for name, v in b.items():
        print("  %-12s %s" % (name, "%.4f +- %.4f" % v if isinstance(v, tuple) else "%.4f" % v))



# --- live mode ---------------------------------------------------------------

STATE = "logs/proposer_live.json"


def grid(rows):
    """Recombination candidates: every combination of measured levels that nobody ran.

    This is the set replay cannot test (only 9 measured cells) and the reason the loop exists:
    the measured cells are a tiny corner of the level cross-product.
    """
    c_lv, s_lv, a_lv, _lr = levels(rows, wide=False)
    measured = {key(r) for r in rows}
    out = []
    for rule in (0.0, 1.0):
        for a in (0.0, *a_lv):
            for s in ((0.0,) if a == 0 else s_lv):
                for c in ((0.1119,) if rule == 0 else c_lv):
                    k = (rule, a, s, c, 1.0, 0.0)
                    if k not in measured:
                        out.append(k)
    return out


def label_of(k):
    rule, a, s, c, _lr, _rung = k
    name = "grad" if rule else "adam"
    return (name
            + (f"_bnd{a:g}s{s:g}" if a else "")
            + (f"_c{c:g}" if rule and c != 0.1119 else ""))


def run_arm(k, steps, seeds=3):
    """Train one proposed setting for real; returns (advisor rows, {label: [val per seed]})."""
    rule, a, s, c, _lr, _rung = k
    lab = label_of(k)
    out = f"logs/live_{lab}_x{steps}.json"
    cmd = [
        sys.executable, "-m", "bench.rule_screen", "--rung", "micro",
        "--rules", "grad" if rule else "adam", "--steps", str(steps), "--seeds", str(seeds),
        "--train", "data/shards_wt2", "--val", "data/shards_wt2_valid", "--out", out,
    ]
    if a:
        cmd += ["--boundary", str(a), "--boundary-s", str(s)]
    if rule and c != 0.1119:
        cmd += ["--grad-c", str(c)]
    print("  run:", " ".join(cmd[3:]))
    subprocess.run(cmd, check=True)
    d = json.loads(pathlib.Path(out).read_text(encoding="utf-8"))
    rows, vals = [], {}
    for raw_lab, runs in d["runs"].items():
        vals[raw_lab] = [r["val"] for r in runs]
        for r in runs:
            # rule_screen's label drops the c suffix at one c; restore the true key
            p = parse({**r, "label": lab}, "proposer_live", {})
            if p:
                rows.append(p)
    return rows, vals


def live(iters=2, seed=0, steps=700):
    """The loop for real: propose a recombination, screen it at K steps, continue only if the
    trajectory predictor says it beats control by more than KEEP_GATE."""
    rows = load()
    dead = set()
    if pathlib.Path(STATE).exists():
        st = json.loads(pathlib.Path(STATE).read_text(encoding="utf-8"))
        dead = {tuple(k) for k in st.get("dead", [])}
        for lab, runs in st["runs"].items():
            for r in runs:
                p = parse({**r, "label": lab}, "proposer_live", {})
                if p:
                    rows.append(p)
    by = pool(rows)
    train_keys = seed_keys() | {k for k in by if by[k][0]["file"] == "proposer_live"}
    ctrl = by[next(k for k in train_keys if k[0] == 0.0)]
    ctrl_curves = [r["curve"] for r in ctrl]
    st = {"runs": {}, "dead": [list(k) for k in dead]}
    for it in range(iters):
        tr = [r for k in train_keys for r in by[k]]
        X, y = design(tr, K), np.array([r["target"] for r in tr])
        net = fit_net(X, y, seed=seed)
        cf, df = control_feats(tr, K, 0.0)
        cands = [k for k in grid(rows) if k not in train_keys and k not in dead]
        if not cands:
            print("  no unmeasured recombination left")
            break
        scored = []
        for k in cands:
            f = np.array([list(k) + cf + df], dtype=float)
            m, sd = predict_net(net, f)
            scored.append((float(m[0] - 0.5 * sd[0]), k, float(m[0]), float(sd[0])))
        scored.sort()
        ucb, pick, m, sd = scored[0]
        rows_k, _ = run_arm(pick, steps=K)
        curve_k = rows_k[0]["curve"]
        pred_c, pred_ctrl = early_pred(tr, curve_k, ctrl_curves[0])
        ctrl_early = float(np.mean([np.mean(c[:K]) for c in ctrl_curves]))
        keep = (pred_ctrl - pred_c) > keep_threshold([ctrl_early - float(np.mean(curve_k[:K]))])
        lab = label_of(pick)
        if keep:
            rows_f, vals = run_arm(pick, steps=steps)
            st["runs"][lab] = [
                {"seed": r["seed"], "val": v, "curve": r["curve"]}
                for r, v in zip(rows_f, vals[lab], strict=True)
            ]
            by.setdefault(key(rows_f[0]), []).extend(rows_f)
            train_keys |= {key(rows_f[0])}
            rows.extend(rows_f)
            print("  iter %d: %s pred %.4f -> KEEP, trained val %.4f"
                  % (it + 1, lab, m, float(np.mean(vals[lab]))))
        else:
            dead.add(pick)
            st["dead"] = [list(k) for k in dead]
            print("  iter %d: %s pred %.4f+-%.4f vs ctrl-pred %.4f -> kill at %d steps"
                  % (it + 1, lab, pred_c, sd, pred_ctrl, K))
        pathlib.Path(STATE).write_text(json.dumps(st, indent=1), encoding="utf-8")
    print("wrote", STATE)


if __name__ == "__main__":
    main()
