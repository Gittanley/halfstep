"""Settings -> endpoint, and settings -> proposal.

Two jobs, deliberately separated because they are different questions:

  kill   can the first K steps of a run predict its own endpoint? (already answered yes by
         bench/trajectory.py; this repeats it including the weight-state features, so the
         early-kill gate can be read off one place)
  advise can a model of (setting, early curve) -> endpoint PROPOSE a setting that beats the
         measured best, when the proposal itself is then trained and verified?

The second one is the honest version of "gymnasium world model": a surrogate is allowed to
propose, never to conclude. Any proposal printed here is a hypothesis until an arm is run.

Settings are the rule family only: rule in {adam, grad}, boundary amplitude a, boundary width s,
gradient coefficient c, lr scale. Rung enters as a feature so micro and reference runs share one fit.

    python -m bench.advisor fit
    python -m bench.advisor advise
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

import numpy as np
import torch

TAIL = 25
FILES = "logs/rule_*.json"
FILE_META = {  # parameters that live outside the arm label
    "rule_c03": {"c": 0.3},
    "rule_c06": {"c": 0.6},
    "rule_c12": {"c": 1.2},
    "rule_lr": {"lr_scale": 0.5},
    "rule_lr1152": {"lr_scale": 1.152},
    "rule_boundary_ref": {"rung": "reference"},
}
LABEL = re.compile(r"(?P<rule>adam|grad|clip|tag|mix)(_bnd(?P<a>[\d.]+)(s(?P<s>[\d.]+))?)?(_c(?P<c>[\d.]+))?(_tri)?$")


# diag_gym's own labels: "bndX" is adam + boundary a=0.5 s=X, "grad_bndX" the grad rule plus it.
# The generic LABEL regex reads "grad_bnd0.05" as a=0.05, s=0.25 -- a setting nobody ran.
DG_LABEL = re.compile(r"(?P<rule>grad_)?bnd(?P<s>[\d.]+)$")


def parse(run, file, meta):
    if file == "diag_gym":
        m = DG_LABEL.search(run["label"])
        if m:
            return {
                "file": file,
                "label": run["label"],
                "seed": run["seed"],
                "rule": 1.0 if m.group("rule") else 0.0,
                "a": 0.5,
                "s": float(m.group("s")),
                "c": 0.1119,
                "lr_scale": 1.0,
                "rung": 0.0,
                "target": float(np.mean(run["curve"][-TAIL:])),
                "curve": run["curve"],
                "diag": run.get("diag"),
            }
    m = LABEL.search(run["label"])
    if not m:
        return None
    a = float(m.group("a") or 0.0)
    s = float(m.group("s") or 0.25) if a else 0.0
    rule = m.group("rule")
    if rule in ("clip", "tag", "mix"):
        return None  # different rule family; the proposer only searches adam/grad
    return {
        "file": file,
        "label": run["label"],
        "seed": run["seed"],
        "rule": 1.0 if rule == "grad" else 0.0,
        "a": a,
        "s": s,
        "c": float(m.group("c") or meta.get("c", 0.1119)),
        "lr_scale": float(meta.get("lr_scale", 1.0)),
        "rung": 1.0 if meta.get("rung") == "reference" else 0.0,
        "target": float(np.mean(run["curve"][-TAIL:])),
        "curve": run["curve"],
        "diag": run.get("diag"),
    }


# Different corpus and rung (TinyStories small): its rows sit ~0.12 nats lower and pooling them
# teaches corpus identity, the same failure bench/trajectory.py SKIP guards against.
SKIP_FILES = {"rule_ts_small"}


def load():
    rows = []
    for f in sorted(glob.glob(FILES)):
        if pathlib.Path(f).stem in SKIP_FILES:
            continue
        d = json.loads(pathlib.Path(f).read_text(encoding="utf-8"))
        meta = FILE_META.get(pathlib.Path(f).stem, {})
        if meta.get("rung") is None and "ref" in pathlib.Path(f).stem:
            meta = {**meta, "rung": "reference"}
        for label, runs in d["runs"].items():
            for run in runs:
                r = parse({**run, "label": label}, pathlib.Path(f).stem, meta)
                if r:
                    rows.append(r)
    d = json.loads(pathlib.Path("logs/diag_gym.json").read_text(encoding="utf-8"))
    for run in d["runs"]:
        r = parse(run, "diag_gym", {})
        if r:
            rows.append(r)
    return rows


def curve_feats(curve, k):
    w = np.array(curve[:k], dtype=float)
    tail = float(np.mean(w[-TAIL:]))
    prev = float(np.mean(w[-2 * TAIL : -TAIL])) if k > 2 * TAIL else tail
    return [tail, (tail - prev) / TAIL, float(np.std(w[-TAIL:])), float(np.log(k))]


DIAG_NAMES = ["near", "zero", "w_rms", "gamma", "flip", "upd"]
_SKIP = {"step", "loss", "gn", "n"}


def diag_names(row):
    """Feature names present in a row's diag entries: the legacy 6, or the enriched gymnasium set."""
    d = row.get("diag")
    if not d:
        return DIAG_NAMES
    return [k for k in d[0] if k not in _SKIP]


def diag_feats(row, k):
    d = row.get("diag")
    names = diag_names(row)
    if not d:
        return [0.0] * (2 * len(names))
    rows = [x for x in d if x["step"] < k] or d[:1]
    last, first = rows[-1], rows[0]
    drift = [(last[n] - first[n]) / max(last["step"] - first["step"], 1) for n in names]
    return [last[n] for n in names] + drift


def diag_summary(row, k=None):
    """15 aggregates over the per-layer/per-group diag block: 192 raw features overfit 18 rows."""
    d = row.get("diag")
    if not d:
        return [0.0] * 15
    rows = [x for x in d if k is None or x["step"] < k] or d[:1]
    last, prev = rows[-1], rows[0]

    def grp(pat, scalar=None):
        rx = re.compile(pat)
        v = [x for kk, x in last.items() if rx.match(kk)]
        return v if v else ([float(last[scalar])] if scalar in last else [0.0])

    fl, g, c = grp(r"^flip\d", "flip"), grp(r"^g\d"), grp(r"^c\d")
    half = max(1, len(fl) // 2)
    early_late = float(np.mean(fl[:half]) - np.mean(fl[half:])) if len(fl) > 1 else 0.0
    return [
        float(np.mean(fl)),
        float(np.std(fl)),
        float(np.max(fl)),
        early_late,
        float(np.mean(grp(r"^near\d", "near"))),
        float(np.mean(grp(r"^zero\d", "zero"))),
        float(np.mean(grp(r"^gamma\d", "gamma"))),
        float(np.mean(g)),
        float(np.std(g)),
        float(np.mean(c)),
        float(np.mean(grp(r"^m\d"))),
        float(np.mean(grp(r"^v\d"))),
        float(last.get("t_p90", 0.0)),
        float(last.get("t_frac2", 0.0)),
        float(last.get("flip", 0.0) - prev.get("flip", 0.0)),
    ]


def setting_feats(row):
    return [row["rule"], row["a"], row["s"], row["c"], row["lr_scale"], row["rung"]]


def key(r):
    """One arm, regardless of which log file it was run in."""
    return (r["rule"], round(r["a"], 3), round(r["s"], 3), round(r["c"], 4), r["lr_scale"], r["rung"])


def control_feats(rows, k, rung, summary=False):
    """What a proposer actually knows about a setting never run: the control's own early curve."""
    base = [r for r in rows if r["rung"] == rung and r["label"] == "adam"]
    if not base:
        return [], []
    dfeat = diag_summary if summary else diag_feats
    dfs = [dfeat(r, k) for r in base]
    maxd = max(len(d) for d in dfs)
    dfs = [d + [0.0] * (maxd - len(d)) for d in dfs]
    return (
        list(np.mean([curve_feats(r["curve"], k) for r in base], axis=0)),
        list(np.mean(dfs, axis=0)),
    )


def design(rows, k, use_diag=True, fix_curve=False, summary=False):
    # diag width varies by row format (legacy 6-key vs enriched); zero-pad so mixed rows form one matrix
    dfeat = diag_summary if summary else diag_feats
    if fix_curve:
        ctl = {rg: control_feats(rows, k, rg, summary) for rg in {r["rung"] for r in rows}}
        dfs = [ctl[r["rung"]][1] if use_diag else [] for r in rows]
    else:
        dfs = [dfeat(r, k) if use_diag else [] for r in rows]
    maxd = max((len(d) for d in dfs), default=0)
    X = []
    for r, d in zip(rows, dfs, strict=False):
        cf = ctl[r["rung"]][0] if fix_curve else curve_feats(r["curve"], k)
        X.append(setting_feats(r) + cf + list(d) + [0.0] * (maxd - len(d)))
    return np.array(X, dtype=float)


class Ens(torch.nn.Module):
    """Small ensemble of MLPs: mean and spread, so a proposal can be penalised by its own doubt."""

    def __init__(self, n_in, width=32, members=5):
        super().__init__()
        self.members = torch.nn.ModuleList(
            torch.nn.Sequential(
                torch.nn.Linear(n_in, width),
                torch.nn.Tanh(),
                torch.nn.Linear(width, width),
                torch.nn.Tanh(),
                torch.nn.Linear(width, 1),
            )
            for _ in range(members)
        )
        self.mu = None
        self.sd = None

    def forward(self, x):
        return torch.cat([m(x) for m in self.members], dim=1)


def fit_net(X, y, lam=1e-3, epochs=300, seed=0):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    mu, sd = Xt.mean(0), Xt.std(0).clamp_min(1e-6)
    Xt = (Xt - mu) / sd
    yt = torch.tensor((y - y.mean()) / y.std(), dtype=torch.float32)[:, None]
    net = Ens(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=3e-2, weight_decay=lam)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((net(Xt) - yt) ** 2).mean()
        loss.backward()
        opt.step()
    net.mu, net.sd = mu, sd
    net.ym, net.ys = float(y.mean()), float(y.std())
    return net


def predict_net(net, X):
    with torch.no_grad():
        p = net(torch.tensor((X - net.mu.numpy()) / net.sd.numpy(), dtype=torch.float32)).numpy()
    return p.mean(1) * net.ys + net.ym, p.std(1) * net.ys


def loo(rows, k=200, use_diag=True, ridge_only=False, group="setting", fix_curve=False, summary=False):
    X = design(rows, k, use_diag, fix_curve, summary)
    y = np.array([r["target"] for r in rows])
    files = np.array([r["file"] for r in rows]) if group == "file" else np.array([str(key(r)) for r in rows])
    pred = np.zeros(len(y))
    for f in np.unique(files):
        test = files == f
        if ridge_only:
            keep = ~test
            w = np.linalg.solve(X[keep].T @ X[keep] + np.eye(X.shape[1]), X[keep].T @ y[keep])
            pred[test] = X[test] @ w
        else:
            net = fit_net(X[~test], y[~test])
            pred[test] = predict_net(net, X[test])[0]
    return float(np.mean(np.abs(pred - y))), float(np.percentile(np.abs(pred - y), 90))


def _spearman(a, b):
    """Rank correlation without scipy: the spread has to be USABLE as an error bar, not just exist."""
    ra = np.argsort(np.argsort(np.asarray(a, float), kind="stable"), kind="stable").astype(float)
    rb = np.argsort(np.argsort(np.asarray(b, float), kind="stable"), kind="stable").astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def calibration(rows, k=200, use_diag=True, group="setting", fix_curve=False, summary=True):
    """A2: out-of-fold ensemble spread against realised error. Gate: Spearman >= 0.4."""
    X = design(rows, k, use_diag, fix_curve, summary)
    y = np.array([r["target"] for r in rows])
    files = np.array([r["file"] for r in rows]) if group == "file" else np.array([str(key(r)) for r in rows])
    err, sd = [], []
    for f in np.unique(files):
        test = files == f
        net = fit_net(X[~test], y[~test])
        mu, s = predict_net(net, X[test])
        err += list(np.abs(mu - y[test]))
        sd += list(s)
    return {
        "n": len(err),
        "spearman": _spearman(sd, err),
        "mean_sd": float(np.mean(sd)),
        "mean_err": float(np.mean(err)),
        "mae": float(np.mean(err)),
    }


def fit(ks=(100, 200)):
    rows = load()
    print(
        f"rows {len(rows)}  files {len(set(r['file'] for r in rows))}  "
        f"target sd {np.std([r['target'] for r in rows]):.4f}"
    )
    out = {}
    print("  leave-one-SETTING-out is the only number a proposal may rest on: the arm it scores was")
    print("  never run, and its curve is the control's, not its own.")
    for k in ks:
        for group, name, use_diag, ridge in (
            ("file", "seen arm, other file", True, True),
            ("file", "seen arm, other file", True, False),
            ("setting", "new arm, own curve", True, False),
            ("setting", "new arm, own curve, summary", True, False),
            ("setting", "new arm, ctrl curve", True, False),
            ("setting", "new arm, ctrl curve, summary", True, False),
            ("setting", "new arm, ctrl curve, no diag", False, False),
        ):
            fix = "ctrl curve" in name
            sm = "summary" in name
            mae, p90 = loo(rows, k, use_diag, ridge, group, fix, sm)
            out[f"{k}:{name}"] = mae
            print(f"  K {k:3d}  {name:26s} mae {mae:.4f} p90 {p90:.4f}")
    return out


def levels(rows, wide):
    """The proposer's grid: measured levels only, unless `wide` asks for extrapolation.

    A flat measured axis read by a smooth fit becomes "the edge is best", so the first proposal
    (grad with c=0) extrapolated one step past the measured range and lost 0.0955 nats. The grid is
    therefore clipped to levels somebody actually ran; recombining measured levels is interpolation.
    """
    micro = [r for r in rows if r["rung"] == 0.0]
    c = sorted({round(r["c"], 4) for r in micro if r["rule"] == 1.0})
    s = sorted({round(r["s"], 3) for r in micro if r["a"] > 0})
    a = sorted({round(r["a"], 3) for r in micro if r["a"] > 0})
    lr = sorted({round(r["lr_scale"], 3) for r in micro})
    if wide:
        c, a, lr = sorted(set(c) | {0.0, 0.3}), sorted(set(a) | {0.25, 0.75}), sorted(set(lr) | {1.0, 1.15})
        s = sorted(set(s) | {0.02, 0.15})
    return c, s, a, lr


def advise(k=200, top=5, wide=False):
    rows = load()
    X, y = design(rows, k), np.array([r["target"] for r in rows])
    net = fit_net(X, y)
    c_levels, s_levels, a_levels, lr_levels = levels(rows, wide)
    grid = []
    for rule in (0.0, 1.0):
        for a in (0.0, *a_levels):
            for s in s_levels if a else (0.0,):
                for c in c_levels if rule else c_levels[:1]:
                    for lr in lr_levels:
                        grid.append((rule, a, s, c, lr))
    print(f"  measured levels: c {c_levels} s {s_levels} a {a_levels} lr {lr_levels}")
    # held out: the controlling run is adam, so a proposal is scored against its own control's
    # measured endpoint, not against the fit's intercept
    ctrl = float(
        np.mean([r["target"] for r in rows if r["file"] == "diag_gym" and r["label"] == "adam" and r["rung"] == 0.0])
    )
    out = []
    for rule, a, s, c, lr in grid:
        if rule == 0.0 and c != 0.1119:
            continue  # c does nothing without the grad rule
        feats = setting_feats({"rule": rule, "a": a, "s": s, "c": c, "lr_scale": lr, "rung": 0.0})
        # curve is unknown before the run: use the mean of the adam arm's own first k steps
        base = [r for r in rows if r["file"] == "diag_gym" and r["label"] == "adam"]
        cf = np.mean([curve_feats(r["curve"], k) for r in base], axis=0)
        df = np.mean([diag_feats(r, k) for r in base], axis=0)
        m, sd = predict_net(net, np.array([feats + list(cf) + list(df)], dtype=float))
        out.append(
            {
                "rule": "grad" if rule else "adam",
                "a": a,
                "s": s,
                "c": c,
                "lr": lr,
                "pred": float(m[0]),
                "sd": float(sd[0]),
                "vs_ctrl": float(m[0] - ctrl),
            }
        )
    out.sort(key=lambda r: r["pred"] + 0.5 * r["sd"])
    print(f"  control (adam, measured) {ctrl:.4f}")
    for r in out[:top]:
        print(
            f"  {r['rule']:4s} a={r['a']:<5g} s={r['s']:<5g} c={r['c']:<7g} lr={r['lr']:<5g} "
            f"pred {r['pred']:.4f} +- {r['sd']:.4f}  vs ctrl {r['vs_ctrl']:+.4f}"
        )
    print("  a proposal is a hypothesis: it must be trained and scored before it is quoted")
    return out[:top]


def delta_targets(rows):
    """Each run's endpoint minus the adam control of the SAME invocation.

    Absolute endpoints move by up to 0.13 nats between invocations because every invocation draws
    its own data order; that offset is twice the 0.05 gate, so a proposer that ranks absolute levels
    ranks the invocation, and the same settings change rank from file to file. A paired delta removes
    the offset by construction.
    """
    out = {}
    by_file = {}
    for r in rows:
        by_file.setdefault((r["file"], r["rung"]), []).append(r)
    for rs in by_file.values():
        ctrl_rows = [r["target"] for r in rs if r["rule"] == 0.0 and r["a"] == 0.0]
        if not ctrl_rows:
            continue  # no control in this invocation -> no paired delta
        ctrl = float(np.mean(ctrl_rows))
        for r in rs:
            out[id(r)] = r["target"] - ctrl
    return out


def delta_design(rows):
    d = delta_targets(rows)
    keep = [r for r in rows if id(r) in d]
    return np.array([setting_feats(r) for r in keep], dtype=float), np.array([d[id(r)] for r in keep])


def delta_loo(rows, lam=1e-1, epochs=400, seed=0):
    """Leave-one-SETTING-out MAE on the paired delta: the number a proposal may rest on."""
    X, y = delta_design(rows)
    keep = [r for r in rows if _has_delta(rows, r)]
    keys = [key(r) for r in keep]
    errs = []
    for g in sorted(set(keys)):
        test = np.array([k == g for k in keys])
        if test.sum() == 0 or (~test).sum() < 8:
            continue
        net = fit_net(X[~test], y[~test], lam=lam, epochs=epochs, seed=seed)
        m, _ = predict_net(net, X[test])
        errs.extend(np.abs(m - y[test]).tolist())
    return float(np.mean(errs)) if errs else float("nan"), len(errs)


def _has_delta(rows, r):
    return id(r) in delta_targets(rows)


def advise_delta(top=5, wide=False, lam=1e-1, epochs=400):
    rows = load()
    X, y = delta_design(rows)
    keep = [r for r in rows if _has_delta(rows, r)]
    net = fit_net(X, y, lam=lam, epochs=epochs)
    c_levels, s_levels, a_levels, lr_levels = levels(rows, wide)
    grid = []
    for rule in (0.0, 1.0):
        for a in (0.0, *a_levels):
            for s in s_levels if a else (0.0,):
                for c in c_levels if rule else c_levels[:1]:
                    for lr in lr_levels:
                        grid.append((rule, a, s, c, lr))
    # measured deltas per setting, for the honesty column
    d = delta_targets(rows)
    seen = {}
    for r in keep:
        seen.setdefault(key(r), []).append(d[id(r)])
    out = []
    for rule, a, s, c, lr in grid:
        if rule == 0.0 and c != c_levels[0]:
            continue
        f = setting_feats({"rule": rule, "a": a, "s": s, "c": c, "lr_scale": lr, "rung": 0.0})
        m, sd = predict_net(net, np.array([f], dtype=float))
        k = (rule, round(a, 3), round(s, 3), round(c, 4), lr, 0.0)
        meas = float(np.mean(seen[k])) if k in seen else None
        out.append(
            {
                "rule": "grad" if rule else "adam",
                "a": a,
                "s": s,
                "c": c,
                "lr": lr,
                "pred": float(m[0]),
                "sd": float(sd[0]),
                "measured": meas,
            }
        )
    out.sort(key=lambda r: r["pred"] + 0.5 * r["sd"])
    print(f"  {len(keep)} paired rows, {len(seen)} measured settings, delta target sd {float(np.std(y)):.4f}")
    for r in out[:top]:
        meas = "unrun" if r["measured"] is None else f"{r['measured']:+.4f}"
        print(
            f"  {r['rule']:4s} a={r['a']:<4g} s={r['s']:<5g} c={r['c']:<6g} lr={r['lr']:<6g} "
            f"pred {r['pred']:+.4f} +- {r['sd']:.4f}  measured {meas}"
        )
    print("  a proposal is a hypothesis: it must be trained and scored before it is quoted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "advise", "advise-delta", "delta-loo"])
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--wide", action="store_true", help="allow extrapolation past the measured levels")
    a = ap.parse_args()
    if a.cmd == "fit":
        fit()
    elif a.cmd == "advise":
        advise(a.k, top=a.top, wide=a.wide)
    elif a.cmd == "advise-delta":
        advise_delta(top=a.top, wide=a.wide)
    else:
        mae, n = delta_loo(load())
        print(f"  delta LOO (leave one setting out): mae {mae:.4f} over {n} rows")


if __name__ == "__main__":
    main()
