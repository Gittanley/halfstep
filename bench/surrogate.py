"""Predict an arm's paired delta from previously measured arms.

The question this answers: can a formula project nats well enough to retire an
arm before paying for it? The dataset is every paired arm already recorded in
docs/MEASURED.md, as (knob, class, delta, se, params, corpus, path).

Prediction is deliberately weak and honest:

  * a knob measured before predicts its own mean, with the between-arm sd as the
    uncertainty;
  * a new knob falls back to its class, kernel-weighted by parameter-count
    proximity and corpus match.

There is no fitted slope across rungs. Two knobs have two rung points each, and
a slope through two points is exact by construction -- it would score perfectly
in leave-one-out and mean nothing.

CLI:  python -m bench.surrogate loo
      python -m bench.surrogate predict swiglu --params 29.6 --corpus tinystories
"""

from __future__ import annotations

import argparse
import math

import numpy as np

# (knob, class, delta nats, se or None, params in millions, corpus, path, source)
ARMS = [
    ("swiglu", "arch", -0.0516, 0.0058, 4.7, "wt2", "fp32", "MLP shape"),
    ("swiglu", "arch", -0.0546, 0.0037, 13.0, "wt2", "fp32", "MLP shape"),
    ("swiglu", "arch", -0.0295, 0.0213, 4.7, "wt2", "int", "SwiGLU integer path"),
    ("rmsnorm", "arch", +0.0107, None, 13.0, "wt2", "fp32", "method screen"),
    ("loop3", "arch", +0.0488, None, 8.66, "wt2", "fp32", "depth sharing"),
    ("loop4", "arch", +0.0191, None, 17.0, "tinystories", "fp32", "depth reference"),
    ("share_mlp", "arch", +0.3668, 0.0757, 15.0, "wt2", "fp32", "where depth capacity lives"),
    ("share_attn", "arch", -0.0732, 0.0873, 22.3, "wt2", "fp32", "where depth capacity lives"),
    ("attn_mean", "lesion", +3.0144, None, 29.6, "wt2", "fp32", "ablate_attn"),
    ("pos_zero", "lesion", +2.2555, None, 29.6, "wt2", "fp32", "ablate_attn"),
    ("q2", "quant", -0.0449, None, 4.7, "wt2", "fp32", "bit-width frontier"),
    ("q4", "quant", +0.0606, None, 4.7, "wt2", "fp32", "bit-width frontier"),
    ("q8", "quant", +0.0813, None, 4.7, "wt2", "fp32", "bit-width frontier"),
    ("ternary_ef", "quant", +0.2979, 0.2266, 4.7, "wt2", "fp32", "ternary error feedback"),
    ("int_gemm", "quant", +0.0060, 0.0084, 4.7, "wt2", "int", "integer path"),
    ("int_dw", "quant", -0.0431, 0.1119, 4.7, "wt2", "int", "integer path"),
    ("int_head_ternary", "quant", +0.4265, 0.1911, 4.7, "wt2", "int", "ternary head"),
    ("int_head_int8", "quant", +0.0825, 0.1518, 4.7, "wt2", "int", "int8 head"),
    ("emb4", "quant", +0.0127, 0.0001, 29.6, "tinystories", "fp32", "artifact metrics"),
    ("emb3", "quant", +0.0759, None, 29.6, "tinystories", "fp32", "compressing the tables"),
    ("emb2", "quant", +2.9009, None, 29.6, "tinystories", "fp32", "compressing the tables"),
    ("distil_soft", "quant", +0.0355, None, 13.0, "wt2", "fp32", "distillation"),
    ("lion_lr5", "opt", +0.5799, 0.1640, 4.7, "wt2", "fp32", "method screen"),
    ("lion_lr10", "opt", +0.2725, 0.1590, 4.7, "wt2", "fp32", "method screen"),
    ("sgd_nesterov", "opt", +2.2242, 0.2020, 4.7, "wt2", "fp32", "method screen"),
    ("lr_half", "opt", -0.0524, 0.1710, 4.7, "wt2", "fp32", "method screen"),
    ("lr2x", "opt", +0.4098, 0.2000, 4.7, "wt2", "fp32", "method screen"),
    ("muon", "opt", -0.1877, 0.0027, 4.7, "wt2", "fp32", "muon"),
    ("adam8", "opt", -0.0583, 0.0621, 4.7, "wt2", "int", "Adam8 quality arm"),
    ("grad_rule", "opt", -0.0881, 0.0079, 4.7, "wt2", "int", "searched rules"),
    ("rule_clip", "opt", -0.0005, None, 4.7, "wt2", "int", "searched rules"),
    ("rule_tag", "opt", +0.0362, None, 4.7, "wt2", "int", "searched rules"),
    ("rule_mix", "opt", +0.4433, None, 4.7, "wt2", "int", "searched rules"),
    ("boundary_a0.5", "opt", -0.0637, 0.0091, 4.7, "wt2", "int", "boundary surrogate"),
    ("boundary_a1.0", "opt", -0.0356, 0.0043, 4.7, "wt2", "int", "boundary surrogate"),
    ("boundary_s0.05", "opt", -0.0984, 0.0108, 4.7, "wt2", "int", "boundary width"),
    ("boundary_s0.10", "opt", -0.0820, 0.0106, 4.7, "wt2", "int", "boundary width"),
    ("boundary_s0.15", "opt", -0.0717, 0.0101, 4.7, "wt2", "int", "boundary width"),
    ("grad+boundary", "opt", -0.1389, 0.0103, 4.7, "wt2", "int", "composition"),
    ("batch4", "batch", -0.0506, 0.0240, 4.7, "wt2", "int", "batch axis"),
    ("batch8", "batch", -0.0490, 0.0102, 4.7, "wt2", "int", "batch axis"),
    ("batch_ramp", "batch", +0.0905, 0.0140, 4.7, "wt2", "int", "batch axis"),
    ("batch32", "batch", +0.1880, None, 4.7, "wt2", "int", "batch axis"),
    ("mtp_l03", "aux", +2.0499, 0.3074, 4.7, "wt2", "fp32", "multi-token prediction"),
    ("mtp_l01", "aux", +0.6792, None, 4.7, "wt2", "fp32", "multi-token prediction"),
]

FIELDS = ("knob", "klass", "delta", "se", "params", "corpus", "path", "src")


def load():
    return [dict(zip(FIELDS, row, strict=True)) for row in ARMS]


def _mean(xs):
    return sum(xs) / len(xs)


def _sd(xs):
    if len(xs) < 2:
        return None
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def predict(arm, train):
    """Return (mu, unc, source) for the arm's paired delta given the other arms."""
    same = [a for a in train if a["knob"] == arm["knob"]]
    if same:
        deltas = [a["delta"] for a in same]
        sd = _sd(deltas)
        # Transfer uncertainty: the spread where we have it, the pooled se where
        # we do not. A single reading carries only its own se.
        unc = sd if sd is not None else (same[0]["se"] or 0.05)
        # Rung transfer, priced from the two knobs measured at two rungs: they
        # moved 0.003 and 0.030 nats per octave of parameters.
        span = abs(math.log2(arm["params"] / _mean([a["params"] for a in same])))
        return _mean(deltas), math.hypot(abs(unc), 0.03 * span), "knob"
    pool = [a for a in train if a["klass"] == arm["klass"]]
    if not pool:
        pool = list(train)
    ws, ds = [], []
    for a in pool:
        w = math.exp(-abs(math.log2(a["params"] / arm["params"])))
        if a["corpus"] != arm["corpus"]:
            w *= 0.5
        if a["path"] != arm["path"]:
            w *= 0.7
        ws.append(w)
        ds.append(a["delta"])
    tot = sum(ws)
    mu = sum(w * d for w, d in zip(ws, ds, strict=True)) / tot
    var = sum(w * (d - mu) ** 2 for w, d in zip(ws, ds, strict=True)) / tot
    return mu, math.sqrt(var), "class"


def loo(arms=None):
    arms = arms or load()
    rows = []
    for i, arm in enumerate(arms):
        rest = arms[:i] + arms[i + 1 :]
        mu, unc, src = predict(arm, rest)
        rows.append({**arm, "pred": mu, "unc": unc, "src": src, "err": mu - arm["delta"]})
    return rows


def summary(rows, gate=0.05):
    errs = [abs(r["err"]) for r in rows]
    # Would the surrogate have killed an arm that in fact beat the gate?
    false_kill = [r for r in rows if r["delta"] <= -gate and r["pred"] - 2 * r["unc"] > -gate]
    # Would it have waved through an arm that in fact lost?
    missed = [r for r in rows if r["delta"] >= +gate and r["pred"] < +gate]
    return {
        "n": len(rows),
        "mae": _mean(errs),
        "median": sorted(errs)[len(errs) // 2],
        "p90": sorted(errs)[int(0.9 * (len(errs) - 1))],
        "same_knob_mae": _mean([abs(r["err"]) for r in rows if r["src"] == "knob"])
        if any(r["src"] == "knob" for r in rows)
        else None,
        "new_knob_mae": _mean([abs(r["err"]) for r in rows if r["src"] == "class"])
        if any(r["src"] == "class" for r in rows)
        else None,
        "false_kills": [(r["knob"], r["delta"], r["pred"], r["unc"]) for r in false_kill],
        "missed": [(r["knob"], r["delta"], r["pred"]) for r in missed],
    }


def _design(arms, klass=None):
    """Ridge design: class one-hots, log parameters, corpus, path."""
    klass = klass or sorted({a["klass"] for a in arms})
    rows = []
    for a in arms:
        rows.append([1.0]
                    + [1.0 if a["klass"] == k else 0.0 for k in klass]
                    + [math.log2(a["params"] / 4.7),
                       1.0 if a["corpus"] == "wt2" else 0.0,
                       1.0 if a["path"] == "int" else 0.0])
    return np.array(rows), klass


def ridge_loo(arms=None, lam=1.0, target=None):
    """Leave-one-arm-out MAE of a linear model on run metadata."""
    arms = arms or load()
    X, _ = _design(arms)
    y = np.array([target(a) if target else a["delta"] for a in arms])
    errs = []
    for i in range(len(arms)):
        keep = np.ones(len(arms), dtype=bool)
        keep[i] = False
        Xi, yi = X[keep], y[keep]
        w = np.linalg.solve(Xi.T @ Xi + lam * np.eye(Xi.shape[1]), Xi.T @ yi)
        errs.append(abs(X[i] @ w - y[i]))
    return float(np.mean(errs)), float(np.median(errs))


def control(lam=1.0):
    """Does the pipeline recover a law that does exist? Fit a known one."""
    arms = load()
    law = lambda a: 0.30 * math.log2(a["params"] / 4.7)  # noqa: E731
    mae, med = ridge_loo(arms, lam, law)
    zero = _mean([abs(law(a)) for a in arms])
    return mae, med, zero


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_loo = sub.add_parser("loo", help="leave one arm out")
    p_loo.add_argument("--gate", type=float, default=0.05)
    p_loo.add_argument("--all", action="store_true", help="print every row")
    p_mod = sub.add_parser("models", help="ridge vs trivial, plus a synthetic control")
    p_mod.add_argument("--lam", type=float, default=1.0)
    p_pr = sub.add_parser("predict")
    p_pr.add_argument("knob")
    p_pr.add_argument("--klass", default="arch")
    p_pr.add_argument("--params", type=float, default=4.7)
    p_pr.add_argument("--corpus", default="wt2")
    p_pr.add_argument("--path", default="int")
    args = ap.parse_args(argv)

    if args.cmd == "loo":
        rows = loo()
        s = summary(rows, gate=args.gate)
        print(f"arms {s['n']}  mae {s['mae']:.4f}  median {s['median']:.4f}  p90 {s['p90']:.4f}")
        if s["same_knob_mae"] is not None:
            print(f"  knob seen before: mae {s['same_knob_mae']:.4f}")
        if s["new_knob_mae"] is not None:
            print(f"  knob never seen:  mae {s['new_knob_mae']:.4f}")
        print(f"  false kills at gate {args.gate}: {len(s['false_kills'])}  missed loses: {len(s['missed'])}")
        for k, d, p, u in s["false_kills"]:
            print(f"    FALSE KILL {k:20s} true {d:+.4f} pred {p:+.4f} +- {u:.4f}")
        if args.all:
            for r in sorted(rows, key=lambda r: -abs(r["err"])):
                print(
                    f"  {r['knob']:20s} true {r['delta']:+.4f} pred {r['pred']:+.4f} "
                    f"+- {r['unc']:.4f} err {r['err']:+.4f} [{r['src']}]"
                )
        return rows

    if args.cmd == "models":
        deltas = [a["delta"] for a in load()]
        zero = _mean([abs(d) for d in deltas])
        med0 = sorted(abs(d) for d in deltas)[len(deltas) // 2]
        mae, med = ridge_loo(lam=args.lam)
        c_mae, c_med, c_zero = control(args.lam)
        print(f"real deltas: zero predictor mae {zero:.4f} median {med0:.4f}")
        print(f"             ridge mae {mae:.4f} median {med:.4f}")
        print(f"control (law = 0.30*log2(params/4.7)): ridge mae {c_mae:.4f} "
              f"median {c_med:.4f} vs zero {c_zero:.4f}")
        return None

    arm = {"knob": args.knob, "klass": args.klass, "params": args.params, "corpus": args.corpus, "path": args.path}
    mu, unc, src = predict(arm, load())
    print(f"{args.knob}: {mu:+.4f} nats +- {unc:.4f} (from {src})")
    return mu


if __name__ == "__main__":
    main()
