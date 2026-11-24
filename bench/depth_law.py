"""Two closed forms about the ternary threshold, both checkable without a GPU.

1. Per-layer amplitude. `ternary_boundary` scales the backward pass by `k = 1 + a(2g-1)` with
   `g = exp(-((r-0.5)/s)^2)` and `r = |w|/gamma`. What a layer can feel is the VARIANCE of that
   multiplier over its own weights, `V_l(s) = mean((2g-1)^2)`, which is exactly computable from a
   checkpoint. Equalising V per layer gives `a_l = a0 * sqrt(Vbar / V_l)`, so one global amplitude
   currently spends its budget unevenly; this file says how unevenly.

2. Layer/depth flip law. The fraction of a layer's codes that flip should scale with the mass of
   weights sitting inside the bump (`|r - 0.5| < s`). This file fits `flip_l ~ A * near_l^p *
   (1 - tau)^q` on the measured diag rows, leave-one-run-out, with a permutation control.

Both are measurements of what is, not claims about what should train better; an arm decides that.
"""

import argparse
import json

import numpy as np
import torch
from scipy.optimize import least_squares

SHAPES = (0.05, 0.10, 0.25, 0.50)


def _ratio(w):
    gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    return (w.abs() / gamma).numpy()


def _bump(r, s):
    return np.exp(-(((r - 0.5) / s) ** 2))


def geometry(w, s):
    """(multiplier variance, band mass) for one layer at one bump width."""
    g = _bump(_ratio(w), s)
    return float(np.mean((2.0 * g - 1.0) ** 2)), float(np.mean(np.abs(g - 0.5) < 0.5 * 0.5))


def checkpoint_rows(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = ck.get("model", ck)
    return [(k, v.float()) for k, v in sd.items() if v.dim() == 2 and k.endswith("weight")]


def near_curve(w, s):
    """Fraction of a layer's weights inside the bump: the quantity a flip needs to happen."""
    r = _ratio(w)
    return float(np.mean(np.abs(r - 0.5) < s))


def width_for_target(nears, s_grid, target):
    """Smallest width on the grid whose mean near-mass reaches the target, per layer."""
    out = []
    for n in nears:
        hit = [s for s, m in zip(s_grid, n, strict=True) if m >= target]
        out.append(hit[0] if hit else float("nan"))
    return np.array(out)


def amplitudes(v, a0=0.5):
    """a_l from equal per-layer multiplier variance, normalised so the mean a is a0."""
    want = a0 * np.sqrt(float(np.mean(v)) / np.asarray(v))
    return np.clip(want, 0.0, 1.0), want


def flip_rows(path):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    out = []
    for run in d["runs"]:
        rows = run["diag"]
        last = rows[-1]["step"] or 1
        for r in rows:
            out.append((run["label"], r, r["step"] / last))
    return out


def flip_layers(rows):
    """layer index -> (near, flip, tau) triples over every measured row."""
    layers = sorted({int(k[4:]) for _, r, _ in rows for k in r if k.startswith("flip") and k != "flip"})
    data = {}
    for i in layers:
        data[i] = np.array(
            [[r[f"near{i}"], r[f"flip{i}"], tau] for _, r, tau in rows if f"near{i}" in r], dtype=float
        )
    return data


def fit_law(d, p0=(1.0, 1.0, 1.0)):
    """flip = A * near^p * (1 - tau)^q, pooled over layers."""
    near = np.concatenate([v[:, 0] for v in d.values()])
    flip = np.concatenate([v[:, 1] for v in d.values()])
    tau = np.concatenate([v[:, 2] for v in d.values()])

    def resid(p):
        return p[0] * np.power(np.maximum(near, 1e-9), p[1]) * np.power(np.maximum(1 - tau, 1e-6), p[2]) - flip

    return least_squares(resid, np.array(p0), max_nfev=2000).x


def fit_law_score(d, p):
    near = np.concatenate([v[:, 0] for v in d.values()])
    flip = np.concatenate([v[:, 1] for v in d.values()])
    tau = np.concatenate([v[:, 2] for v in d.values()])
    pred = p[0] * np.power(np.maximum(near, 1e-9), p[1]) * np.power(np.maximum(1 - tau, 1e-6), p[2])
    return float(np.mean(np.abs(pred - flip))), float(np.corrcoef(pred, flip)[0, 1])


def loo_by_run(rows):
    """Refit the law with one run held out, score on it: does the form generalise across runs?"""
    runs = sorted({label for label, _, _ in rows})
    errs = []
    for held in runs:
        tr = [(a, r, t) for a, r, t in rows if a != held]
        te = [(a, r, t) for a, r, t in rows if a == held]
        if not tr or not te:
            continue
        p = fit_law(flip_layers(tr))
        errs.append(fit_law_score(flip_layers(te), p)[0])
    return float(np.mean(errs)) if errs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ck.pt-090000.pt")
    ap.add_argument("--diag", default="logs/diag_gym.json")
    ap.add_argument("--out", default="logs/depth_law.json")
    args = ap.parse_args()

    rows = checkpoint_rows(args.ckpt)
    print("layer geometry from %s (%d weight matrices)" % (args.ckpt, len(rows)))
    print("%-22s %10s %10s %10s %10s" % ("layer", *["V(s=%.2f)" % s for s in SHAPES]))
    per_shape = {s: [] for s in SHAPES}
    names = []
    for k, w in rows:
        names.append(k)
        for s in SHAPES:
            v, _ = geometry(w, s)
            per_shape[s].append(v)
        print("%-22s %10.5f %10.5f %10.5f %10.5f" % (k, *[per_shape[s][-1] for s in SHAPES]))

    print("\nequalising V at s=0.25 spends the amplitude unevenly (a0 = 0.5 mean):")
    a_l, want = amplitudes(per_shape[0.25], 0.5)
    for k, a, w_ in zip(names, a_l, want, strict=True):
        if not k.startswith("blocks."):
            print("  %-22s a=%6.3f (unclipped %6.3f)" % (k, a, w_))
    spread = float(np.max(a_l) / max(np.min(a_l), 1e-9))
    print("  spread max/min over %d matrices: %.2fx" % (len(a_l), spread))

    print()
    print("band mass near_l(s) and the width that hits a common target:")
    grid = (0.05, 0.10, 0.15, 0.25, 0.35, 0.50)
    nears = [[near_curve(w, s) for s in grid] for _, w in rows]
    spread_near = max(n[3] for n in nears) / min(n[3] for n in nears)
    print("  near(s=0.25) spread over %d matrices: %.3fx" % (len(nears), spread_near))
    for target in (0.10, 0.25, 0.50):
        ws = width_for_target(nears, grid, target)
        ok = ws[~np.isnan(ws)]
        print("  target near=%.2f -> widths {min %.2f, max %.2f} over %d matrices"
              % (target, ok.min(), ok.max(), len(ok)))

    rows_d = flip_rows(args.diag)
    d = flip_layers(rows_d)
    p = fit_law(d)
    mae, r = fit_law_score(d, p)
    print("\nflip law on %d rows, %d layers:" % (sum(len(v) for v in d.values()), len(d)))
    print("  fit: flip = %.4f * near^%.3f * (1-tau)^%.3f" % (p[0], p[1], p[2]))
    print("  in-sample MAE %.5f, corr %.3f | leave-one-run-out MAE %.5f" % (mae, r, loo_by_run(rows_d)))
    rng = np.random.default_rng(0)
    shuffled = {i: np.c_[v[:, 0], rng.permutation(v[:, 1]), v[:, 2]] for i, v in d.items()}
    ps = fit_law(shuffled)
    print("  control, flip permuted inside the file: MAE %.5f, corr %.3f" % fit_law_score(shuffled, ps))
    obs = np.concatenate([[x[1] for x in v] for v in d.values()])
    print("  observed flip mean %.5f max %.5f" % (obs.mean(), obs.max()))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(
            {"shapes": {str(s): per_shape[s] for s in SHAPES}, "names": names, "a": a_l.tolist(),
             "fit": [float(x) for x in p], "mae": mae, "loo": loo_by_run(rows_d)}, fh, indent=1,
        )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
