"""First-order screen for candidate update rules on the MEASURED dump.

The replay reproduces every measured dw at R2 1.000000 (bench/ste_engines.py), so at any dumped
state the exact gradient and the moments are known. From ONE state, the rule with the larger
-g.u decreases the loss faster to first order; that is a screen, not a verdict, because a rule
that changes the trajectory is judged by training it (bench/rule_screen.py), and a linear model
cannot see a second-order gain.

Reported per rule, over the real rows: descent -g.u, step size |u|, cosine cos(u, g), and the
descent split by |g| quintile so a denoising gain (help on small gradients) is visible.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from trainer.steopt import RULES, _make_grad

BETAS = (0.9, 0.95)
WD = 0.1


def units(d, c=0.1119, b=4.2017):
    """Bias-corrected moments and every rule's normalised update, from the stored pre-step state."""
    t = d["step"].astype(np.float64) + 1
    g = torch.tensor(d["g"].astype(np.float64))
    m = torch.tensor(d["m"].astype(np.float64))
    v = torch.tensor(d["v"].astype(np.float64))
    # the dump stores PRE-step moments: the optimiser updates them before it uses them
    b1, b2 = BETAS
    mh = (b1 * m + (1 - b1) * g) / torch.tensor(1 - b1**t)
    vh = (b2 * v + (1 - b2) * g * g) / torch.tensor(1 - b2**t)
    fns = {name: fn for name, fn in RULES.items() if name != "grad"}
    fns["grad"] = _make_grad(c, b)
    out = {}
    for name, fn in fns.items():
        u = torch.nan_to_num(fn(g, mh, vh)).numpy()
        out[name] = u
    return g.numpy(), mh.numpy(), vh.numpy(), out


def table(g, rules):
    rows = []
    base = None
    for name, u in rules.items():
        desc = float(np.mean(-g * u))
        base = desc if base is None else base
        rows.append(
            {
                "rule": name,
                "descent": desc,
                "rel_descent": desc / base,
                "abs_u": float(np.mean(np.abs(u))),
                "cos_g": float(np.mean(u * g / (np.abs(u) * np.abs(g) + 1e-30))),
            }
        )
    return rows


def by_quintile(g, rules):
    q = np.quantile(np.abs(g), [0.2, 0.4, 0.6, 0.8])
    idx = np.searchsorted(q, np.abs(g))
    out = {}
    for name, u in rules.items():
        out[name] = [float(np.mean(-g[idx == i] * u[idx == i])) for i in range(5)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="data/ste_dump.npz")
    ap.add_argument("--c", type=float, default=0.1119)
    ap.add_argument("--b", type=float, default=4.2017)
    a = ap.parse_args()
    d = np.load(a.dump)
    g, mh, vh, rules = units(d, a.c, a.b)
    # sanity: the replay must reproduce the measured direction, else the whole screen is off
    meas = d["dw"] / d["lr"]
    w = d["w"].astype(np.float64)
    # dw/lr = -(u + wd*w): the decay is part of what the optimiser applied, and is rule-independent
    resid = np.mean(np.abs(-(rules["adam"] + WD * w) - meas)) / np.mean(np.abs(meas))
    print("replay vs measured dw/lr: mean relative residual %.2e" % resid)
    print("\n%-6s %12s %10s %9s %9s" % ("rule", "descent", "vs adam", "|u|", "cos(u,g)"))
    for r in table(g, rules):
        print(
            "%-6s %12.5f %10.4f %9.5f %9.4f"
            % (r["rule"], r["descent"], r["rel_descent"], r["abs_u"], r["cos_g"])
        )
    print("\ndescent per |g| quintile (small -> large)")
    for name, v in by_quintile(g, rules).items():
        print("%-6s %s" % (name, " ".join("%9.5f" % x for x in v)))
    early = d["step"] < 20
    print("\nearly (step<20) vs late descent, -g.u")
    for name, u in rules.items():
        print(
            "%-6s %12.5f %12.5f"
            % (name, float(np.mean(-g[early] * u[early])), float(np.mean(-g[~early] * u[~early])))
        )


if __name__ == "__main__":
    main()
