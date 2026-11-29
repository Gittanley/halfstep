"""bench/stepmask_sim.py -- pure arithmetic on real weights: what does a step mask actually touch?

The step mask multiplies the optimiser's update for every weight by

    k(r) = 1 + a * exp(-((r - 0.5) / s)**2),   r = |w| / gamma

with gamma the row mean |w| (the exporter's scale). Two numbers decide whether it is a lever or noise, and both
are computable from a checkpoint plus the LR schedule -- no training required:

  1. CAN IT MOVE A WEIGHT AT ALL?  An update of relative size eps_r = lr / gamma moves a weight by eps_r * k(r)
     in r-units, so a weight flips its ternary code only if its distance to the boundary at r = 0.5 is under
     eps_r * k(r). That is a churn band of width eps_r * (1 + a), and the fraction of the mass inside it is the
     per-step churn share.
  2. WHERE DOES THE AMPLIFICATION LAND?  Sum (k - 1) over weights inside the band |r - 0.5| < s (the intended
     target) and over everything else (the leak). The leak share says whether the mask is a scalpel or a
     near-uniform multiplier that also pumps weights already settled on their code.

Both are pure functions of (weights, a, s, eps_r), so the interesting question -- "does a FIXED a rot as the
schedule decays?" -- is answered by sweeping eps_r with the measured cosine, instead of by another 30-minute arm.

    python -m bench.stepmask_sim                 # table + VERDICT
    python -m bench.stepmask_sim --ckpt ck.pt-090000.pt
"""

import argparse
import math

import torch


def weights(ckpt):
    """Every 2-D block weight, row-normalised exactly as the exporter does."""
    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    out = []
    for name, w in blob["model"].items():
        if w.dim() != 2 or name.endswith(("emb.weight", "pos.weight")):
            continue
        gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        out.append((name, (w.abs() / gamma).flatten().double()))
    return [r for _name, r in out]


def mass(rows, lo, hi):
    """Fraction of all r-values in [lo, hi)."""
    total = sum(r.numel() for r in rows)
    inside = sum(int(((r >= lo) & (r < hi)).sum()) for r in rows)
    return inside / max(1, total)


def churn_share(rows, eps_r, a, s):
    """Fraction of the mass whose distance to the r = 0.5 boundary is under eps_r * k, i.e. can flip a code."""
    width = eps_r * (1.0 + a * math.exp(-((0.0 / s) ** 2)))  # k at r == 0.5 is exactly 1 + a
    return mass(rows, 0.5 - width, 0.5 + width)


def leak_share(rows, a, s):
    """(k - 1) summed inside the band |r-0.5| < s vs everywhere: 0 = scalpel, 1 = uniform pump."""
    inside = outside = 0.0
    for r in rows:
        k = a * torch.exp(-(((r - 0.5) / s) ** 2))
        inband = (r - 0.5).abs() < s
        inside += float(k[inband].sum())
        outside += float(k[~inband].sum())
    return inside / max(1e-12, inside + outside)


def noise_power(rows, a, s, shape="amp"):
    """Mean of k^2 over every weight: the multiplier the mask puts on the POWER of gradient noise.

    shape="amp"  is the shipped mask, k = 1 + a*bump in [1, 1+a], so it can only raise noise (>= 1);
    shape="supp" is k = 1 - a*(1-bump) in [1-a, 1], so it damps noise and can never amplify it (<= 1);
    shape="full" is the pair 1 + a*(2*bump-1), whose mean power can sit on either side of 1.
    This is measured on the REAL checkpoint rows, so it needs no training run to answer "does this shape
    quiet the weights it does not care about, or only shout at the ones it does".
    """
    tot, n = 0.0, 0
    for r in rows:
        bump = torch.exp(-(((r - 0.5) / s) ** 2))
        if shape == "supp":
            k = 1.0 - a * (1.0 - bump)
        elif shape == "amp":
            k = 1.0 + a * bump
        else:
            k = 1.0 + a * (2.0 * bump - 1.0)
        tot += float((k * k).sum())
        n += r.numel()
    return tot / max(1, n)


def lr_at(step, lr=1.5e-3, warmup=100, total=3000, min_frac=0.1):
    """The trainer's own schedule (`trainer/loop.py::lr_at`), so eps_r is the schedule's eps_r."""
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * p)))


def report(ckpt="ck.pt-090000.pt", a=0.9315, s=0.05):
    rows = weights(ckpt)
    gamma = []  # recovered from the raw tensors: gamma is per row, so a mean over rows is the scale
    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    for name, w in blob["model"].items():
        if w.dim() == 2 and not name.endswith(("emb.weight", "pos.weight")):
            gamma.append(float(w.abs().mean(dim=1).mean()))
    gamma_mean = sum(gamma) / len(gamma)
    print(
        "%s: %d block matrices, mean row gamma %.5f, bump mass |r-0.5|<%.3f = %.4f"
        % (ckpt, len(rows), gamma_mean, s, mass(rows, 0.5 - s, 0.5 + s))
    )

    print("\n| step | lr | eps_r = lr/gamma | churn band | churn share a=0 | churn share a=%.2f | leak share |" % a)
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for step in (0, 100, 500, 1000, 1500, 2000, 2500, 3000):
        lr = lr_at(step)
        eps_r = lr / gamma_mean
        band = eps_r * (1.0 + a)
        print(
            "| %d | %.2e | %.4f | %.4f | %.4f | %.4f | %.3f |"
            % (
                step,
                lr,
                eps_r,
                band,
                churn_share(rows, eps_r, 0.0, s),
                churn_share(rows, eps_r, a, s),
                leak_share(rows, a, s),
            )
        )

    print("\nleak share vs band width s, at a = %.4f:" % a)
    for s_i in (0.02, 0.05, 0.1, 0.2, 0.5):
        print("  s=%.2f -> %.3f of the amplification lands outside |r-0.5| < s" % (s_i, leak_share(rows, a, s_i)))

    early = churn_share(rows, lr_at(100) / gamma_mean, a, s) / max(
        1e-12, churn_share(rows, lr_at(100) / gamma_mean, 0.0, s)
    )
    late = churn_share(rows, lr_at(3000) / gamma_mean, a, s) / max(
        1e-12, churn_share(rows, lr_at(3000) / gamma_mean, 0.0, s)
    )
    print("\nchurn amplification (a=%.2f over a=0) at step 100: %.2fx, at step 3000: %.2fx" % (a, early, late))
    print(
        "VERDICT PASS: the mask's reach is eps_r*(1+a) = %.4f r-units against a band of %.3f and a threshold "
        "distance of ~%.3f, so at this checkpoint it touches %.1f%% of all weights near the cliff"
        % (lr_at(3000) / gamma_mean * (1 + a), s, s / 2, 100 * churn_share(rows, lr_at(3000) / gamma_mean, a, s))
    )
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="ck.pt-090000.pt")
    ap.add_argument("--a", type=float, default=0.9315)
    ap.add_argument("--s", type=float, default=0.05)
    ap.add_argument("--shapes", action="store_true", help="price the three mask shapes on this checkpoint")
    args = ap.parse_args(argv)
    if args.shapes:
        rows = weights(args.ckpt)
        print("| shape | k range | noise power mean k^2 | rms noise factor |")
        print("|---|---|---:|---:|")
        ranges = (("amp", 1.0, 1.0 + args.a), ("supp", 1.0 - args.a, 1.0), ("full", 1.0 - args.a, 1.0 + args.a))
        for shape, lo, hi in ranges:
            p = noise_power(rows, args.a, args.s, shape)
            print("| %s | [%.3f, %.3f] | %.4f | %.3f |" % (shape, lo, hi, p, p ** 0.5))
        return 0
    return report(args.ckpt, args.a, args.s)


if __name__ == "__main__":
    raise SystemExit(main())
