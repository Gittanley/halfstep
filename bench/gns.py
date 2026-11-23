"""Gradient noise scale: the batch size above which extra samples buy little.

Estimator (McCandlish et al. 2018, "An Empirical Model of Large-Batch Training"). For a mean over B
samples, E[|G_B|^2] = |G|^2 + tr(Sigma)/B, so two INDEPENDENT batches drawn at the same parameters give

    tr(Sigma) = (|G_a|^2 - |G_b|^2) * a * b / (b - a)
    |G|^2     = |G_b|^2 - tr(Sigma) / b
    B_noise   = tr(Sigma) / |G|^2

Below B_noise a step is compute-limited (more samples per step is nearly free progress); far above it a
step is step-limited (more samples buy almost nothing). The optimiser still sees the full `big` batch, so
this measures the model on the path it would take anyway; it is not a second training run.

Purpose: the measured +0.188-nat penalty for batch 32 at equal tokens (micro/wt2, sd 0.009) has no
explanation yet. If B_noise is near 8-16 there, batch 32 is past the knee and the penalty is structural.
"""

import argparse
import math
from dataclasses import replace

import numpy as np
import torch

from trainer import configs
from trainer.data import Shards
from trainer.loop import lr_at, make_optimizer
from trainer.model import TinyLM, n_params


def noise_scale(norm_a2, norm_b2, a, b):
    """(tr Sigma, |G|^2, B_noise) from the mean squared gradient norm at two batch sizes."""
    if b <= a:
        raise ValueError("bigger batch must be larger, got a=%d b=%d" % (a, b))
    tr_sigma = (norm_a2 - norm_b2) * a * b / (b - a)
    g2 = norm_b2 - tr_sigma / b
    if g2 <= 0:
        return float(tr_sigma), float(g2), float("inf")
    return float(tr_sigma), float(g2), float(tr_sigma / g2)


def grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return math.sqrt(total)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--shards", default="data/shards_wt2")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--small", type=int, default=8)
    ap.add_argument("--big", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ckpt", action="store_true", help="activation checkpointing: needed for batch 32 at reference")
    args = ap.parse_args(argv)

    rung = configs.get(args.rung)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = Shards(args.shards)
    gen = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    mcfg = replace(rung.model, checkpoint=True) if args.ckpt else rung.model
    model = TinyLM(mcfg).to(dev).train()
    cfg = replace(rung.train, device=dev, seed=args.seed)
    opt = make_optimizer(model, cfg)
    seq = cfg.seq_len
    print(
        "rung %s, %d params, %s, batch %d vs %d, %d steps, lr %.2e"
        % (args.rung, n_params(model), args.shards, args.small, args.big, args.steps, cfg.lr)
    )

    rows = []
    for step in range(args.steps):
        x, y = data.batch(args.big, seq, gen)
        x = torch.from_numpy(x).to(dev)
        y = torch.from_numpy(y).to(dev)
        # independent draw for the small estimate: a subset of the same batch would correlate the two
        xa, ya = data.batch(args.small, seq, gen)
        xa = torch.from_numpy(xa).to(dev)
        ya = torch.from_numpy(ya).to(dev)
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_a = model.loss(model(xa), ya)
        loss_a.backward()
        na2 = grad_norm(model) ** 2

        opt.zero_grad(set_to_none=True)
        loss_b = model.loss(model(x), y)
        loss_b.backward()
        nb2 = grad_norm(model) ** 2

        if cfg.clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        rows.append((step, lr, float(loss_b.detach()), na2, nb2))

    report(rows, args.small, args.big, args.steps)


def report(rows, small, big, steps):
    print("\n   step      lr       loss      |Ga|^2      |Gb|^2    tr(Sig)     |G|^2   B_noise")
    for step, lr, loss, na2, nb2 in rows[:: max(1, steps // 10)]:
        tr, g2, bn = noise_scale(na2, nb2, small, big)
        print("  %5d  %7.2e  %8.4f  %10.4e  %10.4e  %10.4e  %10.4e  %8.2f" % (step, lr, loss, na2, nb2, tr, g2, bn))

    edge = max(1, len(rows) // 5)
    for label, sl in (("first 20%", rows[:edge]), ("middle", rows[edge:-edge]), ("last 20%", rows[-edge:])):
        if not sl:
            continue
        na2 = float(np.mean([r[3] for r in sl]))
        nb2 = float(np.mean([r[4] for r in sl]))
        tr, g2, bn = noise_scale(na2, nb2, small, big)
        med = float(np.median([noise_scale(r[3], r[4], small, big)[2] for r in sl]))
        print(
            "%-9s mean |Ga|^2 %.4e  |Gb|^2 %.4e  tr(Sig) %.4e  |G|^2 %.4e  B_noise %8.2f (median %8.2f)"
            % (label, na2, nb2, tr, g2, bn, med)
        )


if __name__ == "__main__":
    main()
