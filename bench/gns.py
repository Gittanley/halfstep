"""Gradient noise scale: the batch size above which extra samples buy little.

Estimator (McCandlish et al. 2018, "An Empirical Model of Large-Batch Training"). For a mean over B
samples, `E[|G_B|^2] = |G|^2 + tr(Sigma)/B`, a straight line in `1/B`: the intercept is the true gradient
norm squared and the slope is the gradient noise `tr(Sigma)`. So

    B_noise = tr(Sigma) / |G|^2   (slope / intercept of |G_B|^2 against 1/B)

The first version of this tool took ONE pair of draws (a=8, b=32) and solved the two-point system. That
estimator is unusable at this model size: `|G|^2` is 0.09-2, the draw-to-draw spread of `|G_B|^2` is the
same order, so `tr(Sigma)` came out NEGATIVE on 3 of 60 micro steps and `B_noise` swung between 2 and 60.
Now every size in `--sizes` is averaged over `--reps` independent draws and the line is fitted by least
squares, which is the estimator the paper actually specifies.

Protocol: measure at ONE parameter state (fresh init, or `--warm-start PATH`), no optimiser step, no
learning-rate schedule involved, so the answer is a property of the state and not of the path.

    python -m bench.gns --rung micro --sizes 2,4,8,16,32 --reps 4
    python -m bench.gns --rung reference --warm-start ck.pt-090000.pt --sizes 4,8,16 --reps 2
"""

import argparse

import numpy as np
import torch

from trainer import configs
from trainer.data import Shards
from trainer.loop import load_ckpt
from trainer.model import TinyLM, n_params
from trainer.qat import apply_qat


def grad_norm_sq(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total


def sample_norms(model, data, gen, sizes, reps, seq, dev):
    """Mean squared gradient norm per batch size, `reps` independent draws each."""
    out = {}
    for b in sizes:
        acc = 0.0
        for _ in range(reps):
            x, y = data.batch(b, seq, gen)
            model.zero_grad(set_to_none=True)
            model.loss(model(torch.from_numpy(x).to(dev)), torch.from_numpy(y).to(dev)).backward()
            acc += grad_norm_sq(model)
        out[b] = acc / reps
    model.zero_grad(set_to_none=True)
    return out


def fit_noise(sizes, means):
    """(tr Sigma, |G|^2, B_noise) from a least-squares line of |G_B|^2 against 1/B."""
    inv = np.array([1.0 / b for b in sizes])
    y = np.array([means[b] for b in sizes])
    slope, intercept = np.polyfit(inv, y, 1)
    # a negative slope is a negative tr(Sigma): unphysical, and it showed up on 3 of 60 measured micro steps,
    # so both impossible branches report "no finite noise scale" instead of a number
    if intercept <= 0.0 or slope <= 0.0:
        return slope, intercept, float("inf")
    return slope, intercept, slope / intercept


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--shards", default="data/shards_wt2")
    ap.add_argument("--sizes", default="2,4,8,16,32")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warm-start", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--qat",
        default="none",
        choices=("none", "acts"),
        help="wrap the model in the ternary quantiser first: the STE gradient is a different noise field",
    )
    args = ap.parse_args(argv)

    rung = configs.get(args.rung)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    if len(sizes) < 2:
        raise SystemExit("--sizes needs at least two batch sizes to fit a line, got %r" % args.sizes)
    data = Shards(args.shards)
    gen = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    model = TinyLM(rung.model).to(dev).train()
    if args.qat != "none":
        apply_qat(model, acts="tensor")
    if args.warm_start:
        load_ckpt(args.warm_start, model, None)
    seq = rung.train.seq_len
    print(
        "rung %s, %d params, %s, qat %s, state %s, sizes %s, reps %d"
        % (
            args.rung,
            n_params(model),
            args.shards,
            args.qat,
            args.warm_start or "fresh init",
            sizes,
            args.reps,
        )
    )

    means = sample_norms(model, data, gen, sizes, args.reps, seq, dev)
    tr_sigma, g2, b_noise = fit_noise(sizes, means)

    print("\n  batch   mean |G_B|^2    1/B")
    for b in sizes:
        print("  %5d   %12.4e  %6.4f" % (b, means[b], 1.0 / b))
    print("\ntr(Sigma) %.4e   |G|^2 %.4e   B_noise %.2f" % (tr_sigma, g2, b_noise))
    if tr_sigma <= 0.0:
        print("VERDICT FAIL: the fitted noise term is not positive, so the draws are too few or |G| is 0")
        return 1
    lo, hi = min(sizes), max(sizes)
    if b_noise < lo:
        note = "every measured batch is past the knee: a step is step-limited here"
    elif b_noise > hi:
        note = "every measured batch is below the knee: bigger batches are still near-free progress"
    else:
        note = "the knee sits inside the measured range, so batch %d is the largest useful step" % hi
    print("VERDICT PASS: B_noise = %.2f at this state; %s" % (b_noise, note))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
