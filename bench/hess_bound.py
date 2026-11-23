"""Second-order bound: dL = 0.5 * sum(H_ii * dw^2), with H_ii the diagonal Fisher.

The point is to price a quantisation scheme with arithmetic instead of an arm per option. Two things are
checked here:

1. the quadratic form itself, on a controlled perturbation (scale one block by 1+eps, where dw is known
   exactly), across eps small enough for second order to be the whole story and large enough for it to fail;
2. three post-hoc quantisations of the shipped artifact, against numbers measured earlier (emb 8 -> 4 bits
   is the recorded +0.0127 paired at 2.1M tokens).

Fisher is accumulated on one slice of held-out data and every measurement is taken on a different slice,
so nothing is scored on the data that built the bound.
"""

import argparse

import numpy as np
import torch

from trainer import configs
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM


def fisher_diag(model, batches, dev, n_tok):
    """H_ii = mean_b(g_i^2) * n_tok. The loss is a mean over n_tok predictions, so its gradient is
    1/n_tok of the summed per-token gradient: squaring it needs the n_tok back, or every curvature
    estimate is small by that factor (measured the hard way: 4096x here)."""
    h = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    n = 0
    for x, y in batches:
        model.zero_grad(set_to_none=True)
        loss = model.loss(model(x.to(dev)), y.to(dev))
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None:
                h[name] += p.grad.detach() ** 2
        n += 1
    return {k: v * n_tok / n for k, v in h.items()}


def predict(fisher, deltas):
    """0.5 * sum H_ii dw^2, summed over the tensors named in `deltas`."""
    total = 0.0
    for name, dw in deltas.items():
        total += float((fisher[name].to(dw.device) * dw**2).sum()) / 2.0
    return total


def losses(model, batches, dev):
    out = []
    with torch.no_grad():
        for x, y in batches:
            out.append(float(model.loss(model(x.to(dev)), y.to(dev))))
    return np.array(out)


def int_quantise(w, bits):
    top = 2 ** (bits - 1) - 1
    scale = np.abs(w).max(axis=1, keepdims=True) / top
    scale[scale == 0] = 1.0
    return np.round(w / scale).clip(-top, top) * scale


def block_names(model):
    return [n for n, m in model.named_modules() if n.startswith("blocks.")
            and isinstance(m, torch.nn.Linear) for n in [n + ".weight"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--artifact", default="model_ref_codes.npz")
    ap.add_argument("--fit-batches", type=int, default=256)
    ap.add_argument("--eval-batches", type=int, default=128)
    args = ap.parse_args(argv)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLM(configs.get(args.rung).model).to(dev).eval()
    load_compressed(args.artifact, model)

    fit = heldout_batches("data/shards_valid", args.fit_batches, 8, 512, seed=12345)
    ev = heldout_batches("data/shards_valid", args.eval_batches, 8, 512, seed=999)
    base = losses(model, ev, dev)
    print("base %.4f nats over %d batches (%.2fM tokens)" % (base.mean(), len(base), len(base) * 8 * 512 / 1e6))

    n_tok = 8 * 512
    h = fisher_diag(model, fit, dev, n_tok)
    tot = sum(float(v.sum()) for v in h.values())
    print(
        "fisher total %.4e, blocks %.1f%%, emb %.1f%%"
        % (
            tot,
            100 * sum(float(h[n].sum()) for n in h if n.startswith("blocks.")) / tot,
            100 * float(h["emb.weight"].sum()) / tot,
        )
    )

    # 1. the quadratic form on a known perturbation of one block
    print("\ncontrolled perturbation: blocks.0 weights scaled by 1+eps")
    print("   eps      predicted    measured      ratio")
    names0 = [n for n in block_names(model) if n.startswith("blocks.0.")]
    for eps in (0.005, 0.01, 0.02, 0.04, 0.08):
        snap = {n: model.get_parameter(n).detach().clone() for n in names0}
        deltas = {}
        with torch.no_grad():
            for n in names0:
                p = model.get_parameter(n)
                p.mul_(1.0 + eps)
                deltas[n] = p.detach() - snap[n]
        arr = losses(model, ev, dev)
        with torch.no_grad():
            for n in names0:
                model.get_parameter(n).copy_(snap[n])
        pred = predict(h, deltas)
        got = float(arr.mean() - base.mean())
        print("  %5.3f  %10.5f  %10.5f  %8.2f" % (eps, pred, got, pred / got if got else float("nan")))

    # 2. post-hoc quantisation schemes on the deployed artifact
    print("\npost-hoc quantisation (per-row absmax, matching trainer/export.py)")
    schemes = [
        ("emb 4 bits", ["emb.weight"], 4),
        ("emb 3 bits", ["emb.weight"], 3),
        ("pos 4 bits", ["pos.weight"], 4),
        ("blocks 8 bits", block_names(model), 8),
        ("emb 2 bits", ["emb.weight"], 2),
        ("pos 3 bits", ["pos.weight"], 3),
    ]
    print("   scheme           predicted     measured    ratio")
    for label, names, bits in schemes:
        snap = {n: model.get_parameter(n).detach().clone() for n in names}
        deltas = {}
        with torch.no_grad():
            for n in names:
                p = model.get_parameter(n)
                q = torch.from_numpy(int_quantise(p.detach().cpu().numpy(), bits)).to(p.device)
                deltas[n] = q - p.detach()
                p.copy_(q)
        arr = losses(model, ev, dev)
        with torch.no_grad():
            for n in names:
                model.get_parameter(n).copy_(snap[n])
        pred = predict(h, deltas)
        got = float(arr.mean() - base.mean())
        print("  %-14s %12.6f  %12.6f  %7.2f" % (label, pred, got, pred / got if got else float("nan")))


if __name__ == "__main__":
    main()
