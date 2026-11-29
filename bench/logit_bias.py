"""A vocabulary-wide additive logit bias, fitted on cached logits: the one post-hoc lever with a closed form.

The shipped artifact has no output bias, and cross-entropy is convex in an additive bias (softmax's log-sum-exp
term is a convex function of the shift), so this is a small convex fit rather than a training loop. It costs
8,192 fp16 numbers = 16 KiB, which is why it is worth pricing at all: any gain above the seed floor is nearly
free in bytes, unlike the embedding bit depth (0.0063 nats/MiB).

Two honest guards: the fit is split (fit on the first half of the batches, score on the rest) because a
vocabulary bias can memorise the evaluation set, and the bias is mean-centred each step because softmax ignores
a constant shift, which would otherwise let the optimiser wander along a null direction.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from tools.mem import check
from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM


def cached_logits(path, n_batches, batch_size=8, seq_len=512, device="cpu"):
    """Logits and targets for a fixed held-out sample, at float32 to stay inside a 16 GB machine.

    Memory is the binding constraint here, not speed: one vocabulary's logits are 8192 floats per position, so
    n_batches * batch_size * seq_len * 8192 * 4 bytes. Eight batches is 1.07 GB; sixteen at float64 was 4.3 GB
    and got the run killed. `cache_mib` is printed so a later arm sizes itself before paying.
    """
    model = TinyLM(get("reference").model)
    load_compressed(path, model)
    model.to(device).eval()
    zs, ts = [], []
    with torch.no_grad():
        for x, y in heldout_batches("data/shards_valid", n_batches, batch_size, seq_len):
            zs.append(model(x.to(device)).float().cpu())
            ts.append(y)
    return torch.cat(zs), torch.cat(ts)


def nats(z, t, bias=None):
    """Mean cross-entropy in nats; `bias` is added to every position's logits."""
    if bias is not None:
        z = z + bias
    n = t.numel()
    return float(torch.nn.functional.cross_entropy(z.reshape(-1, z.shape[-1]), t.reshape(-1), reduction="sum")) / n


def cache_mib(n_batches, batch_size=8, seq_len=512, vocab=8192, bytes_per=4):
    """Size of the logit cache before any forward pass runs, so an arm is priced in RAM as well as in minutes."""
    return n_batches * batch_size * seq_len * vocab * bytes_per / 2**20


def fit_bias(z, t, steps=400, lr=0.05, weight_decay=1e-4):
    """Convex fit of one additive bias vector; returns the centred bias."""
    b = torch.zeros(z.shape[-1], dtype=z.dtype, requires_grad=True)
    opt = torch.optim.Adam([b], lr=lr)
    flat_t = t.reshape(-1)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy((z + b).reshape(-1, z.shape[-1]), flat_t, reduction="mean")
        (loss + weight_decay * (b * b).sum()).backward()
        opt.step()
        with torch.no_grad():
            b -= b.mean()  # softmax ignores a constant shift; keep the null direction at zero
    return b.detach()


def main():
    ap = argparse.ArgumentParser(description="price an additive vocabulary logit bias on a shipped artifact")
    ap.add_argument("artifact", nargs="?", default="artifacts/kaggle_hero_v32_r4.npz")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    args = ap.parse_args()

    need = cache_mib(args.batches) + 900  # + the model and one forward's activations
    print("logit cache %d batches = %.2f GiB of RAM" % (args.batches, cache_mib(args.batches) / 1024))
    check(need, "a %d-batch logit cache" % args.batches)
    z, t = cached_logits(args.artifact, args.batches)
    half = len(z) // 2
    print("%s: %d batches, %d tokens, cache %.2f GiB" % (args.artifact, len(z), t.numel(), z.numel() * 4 / 2**30))
    b = fit_bias(z[:half], t[:half], steps=args.steps, lr=args.lr, weight_decay=args.weight_decay)
    fit_nats = nats(z[:half], t[:half])
    held_nats = nats(z[half:], t[half:])
    print(
        "fit half : %.4f -> %.4f (%+.4f)"
        % (fit_nats, nats(z[:half], t[:half], b), nats(z[:half], t[:half], b) - fit_nats)
    )
    print(
        "held half: %.4f -> %.4f (%+.4f)"
        % (held_nats, nats(z[half:], t[half:], b), nats(z[half:], t[half:], b) - held_nats)
    )
    print(
        "bias |b| mean %.4f max %.4f, stored as %d fp16 values = %.1f KiB"
        % (float(b.abs().mean()), float(b.abs().max()), b.numel(), b.numel() * 2 / 1024)
    )
    np.save("_tmp/logit_bias.npy", b.numpy())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
