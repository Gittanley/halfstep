"""T11.5: fit the deployed scales with every code held fixed.

The shipped file is ternary codes plus one scale per row for the blocks, and an int8 (or mixed) table
plus one scale per row for the embedding and the positions. Post-hoc *re-quantisation* is closed:
eight independent attempts lost nats. What nobody tried is the narrowest possible repair - keep every
code exactly as shipped and move only the scales:

    45,568 block gammas + 8,704 table row scales = 54,272 numbers of 29.6M parameters.

The gradient of a row scale is exact and costs one dot product per row, because `W = s[:, None] * base`
is linear in `s`:

    dL/ds_r = sum_j (dL/dW_rj) * base_rj

so nothing has to be re-derived and no extra optimiser state is kept. Gate, declared before the run:
the valid loss at the 512-batch protocol must fall by more than 0.0010 nats, else post-hoc repair of
the shipped artifact is closed and the codes are final.

Run: python -u -m bench.fit_scales                    (200 steps, then the 512-batch score)
     python -u -m bench.fit_scales --steps 20 --batches 32   (dry: does it move at all)
"""

import argparse
import time

import numpy as np
import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM

BATCH, SEQ = 8, 512
TABLES = ("emb.weight", "pos.weight")
GATE = -0.0010


def scalable(model):
    """Every weight the artifact stores as codes x one scale per row: the blocks and the two tables."""
    out = []
    for name, p in model.named_parameters():
        if p.dim() == 2 and (name in TABLES or name.startswith("blocks.")):
            out.append((name, p))
    if not out:
        raise ValueError("no scalable weights found; is this a compressed checkpoint?")
    return out


def rows(model):
    return sum(p.shape[0] for _, p in scalable(model))


def fit(model, train, steps, lr, dev, log_every=20, batch=BATCH, seq=SEQ):
    """One Adam step per row scale. The codes never move, so `W` stays on the shipped manifold."""
    pairs = [(p, p.data.clone()) for _, p in scalable(model)]
    scales = [torch.ones(base.shape[0], device=dev, requires_grad=True) for _, base in pairs]
    opt = torch.optim.Adam(scales, lr=lr)
    shards = Shards(train)
    gen = np.random.default_rng(0)
    curve = []
    for i in range(steps):
        x, y = shards.batch(batch, seq, gen)
        x = torch.as_tensor(x, device=dev)
        y = torch.as_tensor(y, device=dev)
        with torch.no_grad():  # the weight IS the parameterisation; autograd only sees the scales
            for (p, base), s in zip(pairs, scales, strict=True):
                p.copy_(s[:, None] * base)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(model(x), y)
        loss.backward()
        for (p, base), s in zip(pairs, scales, strict=True):
            s.grad = (p.grad * base).sum(1)
            p.grad = None
        opt.step()
        curve.append(float(loss.detach()))
        if log_every and (i + 1) % log_every == 0:
            print(
                "  step %4d loss %.4f gross %+.5f" % (i + 1, curve[-1], max(float(s.abs().max()) for s in scales)),
                flush=True,
            )
    with torch.no_grad():
        for (p, base), s in zip(pairs, scales, strict=True):
            p.copy_(s[:, None] * base)
    return curve, [float(s.detach().abs().max()) for s in scales]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model_ref_codes.npz")
    ap.add_argument("--train", default="data/shards_full")
    ap.add_argument("--valid", default="data/shards_valid")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batches", type=int, default=512, help="valid batches; 512 = 2.1M tokens")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyLM(get("reference").model)
    load_compressed(args.ckpt, model)
    model.to(dev).eval()
    valid = heldout_batches(args.valid, args.batches, BATCH, SEQ)
    print("%s  %d row scales over %d parameters" % (args.ckpt, rows(model), sum(p.numel() for p in model.parameters())))
    base = eval_loss(model, valid, dev)
    print("before %.4f nats" % base, flush=True)

    t0 = time.perf_counter()
    model.train()
    curve, gross = fit(model, args.train, args.steps, args.lr, dev)
    dt = time.perf_counter() - t0
    model.eval()
    after = eval_loss(model, valid, dev)
    print(
        "train loss %.4f -> %.4f over %d steps in %.0f s (max |scale| %.4f)"
        % (curve[0], curve[-1], args.steps, dt, max(gross))
    )
    print(
        "VERDICT after %.4f nats  delta %+.4f  gate %+.4f  %s"
        % (after, after - base, GATE, "PASS" if after - base <= GATE else "FAIL")
    )
    if args.out:
        from trainer.export import save_compressed  # noqa: PLC0415

        save_compressed(model, args.out)
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
