"""Does Adam8 track AdamW on the real model's gradients? (deterministic, no training run)

A nats screen cannot answer this: `bench/opt8.py`'s quadratic measures Adam8 at 0.999 of fp32 Adam's excess
loss, so the predicted quality effect is well under 0.01 nats, i.e. far below the ~0.10 gate of the smallest
screen that could see it. A 42-minute arm that must come back null is not measurement.

What is measurable in a minute is the thing that actually degrades: the update direction. Take the real
model's gradients on one batch, hold that gradient stream fixed, step AdamW and Adam8 from the same weights,
and compare the accumulated parameter deltas. Fixed gradients make this deterministic, so no seed gate is
needed.

Usage: python -u -m bench.opt8_fidelity [--steps 1 3 10 30] [--rung small]
"""

import argparse

import numpy as np
import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.loop import make_optimizer
from trainer.model import TinyLM
from trainer.qat import apply_qat


def _grads(rung="small", dev="cuda"):
    torch.manual_seed(0)
    model = TinyLM(get(rung).model).to(dev)
    apply_qat(model, "token")
    shards = Shards("data/shards_wt2")
    x, y = shards.batch(4, 128, np.random.default_rng(0))
    xt = torch.as_tensor(x, dtype=torch.long, device=dev)
    yt = torch.as_tensor(y, dtype=torch.long, device=dev)
    loss = model.loss(model(xt), yt)
    loss.backward()
    ws = [p.detach().clone().requires_grad_() for p in model.parameters()]
    gs = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    assert len(ws) == len(gs), (len(ws), len(gs))
    return ws, gs, float(loss.detach())


def _run(ws, gs, opt_name, steps, lr):
    params = [torch.nn.Parameter(w.detach().clone()) for w in ws]
    opt = make_optimizer(_Holder(params), _Cfg(opt_name, lr))
    for _ in range(steps):
        for p, g in zip(params, gs, strict=True):
            p.grad = g.clone()
        opt.step()
    return [p.detach() - w for p, w in zip(params, ws, strict=True)]


class _Holder:
    """Only `parameters()` is needed: make_optimizer splits decay and no-decay by rank."""

    def __init__(self, params):
        self._ps = params

    def parameters(self):
        return self._ps


class _Cfg:
    def __init__(self, opt, lr):
        self.opt = opt
        self.lr = lr
        self.weight_decay = 0.01


def report(ws, gs, steps, lr=1.5e-3):
    a = _run(ws, gs, "adamw", steps, lr)
    b = _run(ws, gs, "opt8", steps, lr)
    flat_a = torch.cat([t.reshape(-1) for t in a])
    flat_b = torch.cat([t.reshape(-1) for t in b])
    rel = float((flat_b - flat_a).norm() / flat_a.norm().clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity(flat_a, flat_b, dim=0))
    return rel, cos, float(flat_a.norm()), float(flat_b.norm())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", type=int, default=[1, 3, 10, 30])
    ap.add_argument("--rung", default="small")
    args = ap.parse_args(argv)
    ws, gs, loss = _grads(args.rung)
    print("grads from %s rung, loss %.4f, %d tensors" % (args.rung, loss, len(gs)))
    print("%6s %10s %9s %12s %12s" % ("steps", "rel L2", "cosine", "|dW| adamw", "|dW| adam8"))
    for n in args.steps:
        rel, cos, na, nb = report(ws, gs, n)
        print("%6d %10.3e %9.6f %12.4e %12.4e" % (n, rel, cos, na, nb))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
