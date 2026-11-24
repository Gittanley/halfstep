"""Run diagnostics: how undecided are the ternary weights, and how fast are they moving?

The predictor question this answers: a config string carries no information about the loss (measured in
bench/surrogate.py), but the *state* of the weights during training might. These are the quantities that
mechanically decide whether a weight can still flip and therefore whether the boundary surrogate has anything
to work on.

All scalars, aggregated over every ternary matrix in the model, cheap enough to sample every 25 steps.
"""

from __future__ import annotations

import numpy as np
import torch

from trainer.q158 import quantize_ternary
from trainer.qat import QATLinear


def codes_stats(model, band=0.25):
    """(code array per layer, aggregate stats) for the current master weights."""
    codes, near, zero, n, wsq, gam = [], 0.0, 0.0, 0, 0.0, []
    for m in model.modules():
        if not isinstance(m, QATLinear):
            continue
        w = m.weight.detach().float().cpu().numpy()
        q, gamma = quantize_ternary(w)
        r = np.abs(w) / np.maximum(gamma[:, None], 1e-12)
        near += float(np.mean(np.abs(r - 0.5) <= band) * w.size)
        zero += float(np.mean(q == 0) * w.size)
        n += w.size
        wsq += float(np.sum(w.astype(np.float64) ** 2))
        gam.append(float(np.mean(gamma)))
        codes.append(q)
    if n == 0:
        return [], {"near": 0.0, "zero": 0.0, "w_rms": 0.0, "gamma": 0.0, "n": 0}
    return codes, {
        "near": near / n,
        "zero": zero / n,
        "w_rms": float(np.sqrt(wsq / n)),
        "gamma": float(np.mean(gam)),
        "n": n,
    }


def sample(model, prev=None, band=0.25):
    """One diagnostic row. `prev` is the previous sample's (codes, weights) or None."""
    codes, st = codes_stats(model, band=band)
    # np.array(copy=True): .numpy() on a float32 CPU tensor is a VIEW of the live weight, so holding
    # it would make every later difference exactly zero.
    flat_now = [
        np.array(p.detach().float().cpu().numpy(), copy=True).ravel() for p in model.parameters() if p.requires_grad
    ]
    row = dict(st)
    if prev is None:
        row["flip"] = 0.0
        row["upd"] = 0.0
    else:
        pcodes, pflat = prev
        ch = tot = 0
        for a, b in zip(codes, pcodes, strict=True):
            ch += int(np.count_nonzero(a != b))
            tot += a.size
        row["flip"] = ch / max(tot, 1)
        num = den = 0.0
        for a, b in zip(flat_now, pflat, strict=True):
            d = a.astype(np.float64) - b.astype(np.float64)
            num += float(np.dot(d, d))
            den += float(np.dot(b.astype(np.float64), b.astype(np.float64)))
        row["upd"] = float(np.sqrt(num / max(den, 1e-30)))
    return row, (codes, flat_now)


def grad_norm(model):
    tot = 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            tot += float(torch.sum(p.grad.detach().float() ** 2))
    return float(tot**0.5)


def feature_names():
    return ["near", "zero", "w_rms", "gamma", "flip", "upd"]
