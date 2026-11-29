"""bench/quant_scale.py -- is mean|w| the right ternary scale? Decided by held-out loss, not by relMSE.

The exporter's per-row scale is `gamma = mean|w|` (`trainer/q158.py::quantize_ternary`). For FIXED ternary
codes the scale that minimises the squared weight error on a row is closed form:

    gamma* = <w, q> / <q, q>          (q = the codes mean|w| produced, so only the scale changes)

`bench/quant_axes.py` says this takes relMSE from 0.339 to 0.244 on the reference checkpoint, which would be
0.058 nats at the measured 0.6 nats per unit relMSE -- but that slope was only calibrated to relMSE 0.11, so
the number has to be measured, not extrapolated. This script writes a ternary-only rewrite of every block
matrix both ways and scores held-out loss with the SAME fp32 everything else, which isolates the scale rule.

    python -m bench.quant_scale                    # reference rung, 4 held-out batches
    python -m bench.quant_scale --batches 8 --device cpu
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from trainer.configs import get
from trainer.eval import eval_loss, heldout_batches
from trainer.model import TinyLM
from trainer.q158 import quantize_ternary

CKPT = "ck.pt-090000.pt"


def _ternary_names(model):
    return [name for name, p in model.named_parameters() if p.dim() == 2 and "emb" not in name and "pos" not in name]


def ls_scale(w, q):
    """Per-row least-squares scale for FIXED codes: gamma* = <w, q> / <q, q>."""
    w = np.asarray(w, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    den = (q * q).sum(axis=1)
    return np.where(den > 0, (q * w).sum(axis=1) / np.maximum(den, 1e-300), 0.0)


def scale_rows(model, names, mult):
    """Multiply every ternary row scale by `mult` and keep the codes the exporter would produce."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in names:
                continue
            w = p.detach().cpu().double().numpy()
            q, gamma = quantize_ternary(w.astype(np.float32))
            deq = q.astype(np.float64) * (np.asarray(gamma, np.float64) * mult).reshape(-1, 1)
            p.copy_(torch.from_numpy(deq.astype(np.float32)).to(p.device))


def apply_scale(model, names, rule):
    """Rewrite every ternary block matrix with the codes that mean|w| implies and the chosen scale rule."""
    rel = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in names:
                continue
            w = p.detach().cpu().double().numpy()
            q, gamma = quantize_ternary(w.astype(np.float32))
            q = q.astype(np.float64)
            if rule == "ls":
                gamma = np.where((q * q).sum(axis=1) > 0, ls_scale(w, q), gamma.astype(np.float64))
            deq = q * np.asarray(gamma, dtype=np.float64).reshape(-1, 1)
            rel.append(float(((w - deq) ** 2).mean() / (w**2).mean()))
            p.copy_(torch.from_numpy(deq.astype(np.float32)).to(p.device))
    return float(np.mean(rel))


def loss(model, batches, dev):
    return eval_loss(model, batches, dev)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--valid", default="data/shards_wt2_valid")
    args = ap.parse_args(argv)

    rung = get("reference")
    dev = torch.device(args.device)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    plain = TinyLM(rung.model).to(dev)
    plain.load_state_dict(sd.get("model", sd))
    names = _ternary_names(plain)
    batches = heldout_batches(args.valid, args.batches, args.batch, rung.train.seq_len)

    # the unquantised master weights are the reference point: they are not deployable, they bound the damage
    mse_master = loss(plain, batches, dev)

    model = TinyLM(rung.model).to(dev)
    model.load_state_dict(sd.get("model", sd))
    mse_mean = apply_scale(model, names, "mean")
    loss_mean = loss(model, batches, dev)

    model2 = TinyLM(rung.model).to(dev)
    model2.load_state_dict(sd.get("model", sd))
    mse_ls = apply_scale(model2, names, "ls")
    loss_ls = loss(model2, batches, dev)

    print("%-10s %10s %10s" % ("rule", "relMSE", "held-out nats"))
    print("%-10s %10s %10.5f" % ("masters", "-", mse_master))
    print("%-10s %10.4f %10.5f" % ("mean|w|", mse_mean, loss_mean))
    print("%-10s %10.4f %10.5f" % ("least-sq", mse_ls, loss_ls))
    for mult in (0.96, 0.98, 0.99, 1.01, 1.02, 1.04):
        m3 = TinyLM(rung.model).to(dev)
        m3.load_state_dict(sd.get("model", sd))
        scale_rows(m3, names, mult)
        print("gamma x %-5.2f %10s %10.5f" % (mult, "-", loss(m3, batches, dev)))

    delta = loss_ls - loss_mean
    print(
        "\nVERDICT %s: least-squares scale is %+.5f nats (seed floor 0.0107)"
        % ("ACT" if delta < -0.0107 else "NO-OP", delta)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
