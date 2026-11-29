"""Which scale axis does the ternary quantiser want? Compare the variants on the real checkpoint.

The exporter (`trainer/export` -> per-row `gamma = mean|w|`) is one choice. The reference sheets propose two
alternatives that cost nothing at inference: a per-row MEAN OFFSET before ternarising (asymmetric shifted
ternary, PTZ-LLM / QTEA) and a per-INPUT scale for the residual-writing projections (role-aligned scaling,
Ro1eQ). Both are decided here by the quantity the byte price already uses -- relative MSE of the forward
quantiser -- and converted to nats with the measured 0.6 nats per unit relMSE, against the 0.0107-nat seed
floor. Nothing is trained; this is the check that says whether either deserves an arm.

    python -m bench.quant_axes            # every block matrix of ck.pt-090000.pt
"""

from __future__ import annotations

import sys

import numpy as np
import torch

from trainer.configs import get
from trainer.model import TinyLM

CKPT = "ck.pt-090000.pt"
NATS_PER_REL_MSE = 0.6  # bench/quant_damage.py: flat to rel MSE ~0.11, then 7x steeper
FLOOR = 0.0107


def ternarise(w, axis=1, offset=False):
    """Exporter rule on a chosen axis; `offset` recentres each slice on its own mean first."""
    if offset:
        cen = w.mean(axis=axis, keepdims=True)
        w = w - cen
    else:
        cen = 0.0
    gamma = np.abs(w).mean(axis=axis, keepdims=True)
    gamma[gamma == 0] = 1.0
    codes = np.round(w / gamma).clip(-1, 1)
    return codes * gamma + cen


def ternarise_ls(w, axis=1, offset=False, iters=1):
    """Closed-form least-squares scale, then optional Lloyd iterations.

    For fixed ternary codes q the scale that minimises ||w - gamma*q||^2 on one row is gamma* = <w,q>/<q,q>
    exactly, not mean|w|. With the codes re-assigned from the new scale each iteration this is Lloyd's
    algorithm, whose loss is monotone, so one or two passes can only beat the exporter rule on relMSE and
    costs nothing (the file stores one float per row either way).
    """
    cen = w.mean(axis=axis, keepdims=True) if offset else 0.0
    x = w - cen
    gamma = np.abs(x).mean(axis=axis, keepdims=True)
    gamma[gamma == 0] = 1.0
    codes = np.round(x / gamma).clip(-1, 1)
    for _ in range(max(1, iters)):
        num = (codes * x).sum(axis=axis, keepdims=True)
        den = (codes * codes).sum(axis=axis, keepdims=True)
        gamma = np.where(den > 0, num / np.maximum(den, 1e-30), gamma)
        codes = np.round(x / gamma).clip(-1, 1)
    num = (codes * x).sum(axis=axis, keepdims=True)
    den = (codes * codes).sum(axis=axis, keepdims=True)
    gamma = np.where(den > 0, num / np.maximum(den, 1e-30), gamma)
    return codes * gamma + cen


def rel_mse(w, axis=1, offset=False):
    q = ternarise(w, axis, offset)
    return float(((w - q) ** 2).mean() / (w**2).mean())


def blocks(model):
    """Every 2-D block matrix as (name, float64 array); embeddings and head are priced elsewhere."""
    out = []
    for name, p in model.named_parameters():
        if p.dim() == 2 and "emb" not in name and "pos" not in name:
            out.append((name, p.detach().cpu().double().numpy()))
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLM(get("reference").model).to(dev)
    sd = torch.load(CKPT, map_location=dev, weights_only=True)
    model.load_state_dict(sd.get("model", sd))
    model = model.cpu().eval()
    rows = []
    for name, w in blocks(model):
        ls = float(((w - ternarise_ls(w)) ** 2).mean() / (w**2).mean())
        col = rel_mse(w, axis=0, offset=True)
        rows.append((name, rel_mse(w), rel_mse(w, offset=True), rel_mse(w, axis=0), col, ls))
    print("%-34s %10s %10s %10s %10s %10s" % ("matrix", "row", "row+off", "col", "col+off", "row-LS"))
    for r in rows:
        print("%-34s %10.5f %10.5f %10.5f %10.5f %10.5f" % r)
    agg = np.array([r[1:] for r in rows])
    mean = agg.mean(axis=0)
    print("\nmean relMSE -> nats (x %.2f):" % NATS_PER_REL_MSE)
    tags = ("row (current)", "row + mean offset", "per-input scale", "per-input + offset", "row least-squares")
    for i, tag in enumerate(tags):
        print("  %-20s %.5f  -> %+0.4f nats" % (tag, mean[i], mean[i] * NATS_PER_REL_MSE))
    best = int(mean.argmin()) if mean.min() < mean[0] else 0
    gain = (mean[0] - mean[best]) * NATS_PER_REL_MSE
    print(
        "\nVERDICT %s: best %s, %.4f nats below the current rule; seed floor is %.4f"
        % (
            "ACT" if gain > FLOOR else "NO-OP",
            tags[best].replace(" (current)", ""),
            gain,
            FLOOR,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
