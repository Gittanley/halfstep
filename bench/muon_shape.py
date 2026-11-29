"""Why do Muon and the ternary-boundary lever anti-stack? Two readings, told apart by one cosine.

Measured (MEASURED 14:06): the same bump that wins -0.147/-0.180 nats under the STE rule costs
+0.027/+0.036 under Muon. Two candidate mechanisms:

A. Muon discards the shaping. The bump is a per-weight magnitude modulation of the STE gradient; Newton-
   Schulz orthogonalises the update, so if the modulation only rescales, the Muon direction is nearly
   unchanged -- yet then Muon should TIE, not lose. Losing needs a direction change.
B. The bump changes the direction enough to hurt. Then cos(NS(g_plain), NS(g_bumped)) is far from 1 and
   the orthonormalised bump direction is a worse descent direction, which is a property of the bump's
   per-weight selectivity, not of Muon's scale invariance.

This tool measures on the micro rung, one fixed batch, CPU only: the two gradients, the two
orthonormalised updates, their cosine, the relative norm change, and the forward loss under each bump.

    python -m bench.muon_shape                       # one rung, one amplitude
    python -m bench.muon_shape --rungs micro reference --amps 0.5 0.9315 0.98
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.model import TinyLM
from trainer.nsbatch import batched
from trainer.qat import apply_qat


def build(dev, boundary, seed=0, rung="micro"):
    torch.manual_seed(seed)
    cfg = get(rung)
    model = TinyLM(cfg.model).to(dev)
    apply_qat(model, "token", boundary=boundary)
    return model, cfg


def mats(model):
    """Parameters Muon would treat as matrices: 2-D and not the embedding/position tables."""
    return [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and n not in ("emb.weight", "pos.weight")]


def one_grad(dev, boundary, x, y, rung="micro"):
    model, cfg = build(dev, boundary, rung=rung)
    model.zero_grad(set_to_none=True)
    loss = model.loss(model(x), y)
    loss.backward()
    g = {n: p.grad.detach().clone() for n, p in mats(model)}
    return float(loss.detach()), g


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def main(dev="cpu", rungs=("micro",), amps=(0.9315,)):
    sh = Shards("data/shards_wt2")
    for rung in rungs:
        cfg = get(rung)
        x, y = sh.batch(cfg.train.batch_size, min(cfg.train.seq_len, cfg.model.ctx), np.random.default_rng(0))
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        model, _ = build(dev, None, rung=rung)
        names = [n for n, _ in mats(model)]
        _loss, g0 = one_grad(dev, None, x, y, rung=rung)
        u0 = batched([g0[n] for n in names])
        flat0 = torch.cat([g0[n].ravel() for n in names])
        print("rung %s: %d Muon matrices" % (rung, len(names)))
        for a in amps:
            loss1, g1 = one_grad(dev, (a, 0.05), x, y, rung=rung)
            u1 = batched([g1[n] for n in names])
            flat1 = torch.cat([g1[n].ravel() for n in names])
            print(
                "  a=%.4f  forward %.4f  grad cos %.4f  |g_b|/|g| %.3f  Muon step cos %.4f"
                % (
                    a,
                    loss1,
                    cos(flat0, flat1),
                    float(flat1.norm() / flat0.norm()),
                    cos(torch.cat([u.ravel() for u in u0]), torch.cat([u.ravel() for u in u1])),
                )
            )


def cli(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rungs", nargs="+", default=["micro"])
    ap.add_argument("--amps", nargs="+", type=float, default=[0.5, 0.9315, 0.98])
    args = ap.parse_args(argv)
    return main(args.device, tuple(args.rungs), tuple(args.amps))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
