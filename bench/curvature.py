"""A5: can the searched rule's c be DERIVED from curvature instead of swept?

The claim to test is the Taylor expansion of the loss along the arm's own update direction: with
u(c) = (m + c*g)/sqrt(v) and the applied step dw = -lr*u(c),

    dL(c) = -lr * g.u(c) + (lr^2/2) * u(c)^T H u(c)

is exactly quadratic in c, so its minimiser c* = -B/(2A) is a closed form once A and B are read off a few
evaluations. That is only useful if it lands near the swept optimum (0.1119 sits inside the measured
plateau 0.06-0.25). This script measures the curve, fits the quadratic and reports c*.

    python -m bench.curvature --rung micro --warm 20 --cs -0.5 0 0.5 1 2
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from trainer.configs import LADDER
from trainer.data import Shards
from trainer.eval import heldout_batches
from trainer.loop import TrainCfg, lr_at, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat
from trainer.steopt import RuleAdamW

OUT = "logs/curvature.json"


def _loss(model, batches, dev):
    with torch.no_grad():
        tot, n = 0.0, 0
        for bx, by in batches:
            lg = model(bx.to(dev))
            tot += (
                float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), by.to(dev).reshape(-1)))
                * bx.shape[0]
            )
            n += bx.shape[0]
    return tot / n


def probe(
    rung_name="micro",
    seed=0,
    warm=20,
    cs=(-0.5, 0.0, 0.5, 1.0, 2.0),
    train_dir="data/shards_wt2",
    val_dir="data/shards_wt2_valid",
):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rung = {r.name: r for r in LADDER}[rung_name]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM(rung.model).to(dev)
    apply_qat(model, acts="token")
    cfg = TrainCfg(**{**rung.train.__dict__, "total_steps": warm + 1})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = RuleAdamW(params, rule="aug", lr=cfg.lr, betas=(0.9, 0.95))
    shards, gen = Shards(train_dir), np.random.default_rng(seed)
    for step in range(warm):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg)
    batch = shards.batch(cfg.batch_size, cfg.seq_len, gen)
    model.zero_grad()
    loss = train_step(model, opt, (torch.from_numpy(batch[0]), torch.from_numpy(batch[1])), cfg)["loss"]
    lr = lr_at(warm, cfg)

    # per-parameter step pieces: the new grads are in hand, the moments are the optimizer's state
    w0, m, v, g = [], [], [], []
    for p in params:
        st = opt.state[p]
        w0.append(p.detach().clone())
        m.append(st["m"].clone())
        v.append(st["v"].clone())
        g.append(p.grad.detach().clone())

    val = heldout_batches(val_dir, 4, cfg.batch_size, cfg.seq_len)
    curve = {}
    for c in cs:
        with torch.no_grad():
            for p, a, mm, vv, gg in zip(params, w0, m, v, g, strict=True):
                p.copy_(a - lr * (mm + c * gg) / (torch.sqrt(vv) + 1e-8))
        curve[float(c)] = _loss(model, val, dev)
        with torch.no_grad():
            for p, a in zip(params, w0, strict=True):
                p.copy_(a)
    base = curve.get(0.0, min(curve.values()))
    dl = {c: curve[c] - base for c in curve}
    xs = np.array([c for c in cs if c != 0.0])
    ys = np.array([dl[c] for c in xs])
    A_mat = np.stack([xs**2, xs], axis=1)
    (A, B), *_ = np.linalg.lstsq(A_mat, ys, rcond=None)
    pred = A * xs**2 + B * xs
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - ys.mean()) ** 2))
    cstar = -B / (2 * A) if A else float("nan")
    return {
        "rung": rung_name,
        "seed": seed,
        "warm": warm,
        "lr": lr,
        "train_loss": float(loss),
        "curve": {str(k): v for k, v in curve.items()},
        "dl": {str(k): v for k, v in dl.items()},
        "A": float(A),
        "B": float(B),
        "cstar": float(cstar),
        "r2": 1.0 - ss_res / ss_tot if ss_tot else float("nan"),
        "rel_dl": {str(k): v / base for k, v in dl.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--cs", nargs="+", type=float, default=[-0.5, 0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    rows = [probe(a.rung, s, a.warm, tuple(a.cs), a.train, a.val) for s in range(a.seeds)]
    for r in rows:
        print(
            "seed %d  A %+.4f  B %+.4f  c* %+.3f  r2 %.4f  base %.4f"
            % (r["seed"], r["A"], r["B"], r["cstar"], r["r2"], r["train_loss"])
        )
        print("   dL:", " ".join("%s %+.5f" % (k, v) for k, v in r["dl"].items()))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
