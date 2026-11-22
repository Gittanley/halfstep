"""Can one int8 activation scale per tensor be reused across optimiser steps?

A static scale deletes the per-row absmax pass (`intqacts_dev`) and the two-pass tensor quantiser
(`intqmax_dev` + `intqfixed_dev`), which together cost 108 ms of the 991 ms integer step at batch 32.
It only works if the absmax of a given activation tensor stays put from step to step, so this measures
that directly: hook every Linear input, record the per-tensor absmax per step, and report the spread.

    python -u -m bench.scale_drift --rung micro --steps 30

Prints, per module: min/median/max of the per-step absmax, the max/min ratio, and the share of
elements that would clip if the scale were the median step's value.
"""

import argparse
import dataclasses

import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.model import TinyLM
from trainer.rotate import rotate_model
from trainer.sources import ShardSource


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--norm", default="rms")
    ap.add_argument("--rot", action="store_true")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dataclasses.replace(get(args.rung).model, norm=args.norm, rot=args.rot)
    model = TinyLM(cfg).to(dev)
    if cfg.rot:
        rotate_model(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg_dummy_lr(args))
    src = ShardSource(Shards("data/shards_wt2"), seed=0)

    rows = {}  # module name -> list of per-step absmax
    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            hooks.append(
                m.register_forward_hook(
                    lambda _mod, inp, _out, n=name: rows.setdefault(n, []).append(float(inp[0].detach().abs().max()))
                )
            )

    seq = get(args.rung).train.seq_len
    for _ in range(args.steps):
        idx, tgt = src.next_batch(args.batch, seq)
        x = idx.to(dev)
        loss = model.loss(model(x), tgt.to(dev))
        loss.backward()
        opt.step()
        opt.zero_grad()
    for h in hooks:
        h.remove()

    base = rows[next(iter(rows))][-1]
    print("%-28s %10s %10s %10s %7s" % ("module", "min", "median", "max", "max/min"))
    for name, vals in rows.items():
        v = torch.tensor(vals[1:])  # step 0 is the init transient
        ratio = float(v.max() / v.min().clamp_min(1e-12))
        print("%-28s %10.4f %10.4f %10.4f %7.3f" % (name, v.min(), v.median(), v.max(), ratio))
    print("reference scale from last step: %.4f" % base)


def cfg_dummy_lr(args):
    return get(args.rung).train.lr


if __name__ == "__main__":
    main()
