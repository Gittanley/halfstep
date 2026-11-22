"""Idea K + E: does an exact Hadamard rotation make static (per-tensor) activation scales usable?

K (rotation) is exact here only for a mean-free norm: LayerNorm subtracts the mean, and centring does
not commute with H (mean(x@H) != mean(x) @ H), so the rotated LayerNorm model is a different function.
RMSNorm has no mean, and its variance is invariant, so with the per-channel gains folded into the
next linear the rotation is a reparameterisation and the val loss must not move. That equality is the
self-test.

E (static scales) is then simulated honestly: one int8 scale per tensor per layer, calibrated on 8
batches, applied to every LayerNorm output, and val measured on the held-out set.

Run: python -u -m bench.rot_quant --rung micro --steps 600
"""

import argparse
from dataclasses import replace

import numpy as np
import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import lr_at, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.rotate import residual_stats, rotate_model


def train(rung, steps, seed, train_dir, device, norm):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM(replace(rung.model, norm=norm, rot=True)).to(device)
    cfg = replace(rung.train, total_steps=steps)
    opt = make_optimizer(model, cfg)
    shards = Shards(train_dir)
    gen = np.random.default_rng(seed)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg)
    return model.eval()


def static_scales(model, batches, device):
    """One int8 scale per LayerNorm tensor, from the absmax over a calibration run."""
    mx = {}
    handles = []

    def make(name):
        def hook(_mod, _inp, out):
            mx[name] = max(mx.get(name, 0.0), out.abs().max().item())

        return hook

    for b in model.blocks:
        handles.append(b.ln1.register_forward_hook(make(str(id(b)) + "/ln1")))
        handles.append(b.ln2.register_forward_hook(make(str(id(b)) + "/ln2")))
    try:
        with torch.no_grad():
            for x, _y in batches:
                model(x.to(device))
    finally:
        for h in handles:
            h.remove()
    return {k: v / 127 for k, v in mx.items()}


def val_with_static_scales(model, batches, device, scales):
    """Quantise every LayerNorm output with its fixed scale; dequantise, then run the block."""
    handles = []

    def make(name):
        def hook(_mod, _inp, out):
            s = scales.get(name)
            if s is None:
                return out
            return torch.clamp(torch.round(out / s), -127, 127) * s

        return hook

    for b in model.blocks:
        handles.append(b.ln1.register_forward_hook(make(str(id(b)) + "/ln1")))
        handles.append(b.ln2.register_forward_hook(make(str(id(b)) + "/ln2")))
    try:
        with torch.no_grad():
            return eval_loss(model, batches, device)
    finally:
        for h in handles:
            h.remove()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    ap.add_argument("--batches", type=int, default=32)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rung = get(a.rung)
    batches = heldout_batches(a.val, a.batches, 8, rung.model.ctx)
    for norm in ("rms",):
        model = train(rung, a.steps, a.seed, a.train, dev, norm)
        base = eval_loss(model, batches, dev)
        st0 = residual_stats(model, batches[:8], dev)
        scales = static_scales(model, batches[:8], dev)
        q0 = val_with_static_scales(model, batches, dev, scales)
        rotate_model(model)
        rotated = eval_loss(model, batches, dev)
        st1 = residual_stats(model, batches[:8], dev)
        # the scale is basis dependent, so it is recalibrated in the rotated basis
        q1 = val_with_static_scales(model, batches, dev, static_scales(model, batches[:8], dev))
        print("norm %s  val %.4f -> rotated %.4f (delta %.2e)" % (norm, base, rotated, abs(rotated - base)))
        print("  absmax cv      %.3f -> %.3f" % (st0["absmax_cv"], st1["absmax_cv"]))
        print("  absmax max/med %.2f -> %.2f" % (st0["absmax_max_ratio"], st1["absmax_max_ratio"]))
        print("  static int8 rel_l2 %.4f -> %.4f" % (st0["static_int8_rel_l2"], st1["static_int8_rel_l2"]))
        print("  val under ONE static int8 scale per tensor %.4f -> %.4f" % (q0, q1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
