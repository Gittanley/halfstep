"""Can a trained 8-block stack be merged into 4 after the fact? (T17.1)

Depth sharing trains tied blocks from step 0 and costs +0.0191 nats at reference scale for -42.5%
of the parameters. Merging is the same model shape, done post hoc: no training, one function of the
weights. If a merge rule costs less than tying from birth, the shipped artifact gets smaller for free.

The merge is evaluated on the deployed function (ternary codes + int8 activations), not on the
float masters: bare masters of a ternary-trained model are not deployable (trap 59).

    python -m bench.merge_eval --ckpt ck.pt-094000.pt --batches 32
"""

from __future__ import annotations

import argparse

import torch

from trainer.eval import eval_loss, heldout_batches
from trainer.model import ModelCfg, TinyLM, n_params
from trainer.qat import apply_qat


def pairs(depth, groups):
    """Block indices grouped into one merged block; `groups` names the pairing under test."""
    if groups == "stride":
        half = depth // 2
        return [[i, i + half] for i in range(half)]
    return [[2 * i, 2 * i + 1] for i in range(depth // 2)]


@torch.no_grad()
def merge_weights(model, group, rule):
    """One merged copy of the block weights, written back into every member of the group."""
    blocks = [model.blocks[i] for i in group]
    out = {}
    for key in blocks[0].state_dict():
        ws = [b.state_dict()[key] for b in blocks]
        if ws[0].dim() == 1 or rule == "mean":
            out[key] = torch.stack(ws).mean(0)
        elif rule == "absmax":  # per element: the survivor of the larger magnitude
            stack = torch.stack(ws)
            out[key] = stack.gather(0, stack.abs().argmax(0).unsqueeze(0)).squeeze(0)
        else:  # rowmax: per output row, the block whose mean |w| is larger (gamma decides the code)
            g = torch.stack([w.abs().mean(1) for w in ws])
            pick = g.argmax(0)
            out[key] = torch.stack(ws)[pick, torch.arange(ws[0].shape[0])]
    return out


@torch.no_grad()
def apply_merge(model, groups, rule):
    for group in groups:
        merged = merge_weights(model, group, rule)
        for i in group:
            model.blocks[i].load_state_dict(merged)


def score(model, batches, dev):
    """Loss of the deployed function: ternary codes, per-row gamma, int8 activations."""
    q = TinyLM(model.cfg).to(dev)
    q.load_state_dict(model.state_dict())
    apply_qat(q, acts="token")
    return eval_loss(q, batches, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ck.pt-094000.pt")
    ap.add_argument("--batches", type=int, default=32)
    ap.add_argument("--valid", default="data/shards_valid")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    cfg = blob["cfg"]
    if isinstance(cfg, dict):  # the checkpoint stores model and train config in one dict
        cfg = ModelCfg(**{k: v for k, v in cfg.items() if k in ModelCfg.__dataclass_fields__})
    print(f"ckpt {a.ckpt} step {blob['step']} d {cfg.d} layers {cfg.layers} params {n_params(TinyLM(cfg)):,}")
    model = TinyLM(cfg)
    model.load_state_dict(blob["model"])
    batches = heldout_batches(a.valid, a.batches, 8, cfg.ctx)
    base = score(model, batches, dev)
    print(f"base 8 blocks           {base:.4f}")
    # the pairing under test: which two depths share one block
    for groups in ("stride", "adjacent"):
        g = pairs(cfg.layers, groups)
        for rule in ("mean", "absmax", "rowmax"):
            m = TinyLM(cfg)
            m.load_state_dict(blob["model"])
            apply_merge(m, g, rule)
            v = score(m, batches, dev)
            per = sum(p.numel() for p in m.blocks[g[0][0]].parameters())
            unique = n_params(TinyLM(cfg)) - sum(per * (len(grp) - 1) for grp in g)
            print(f"{groups:8s} {rule:7s} -> {unique:,} params  {v:.4f}  {v - base:+.4f}")


if __name__ == "__main__":
    main()
