"""DoLa (early-exit logit contrast) on the shipped artifact.

DoLa subtracts the log-softmax of an early layer's logits from the final logits:
    logits = log_softmax(head(lnf(h_L))) - log_softmax(head(lnf(h_last)))
The premise is that early layers keep grounded information while late layers drift. Our model
is 8 blocks deep and trained on TinyStories, so the premise may simply not hold; the cheapest
decisive test is held-out loss under the modified distribution (teacher-forced), not prose.

    python -m bench.dola                       # screen at 128 batches
    python -m bench.dola --batches 512         # confirm one arm at the full protocol
"""

import argparse
import math
import statistics

import torch
import torch.nn.functional as F

from bench.score import BATCH, SEQ
from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM


def hiddens(model, idx):
    """Pre-lnf hidden state after every depth step, exactly as TinyLM.body computes them."""
    x = model._embed(idx)
    hs = []
    for i in range(model.depth):
        x = model.blocks[i % model.cfg.layers](x)
        hs.append(x)
    return hs


def dola_logits(model, idx, early):
    """Contrastive logits; early=None is the plain model."""
    hs = hiddens(model, idx)
    hw = model.head_weights()
    final = F.log_softmax(F.linear(model._lnf(hs[-1]), hw), dim=-1)
    if early is None:
        return final
    early_l = F.log_softmax(F.linear(model._lnf(hs[early]), hw), dim=-1)
    return final - early_l


def dola_logits_dyn(model, idx, cands):
    """Dynamic early-layer choice per position (DoLa's surgery rule): the candidate whose
    softmax is most aligned with the final softmax."""
    hs = hiddens(model, idx)
    hw = model.head_weights()
    lf = model._lnf
    final = F.linear(lf(hs[-1]), hw)
    sm_f = F.softmax(final, dim=-1)
    best = torch.full(final.shape[:2], cands[0], device=final.device, dtype=torch.long)
    best_cos = None
    for lay in cands:
        sm_e = F.softmax(F.linear(lf(hs[lay]), hw), dim=-1)
        cos = (sm_f * sm_e).sum(-1) / (sm_f.norm(dim=-1) * sm_e.norm(dim=-1) + 1e-9)
        if best_cos is None:
            best_cos = cos
        else:
            swap = cos > best_cos
            best = torch.where(swap, lay, best)
            best_cos = torch.where(swap, cos, best_cos)
    # one extra pass for the chosen layers (keeps the code simple; eval only)
    hs2 = hiddens(model, idx)
    out = torch.empty_like(final)
    lf_final = F.log_softmax(final, dim=-1)
    for lay in {int(v) for v in best.unique()}:
        m = best == lay
        e = F.log_softmax(F.linear(lf(hs2[lay]), hw), dim=-1)
        out[m] = (lf_final - e)[m]
    return out


def val(model, batches, early, dev, dyn=None):
    losses = []
    for x, y in batches:
        xb, yb = x.to(dev), y.to(dev)
        lg = dola_logits_dyn(model, xb, dyn) if dyn else dola_logits(model, xb, early)
        # heldout_batches yields (x, y) already aligned to the model's own convention: no shift
        n = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
        losses.append(float(n))
    return statistics.fmean(losses), statistics.stdev(losses) / math.sqrt(len(losses))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="model_ref_codes.npz")
    ap.add_argument("--batches", type=int, default=128)
    ap.add_argument("--shards", default="data/shards_valid")
    a = ap.parse_args()
    dev = "cuda"
    model = TinyLM(get("reference").model).to(dev)
    load_compressed(a.artifact, model)
    model.eval()
    nlayers = model.depth
    arms = [("base", None, None)] + [(f"early{e}", e, None) for e in range(1, min(4, nlayers))]
    arms.append(("dynamic", None, list(range(1, nlayers - 1))))
    for name, early, dyn in arms:
        batches = list(heldout_batches(a.shards, a.batches, BATCH, SEQ))
        nats, se = val(model, batches, early, dev, dyn)
        print("%-10s val %.4f +- %.4f" % (name, nats, se))


if __name__ == "__main__":
    main()
