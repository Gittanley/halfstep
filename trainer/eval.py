"""trainer/eval.py -- held-out loss over a fixed set of batches.

Why this exists: the seed noise floor measured on last-50 TRAINING batches has std 0.265 at 500
steps and 0.313 at 2,000, and pairing seeds did not help (paired std 0.376, worse than unpaired
0.230). Training loss at a short horizon is dominated by which batches the trajectory happened to
hit and by how far the optimisation has travelled, not by the model's quality. Evaluating on a
fixed held-out set of batches removes that source of variance, so two arms are compared on the
same data.

The batches are drawn once from a held-out shard set with a fixed seed and reused for every arm.
That is the whole point: identical inputs, so any difference is the model.
"""
import numpy as np
import torch

from trainer.data import Shards


@torch.no_grad()
def heldout_batches(shard_dir, n_batches, batch_size, seq_len, seed=12345):
    """A fixed list of (x, y) batches from a held-out shard set."""
    shards = Shards(shard_dir)
    gen = np.random.default_rng(seed)
    out = []
    for _ in range(n_batches):
        x, y = shards.batch(batch_size, seq_len, gen)
        out.append((torch.from_numpy(x).to(torch.long), torch.from_numpy(y).to(torch.long)))
    return out


@torch.no_grad()
def eval_loss(model, batches, device=None):
    """Mean token-level loss over the given batches. Token-weighted, not batch-weighted:
    a short batch should not count as much as a full one."""
    dev = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    total, ntok = 0.0, 0
    for x, y in batches:
        xb, yb = x.to(dev), y.to(dev)
        out = model(xb)
        # head types differ in shape, so ask the model for its own loss and weight by tokens
        per_token = model.loss(out, yb) * yb.numel()
        total += float(per_token.item())
        ntok += yb.numel()
    if was_training:
        model.train()
    return total / max(1, ntok)

