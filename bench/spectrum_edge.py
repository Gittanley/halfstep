"""S3: is Muon's edge the condition number of the gradient spectrum?

Muon's only action is to flatten the singular values of each 2-D update, so if its edge over AdamW is
"how much spectrum there is to flatten" then the edge is computable from ONE batch per rung, with no
training. That is a free prediction of three recorded numbers:

    micro      -0.070 nats   (700 steps, math 1.29 table)
    small      -0.273 nats   (1332 steps, MEASURED 13:52)
    reference  -0.380 nats   (1332 steps, MEASURED 18:15)

The quantity tested is `ln(sigma_max / sigma_median)` per 2-D wrapped weight (Muon's own matrices,
excluding the tied embedding the shipped arm spares), averaged over tensors, plus two alternatives:
`ln(sigma_max/sigma_min)` and the flatness `mean(sigma)/max(sigma)`. If the ordering of the recorded
edges is reproduced by one of them, the capacity story has a computable form; if none orders them,
S3 is dead and Muon's rung growth needs another mechanism.

    python -m bench.spectrum_edge                 # CPU, ~1 min, no GPU needed
    python -m bench.spectrum_edge --rungs micro small reference
"""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.model import TinyLM

EDGES = {"micro": -0.070, "small": -0.273, "reference": -0.380}
DATA = "data/shards_wt2"


def _grads(rung_name, data=DATA, seed=0):
    """Per-tensor gradient singular values at step 0 of the plain (non-QAT) model."""
    rung = get(rung_name)
    torch.manual_seed(seed)
    model = TinyLM(rung.model)
    gen = np.random.default_rng(seed)
    sh = Shards(data, cache=True)
    x, y = sh.batch(rung.train.batch_size, min(rung.train.seq_len, rung.model.ctx), gen)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    model.train()
    out = model(x)
    model.loss(out, y).backward()
    return rung, model


def spectra(model):
    """(name, sigma) for every 2-D matrix Muon would touch, embedding and pos excluded."""
    out = []
    for name, p in model.named_parameters():
        if p.dim() != 2 or p.grad is None:
            continue
        if name in ("emb.weight", "pos.weight") or name.startswith(("emb.", "pos.")):
            continue
        s = torch.linalg.svdvals(p.grad.detach().float())
        out.append((name, s.numpy()))
    return out


def summaries(rows):
    """Three candidate condition numbers, averaged over tensors."""
    c_med, c_min, flat = [], [], []
    for _, raw in rows:
        s = raw[raw > 0]
        if s.size < 4:
            continue
        c_med.append(math.log(s[0] / s[s.size // 2]))
        c_min.append(math.log(s[0] / s[-1]))
        flat.append(float(s.mean() / s[0]))
    return (
        float(np.mean(c_med)),
        float(np.mean(c_min)),
        float(np.mean(flat)),
    )


def check(rung_names=("micro", "small", "reference"), data=DATA):
    table = {}
    for name in rung_names:
        rung, model = _grads(name, data)
        rows = spectra(model)
        table[name] = (rung, summaries(rows), rows)
        c_med, c_min, flat = table[name][1]
        print(
            "%-10s %d matrices  ln(smax/smed) %.3f  ln(smax/smin) %.3f  mean/smax %.4f"
            % (name, len(rows), c_med, c_min, flat)
        )
        del model
    if not all(n in EDGES for n in rung_names):
        print("no recorded edges for %s, ordering not checked" % ", ".join(rung_names))
        return None
    edges = [EDGES[n] for n in rung_names]  # more negative = larger edge
    order_edge = list(np.argsort(edges))
    ok = {}
    for i, label in enumerate(("ln(smax/smed)", "ln(smax/smin)", "mean/smax")):
        vals = [table[n][1][i] for n in rung_names]
        order = list(np.argsort(vals))
        ok[label] = order == order_edge
        print(
            "%-14s %s  ordering %s  -> %s"
            % (label, ["%.3f" % v for v in vals], order, "MATCH" if ok[label] else "no match")
        )
    # the sharper claim: the edge ratio should track the condition-number ratio
    ratio_edge = edges[-1] / edges[0]
    ratios = {}
    for i, label in enumerate(("ln(smax/smed)", "ln(smax/smin)", "mean/smax")):
        vals = [table[n][1][i] for n in rung_names]
        ratio = vals[-1] / vals[0] if vals[0] else float("nan")
        ratios[label] = ratio / ratio_edge
        print(
            "%-14s edge ratio %.2f  measured ratio %.2f  err %+.0f%%"
            % (label, ratio, ratio_edge, 100 * (ratio - ratio_edge) / ratio_edge)
        )
    # An ordering match is not enough with three points: a near-constant metric can order them by
    # accident while scaling the wrong way. PASS needs an ordering match AND a ratio within 50% of
    # the measured 5.43x growth of Muon's edge with rung.
    passed = any(ok[k] and abs(ratios[k] - 1.0) < 0.5 for k in ok)
    print(
        "VERDICT %s: no condition number scales like the recorded Muon edge (needs 5.43x)."
        % ("PASS" if passed else "FAIL")
    )
    return passed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rungs", nargs="+", default=["micro", "small", "reference"])
    ap.add_argument("--data", default=DATA)
    a = ap.parse_args(argv)
    return 0 if check(tuple(a.rungs), a.data) else 1


if __name__ == "__main__":
    raise SystemExit(main())
