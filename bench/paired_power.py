"""How many tokens does a paired evaluation need to resolve a delta of this size?

The protocol adds one number per artifact, and every decision compares those numbers. This measures the
identifiability relation directly: per-token paired loss differences give sd sigma, so the standard error
of the protocol is sigma / sqrt(n_tokens) and the tokens needed to resolve delta at z sigma are
(z*sigma/delta)**2. It also measures the batch-level standard error, which is the honest one when
documents are correlated, and therefore states the effective sample size of the valid set.

    python -u -m bench.paired_power --a model_ref_codes.npz --b model_ref_scales_d0.05_1500.npz --batches 64
"""

import argparse
import json
import math

import numpy as np
import torch

from bench.score import model_cfg
from trainer.data import Shards
from trainer.export import load_compressed
from trainer.model import TinyLM


def tok_losses(model, idx, y):
    with torch.no_grad():
        logits = model(idx).float()
        lp = torch.log_softmax(logits, dim=-1)
        return -lp.gather(-1, y[..., None]).squeeze(-1).reshape(-1).cpu().numpy()


def pair(src, a, b, dev, batches, batch=8, seq=512):
    out = {"delta_tok": [], "delta_batch": [], "sd_a": []}  # sd_a is reported, not used by power()
    gen = np.random.default_rng(7)
    for _ in range(batches):
        idx, y = src.batch(batch, seq, gen)
        xb = torch.as_tensor(np.asarray(idx), device=dev)
        yb = torch.as_tensor(np.asarray(y), device=dev)
        la = tok_losses(a, xb, yb)
        lb = tok_losses(b, xb, yb)
        out["delta_tok"].append(la - lb)
        out["delta_batch"].append(float(la.mean() - lb.mean()))
        out["sd_a"].append(float(la.std()))
    return out


def power(delta_tok, delta_batch, sd_a=None):
    d = np.concatenate(delta_tok)
    n = d.size
    sigma = float(d.std(ddof=1))
    se_tok = sigma / math.sqrt(n)
    b = np.asarray(delta_batch)
    se_batch = float(b.std(ddof=1) / math.sqrt(b.size))
    dbar = float(d.mean())
    per_batch = n // max(b.size, 1)
    sd_batch = float(b.std(ddof=1))

    def need_2sigma(delta, sigma_tok):
        """Tokens needed for a 2-sigma read of delta, since se(tokens) = sigma_tok / sqrt(tokens)."""
        return round((2.0 * sigma_tok / delta) ** 2) if delta > 0 else None

    return {
        "tokens": int(n),
        "batches": int(b.size),
        "delta_nats": dbar,
        "sd_batch": sd_batch,
        "sd_single_model": float(np.mean(sd_a)) if sd_a else None,
        "sigma_per_token": sigma,
        "se_per_token_iid": se_tok,
        "se_batch_level": se_batch,
        "effective_sample_factor": (se_batch / se_tok) ** 2 if se_tok > 0 else None,
        "tokens_for_2sigma_iid": {str(x): need_2sigma(x, sigma) for x in (0.1, 0.01, 0.005, 0.001)},
        "tokens_for_2sigma_batch": {
            str(x): need_2sigma(x, sd_batch * math.sqrt(per_batch)) for x in (0.1, 0.01, 0.005, 0.001)
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="model_ref_codes.npz")
    ap.add_argument("--b", default="model_ref_scales_d0.05_1500.npz")
    ap.add_argument("--valid", default="data/shards_valid")
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="logs/paired_power.json")
    args = ap.parse_args()
    dev = torch.device(args.device)
    ns = argparse.Namespace(layers=0, depth=0, share_attn=False, n_kv=0)
    cfg = model_cfg(args.a, ns)
    a = TinyLM(cfg).to(dev).eval()
    b = TinyLM(cfg).to(dev).eval()
    load_compressed(args.a, a)
    load_compressed(args.b, b)
    src = Shards(args.valid)
    res = power(**pair(src, a, b, dev, args.batches))
    print(json.dumps(res, indent=1))
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
