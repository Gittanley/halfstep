"""Price Muon on this card: MACs per Newton-Schulz chain per shape against a training step, optionally timed.

The premise this file was written on -- "Muon's cost is arithmetic, not launches" -- is FALSIFIED by the
muon2 wall-clock arms (`docs/MEASURED.md`, 2026-11-27 01:44): the chain runs at 0.45 TFLOP/s, 24% of this
card's cuBLAS fp32 rate, and grouping same-shape matrices into one `bmm` (`bench/ns_batch.py`) is the lever
that changes it. The MAC count below is still the right denominator for an efficiency figure, and note it
covers the per-layer weights only: `trainer/loop.py` orthogonalises every `p.dim() >= 2` tensor, so the tied
embedding's 36% is missing from `model_macs`.

    python -m bench.muon_cost                        # MICRO, SMALL, REFERENCE, analytic
    python -m bench.muon_cost --rung reference --time   # needs the card free
"""

import argparse
import time

import torch

from bench.rule_screen import RUNGS
from trainer.model import TinyLM

STOCK = (3.4445, -4.7750, 2.0315)


def shapes(cfg):
    """Every 2-D weight group the optimiser sees, as (name, rows, cols) with rows <= cols."""
    raw = [("qkv", 3 * cfg.d, cfg.d), ("proj", cfg.d, cfg.d), ("w1", cfg.ffn, cfg.d), ("w2", cfg.d, cfg.ffn)]
    return [(n, min(r, c), max(r, c)) for n, r, c in raw]


def macs_per_iter(r, c):
    """aa = x x^T costs r*r*c, aa@aa costs r^3, (b*aa + c*aa@aa) @ x costs r*r*c."""
    return 2 * r * r * c + r**3


def model_macs(cfg, steps):
    per_layer = sum(macs_per_iter(r, c) for _, r, c in shapes(cfg))
    return per_layer * cfg.layers * steps


def train_macs(cfg, batch=8, seq=512):
    """6 MACs per parameter per token for a dense forward and backward, as an order-of-magnitude anchor."""
    return 6 * sum(p.numel() for p in TinyLM(cfg).parameters()) * batch * seq


def step_ratio(cfg, steps=5, share=None):
    """Predicted Muon/AdamW step-time ratio: 1 + the NS chain's share of a step's MACs.

    Assumes both paths reach the same MAC rate. Measured at the small rung: predicted 1.139, actual 1.18;
    micro 1.072 predicted, 1.054 measured. Feed `share` to price the variant that spares the embedding.
    """
    share = model_macs(cfg, steps) / train_macs(cfg) if share is None else share
    return 1.0 + share


def time_chain(cfg, steps, device="cuda", reps=5):
    """Measured wall time of the full NS chain for one optimiser step, all matrices, float32."""
    mats = [torch.randn(r, c, device=device) * 0.02 for _, r, c in shapes(cfg)]
    a, b, c_ = STOCK

    def once():
        for _ in range(cfg.layers):
            for m in mats:
                x = m.clone()
                for _ in range(steps):
                    aa = x @ x.T
                    x = a * x + (b * aa + c_ * (aa @ aa)) @ x

    once()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        once()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="all", choices=["micro", "small", "reference", "all"])
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--time", action="store_true", help="measure on the GPU (needs the card free)")
    args = ap.parse_args()

    for name in ["micro", "small", "reference"] if args.rung == "all" else [args.rung]:
        cfg = RUNGS[name].model
        mac = model_macs(cfg, args.steps)
        step = train_macs(cfg)
        line = "%-10s chain %.1f G-MAC for %d iters = %5.1f%% of a step's %.1f G-MAC" % (
            name,
            mac / 1e9,
            args.steps,
            100.0 * mac / step,
            step / 1e9,
        )
        if args.time and torch.cuda.is_available():
            sec = time_chain(cfg, args.steps)
            line += "  measured %.3f s = %.2f T-MAC/s" % (sec, mac / sec / 1e12)
        print(line)


if __name__ == "__main__":
    main()
