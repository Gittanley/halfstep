"""Price a replacement for the one transcendental left in the step: RMSNorm's `rsqrt`.

The ledger (docs/OPERATORS.md, PLAN X.7 item 4) asks for nats-priced elementary functions, not microbenchmarks:
a fast inverse square root is only worth having if it buys speed and costs almost nothing in nats. This tool
swaps the norm's reciprocal square root for three cheaper forms on the artifact that ships and scores them
with the same held-out protocol as the shipped number, so every row is a paired delta on identical batches.

    python -m bench.fn_price                 # 8 batches, CPU by default (the GPU is usually busy)
    python -m bench.fn_price --batches 16 --device cuda

Forms:
  exact     torch.rsqrt                     the control
  hack1     bit hack + 1 Newton step        ~1e-3 relative error before the iteration
  hack2     bit hack + 2 Newton steps       ~1e-6
  pow       torch.pow(x, -0.5)              algebraically identical, a different kernel

The known answer to beat: this repo's activation ladder already showed that a 10-24% logit error is the knee,
so a 1e-3 relative error in the norm should be free and a 3% one should not be. If `hack1` costs nats, the
instrument is mis-wired, not the approximation too weak.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from bench.score import tokens_per_byte
from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM


def _rsqrt_hack(x: torch.Tensor, iters: int) -> torch.Tensor:
    """Fast inverse square root: magic-constant seed plus `iters` Newton steps, all in float32.

    The seed must read the BITS OF x, not of its reciprocal: seeding from `rsqrt` and then re-seeding from
    those bits gave 87x relative error on a real activation, and 2 Newton steps made it worse (one round
    of debugging, 2026-11-28)."""
    i = x.view(torch.int32)
    y = (0x5F3759DF - (i >> 1)).view(torch.float32)
    for _ in range(iters):
        y = y * (1.5 - 0.5 * x * y * y)
    return y


def _inverse_root(m: torch.Tensor, form: str) -> torch.Tensor:
    if form == "exact":
        return torch.rsqrt(m)
    if form == "pow":
        return torch.pow(m, -0.5)
    if form.startswith("hack"):
        return _rsqrt_hack(m, int(form[-1]))
    raise ValueError(form)


def _make_norm(eps: float, form: str, layer: bool):
    def _norm(self, x: torch.Tensor, layer: bool = layer) -> torch.Tensor:
        if layer:
            m = x.var(-1, keepdim=True, unbiased=False) + eps
            centred = x - x.mean(-1, keepdim=True)
            inv = _inverse_root(m, form)
            return centred * inv * self.weight + self.bias
        m = x.pow(2).mean(-1, keepdim=True) + eps
        return x * _inverse_root(m, form) * self.weight

    return _norm


def score(model, batches, dev) -> tuple[float, float]:
    """Mean cross-entropy and seconds over the same batches, no grad."""
    total, t0 = 0.0, time.perf_counter()
    with torch.no_grad():
        for x, y in batches:
            lg = model(x.to(dev))
            total += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.to(dev).reshape(-1)).item()
    return total / len(batches), time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--path", default="model_ref_codes.npz")
    ap.add_argument("--shards", default="data/shards_valid")
    ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--forms", nargs="+", default=["exact", "hack1", "hack2", "pow"])
    args = ap.parse_args(argv)

    cfg = get("reference").model
    model = TinyLM(cfg)
    load_compressed(args.path, model)
    dev = torch.device(args.device)
    model.to(dev).eval()
    batches = list(heldout_batches(args.shards, args.batches, args.batch, min(args.seq, cfg.ctx)))
    tpb = tokens_per_byte(args.shards)[0]

    layer = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    rms = [m for m in model.modules() if isinstance(m, torch.nn.RMSNorm)]
    roots, is_layer = (layer, True) if layer else (rms, False)
    if not roots:
        print("no LayerNorm/RMSNorm in the model: nothing to price")
        return 2
    kind = "LayerNorm" if is_layer else "RMSNorm"
    print("%d %s modules: pricing the reciprocal square root inside them" % (len(roots), kind))
    return _sweep(model, roots, batches, dev, args.forms, tpb, is_layer)


def _sweep(model, roots, batches, dev, forms, tpb, is_layer) -> int:
    """Score each form with the norm replaced everywhere, restoring the control in between."""
    eps = float(getattr(roots[0], "eps", 1e-5))
    klass = torch.nn.LayerNorm if is_layer else torch.nn.RMSNorm
    orig = klass.forward
    rows = []
    for form in forms:
        klass.forward = _make_norm(eps, form, is_layer)
        nats, sec = score(model, batches, dev)
        rows.append((form, nats, sec))
        if form != "exact":
            print("%-6s val %.4f  (%.3f BPB)  %.2f s" % (form, nats, nats / tpb, sec))
        else:
            base = nats
            print("%-6s val %.4f  (%.3f BPB)  %.2f s  [control]" % (form, nats, nats / tpb, sec))
    klass.forward = orig

    print("\npaired against exact (nats; positive = worse):")
    for form, nats, sec in rows:
        if form == "exact":
            continue
        print("  %-6s %+.4f nats  (%.2fx the time)" % (form, nats - base, sec / rows[0][2]))
    worst = max((abs(nats - base) for form, nats, _ in rows if form != "exact"), default=0.0)
    print(
        "\nVERDICT %s: worst |delta| %.4f nats on %d batches"
        % ("PASS" if worst <= 0.02 else "FAIL", worst, len(batches))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
