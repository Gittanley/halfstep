"""Price a replacement for `exp` in the head's softmax, on the artifact that ships.

`exp` is the last transcendental in the hot path (GELU is already `tanh`, free). Two ways to remove it
without a table: a polynomial with a clamp, and `exp(x) = lim (1 + x/n)^n` evaluated by squaring. Both
are pure multiply/add. The question this tool answers is what they cost in nats, measured on real logits
from `model_ref_codes.npz` over the same 512-batch held-out protocol the shipped number uses.

    python -m bench.exp_search              # 64 batches, all forms
    python -m bench.exp_search --batches 16

Every row is the same draw, so the deltas are paired: `nats_se` is the standard error of the per-batch
paired delta, which is much smaller than the spread of the losses themselves.
"""

import argparse
import math
import statistics
import time

import torch

from bench.score import BATCH, SEQ, sha, tokens_per_byte
from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM

SHIPPED = "model_ref_codes.npz"


def _clamp(x):
    return torch.clamp(x, min=0.0)


def e_exp(u, _kw):
    return torch.exp(u)


def _poly(u, kw):
    n = kw["n"]
    out = torch.ones_like(u)
    term = torch.ones_like(u)
    for k in range(1, n + 1):
        term = term * u / k
        out = out + term
    return _clamp(out)


def _sqrt_doubling(u, kw):
    """(1 + u/n)^n by squaring: n multiplies, no transcendental. u <= 0 so the base stays in [0, 1]."""
    n = kw["n"]
    x = _clamp(1.0 + u / n)
    k = 1
    while k < n:
        x = x * x
        k *= 2
    return x


FORMS = {
    "exp": (e_exp, {}),
    "poly8": (_poly, {"n": 8}),
    "poly12": (_poly, {"n": 12}),
    "sq256": (_sqrt_doubling, {"n": 256}),
    "sq1024": (_sqrt_doubling, {"n": 1024}),
    "sq4096": (_sqrt_doubling, {"n": 4096}),
}


def logits_to_row(z, y, f, kw):
    """Cross-entropy and top-1 in nats for one batch, with `f` standing in for `exp`."""
    m = z.max(dim=-1, keepdims=True).values
    u = z - m
    e = torch.clamp(f(u, kw), min=1e-30)
    zs = torch.log(e.sum(dim=-1, keepdims=True))
    lp = u - zs
    nll = -lp.gather(-1, y[..., None]).mean()
    top1 = (z.argmax(-1) == y).float().mean()
    return float(nll.item()), float(top1.item())


def run(batches, dev, path, shard_dir):
    model = TinyLM(get("reference").model).to(dev)
    load_compressed(path, model)
    model.eval()
    rows = {name: [] for name in FORMS}
    top1 = {name: [] for name in FORMS}
    n_seen = 0
    with torch.no_grad():
        for x, y in heldout_batches(shard_dir, batches, BATCH, SEQ):
            z = model(x.to(dev)).float()
            yb = y.to(dev)
            for name, (f, kw) in FORMS.items():
                nll, acc = logits_to_row(z, yb, f, kw)
                rows[name].append(nll)
                top1[name].append(acc)
            n_seen += z.shape[0] * z.shape[1]
    base = rows["exp"]
    out = []
    for name in FORMS:
        nats = statistics.fmean(rows[name])
        delta = [a - b for a, b in zip(rows[name], base, strict=True)]
        out.append(
            {
                "form": name,
                "nats": round(nats, 5),
                "dnats": round(statistics.fmean(delta), 6),
                "dnats_se": round(statistics.stdev(delta) / math.sqrt(len(delta)), 6) if len(delta) > 1 else 0.0,
                "top1": round(statistics.fmean(top1[name]), 4),
                "tokens": n_seen,
            }
        )
    return out


def cost(dev, reps=5):
    """Wall time of the elementwise replacement alone, on the shape one step uses. Indicative only."""
    z = torch.randn(BATCH * SEQ, 8192, device=dev) * 3.0
    u = z - z.max(-1, keepdims=True).values
    rows = {}
    for name, (f, kw) in FORMS.items():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            e = torch.clamp(f(u, kw), min=1e-30)
            torch.log(e.sum(-1, keepdims=True))
        torch.cuda.synchronize()
        rows[name] = (time.perf_counter() - t0) / reps
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--artifact", default=SHIPPED)
    ap.add_argument("--shards", default="data/shards_valid")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    dev = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"

    tpb = tokens_per_byte(args.shards)[0]
    print(
        "artifact %s sha %s, %d batches of %dx%d, tok/byte %.4f"
        % (args.artifact, sha(args.artifact), args.batches, BATCH, SEQ, tpb)
    )
    rows = run(args.batches, dev, args.artifact, args.shards)
    for r in rows:
        print(
            "  %-8s nats %.5f  dnats %+0.6f (se %.6f)  top1 %.4f"
            % (r["form"], r["nats"], r["dnats"], r["dnats_se"], r["top1"])
        )
    if dev == "cuda":
        t = cost(dev)
        for name, sec in t.items():
            print(
                "  %-8s elementwise %.3f ms per step-sized batch (exp baseline %.3f)"
                % (name, sec * 1e3, t["exp"] * 1e3)
            )


if __name__ == "__main__":
    main()
