"""A second-order step on the deployed row scales: conjugate gradients on Hessian-vector products.

`bench/fit_scales.py` walks the same 62,976 numbers with 1500 Adam steps and lands at -0.0158 nats. The
quadratic model behind that walk is exact to 6e-05 (see `bench/hess_scale.py`), so a Newton step inside
the same trust region should reach the quadratic's own minimum, which Adam's first-order walk does not.
Cost is quoted before the run by `--iters`.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from bench.fit_scales import patch_npz, scalable
from trainer.configs import get
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM


def load(ship, dev):
    cfg = read_cfg(ship) or get("reference").model
    model = TinyLM(cfg).to(dev).eval()
    load_compressed(ship, model)
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    names = [n for n, _ in scalable(model)]
    return model, cfg, base, names


def rows_weights(base, names, delta):
    """The full parameter dict with every scalable row scaled by 1 + delta[name]."""
    out = {}
    for n, p in base.items():
        out[n] = p * (1.0 + delta[n]).unsqueeze(1) if n in names else p
    return out


def batch_loss(model, w, xb, yb, dev):
    xi = torch.as_tensor(xb, device=dev)
    yi = torch.as_tensor(yb, device=dev)
    lo = functional_call(model, w, (xi,))
    return F.cross_entropy(lo.reshape(-1, lo.shape[-1]), yi.reshape(-1), reduction="sum") / yi.numel()


def eval_loss_weights(model, w, batches, dev):
    """Token-weighted loss with explicit weights, on the math attention backend used for the HVPs."""
    with torch.no_grad():
        tot, n = 0.0, 0
        for xb, yb in batches:
            xi = torch.as_tensor(xb, device=dev)
            yi = torch.as_tensor(yb, device=dev)
            lo = functional_call(model, w, (xi,))
            tot += float(F.cross_entropy(lo.reshape(-1, lo.shape[-1]), yi.reshape(-1), reduction="sum"))
            n += yi.numel()
    return tot / n


def grad_and_hvp(model, base, names, batches, dev, vec):
    """The gradient and `H vec`, from one backward with `create_graph` (v'g has gradient H v).

    `vec = ones` returns the plain gradient; any other `vec` returns the Hessian-vector product.
    Batches are summed one at a time, so a graph never spans two batches.
    """
    grads = {n: torch.zeros_like(base[n][:, 0]) for n in names}
    hv = {n: torch.zeros_like(base[n][:, 0]) for n in names}
    for xb, yb in batches:
        s = {n: torch.ones_like(base[n][:, 0], requires_grad=True) for n in names}
        w = {n: base[n] * (s[n].unsqueeze(1) if n in names else torch.ones(1, device=dev)) for n in base}
        with sdpa_kernel(SDPBackend.MATH):
            loss = batch_loss(model, w, xb, yb, dev)
            g = torch.autograd.grad(loss, list(s.values()), create_graph=True)
            dot = sum((gi * vec[n]).sum() for gi, n in zip(g, names, strict=True))
            h = torch.autograd.grad(dot, list(s.values()))
        for gi, hi, n in zip(g, h, names, strict=True):
            grads[n] += gi.detach()
            hv[n] += hi.detach()
    return grads, hv


def cg(model, base, names, batches, dev, damp, iters):
    ones = {n: torch.ones_like(base[n][:, 0]) for n in names}
    g, _ = grad_and_hvp(model, base, names, batches, dev, ones)
    x = {n: torch.zeros_like(v) for n, v in g.items()}
    r = {n: -v for n, v in g.items()}
    p = {n: v.clone() for n, v in r.items()}

    def dot(a, b):
        return sum(float((a[n] * b[n]).sum()) for n in names)

    rr = dot(r, r)
    for _ in range(iters):
        _, hp = grad_and_hvp(model, base, names, batches, dev, p)
        hp = {n: hp[n] + damp * p[n] for n in names}
        php = dot(p, hp)
        if php <= 0:
            break
        a = rr / php
        for n in names:
            x[n] += a * p[n]
            r[n] -= a * hp[n]
        rr_new = dot(r, r)
        if rr_new < 1e-12 * max(rr, 1e-30):
            break
        for n in names:
            p[n] = r[n] + (rr_new / rr) * p[n]
        rr = rr_new
    return g, x


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ship", default="model_ref_codes.npz")
    ap.add_argument("--valid", default="data/shards_valid")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--eval-batches", type=int, default=512)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--damp", type=float, default=1.0)
    ap.add_argument("--max-drift", type=float, default=0.05)
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    dev = torch.device(args.device)
    model, cfg, base, names = load(args.ship, dev)
    hb = heldout_batches(args.valid, args.batches, 8, cfg.ctx)
    print(
        "%d rows, %d iters at %d batches, quoted %.0f s of HVP work"
        % (sum(base[n].shape[0] for n in names), args.iters, args.batches, args.iters * args.batches * 8.5)
    )
    t0 = time.perf_counter()
    g, x = cg(model, base, names, hb, dev, args.damp, args.iters)
    delta = {n: x[n].clamp(-args.max_drift, args.max_drift) for n in names}
    del x
    _, hd = grad_and_hvp(model, base, names, hb, dev, delta)
    lin = sum(float((g[n] * delta[n]).sum()) for n in names)
    quad = sum(float((hd[n] * delta[n]).sum()) for n in names)
    print(
        "cg done in %.0f s; |delta| max %.4f mean %.4f"
        % (
            time.perf_counter() - t0,
            max(float(v.abs().max()) for v in delta.values()),
            sum(float(v.abs().mean()) for v in delta.values()) / len(delta),
        )
    )
    print("predicted dL %+.5f  (lin %+.5f quad %+.5f)" % (lin + 0.5 * quad, lin, quad))
    eb = heldout_batches(args.valid, args.eval_batches, 8, cfg.ctx)
    shipped = eval_loss(model, eb, dev)
    newton = eval_loss_weights(model, rows_weights(base, names, delta), eb, dev)
    print(
        "%d batches: shipped %.4f  newton %.4f  measured %+.5f" % (args.eval_batches, shipped, newton, newton - shipped)
    )
    if args.out:
        patch_npz(args.ship, args.out, [(n, (1.0 + delta[n]).cpu().numpy()) for n in names])
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
