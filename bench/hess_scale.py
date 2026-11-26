"""Price a scale perturbation with exact Hessian-vector products instead of the diagonal bound.

The diagonal Fisher bound predicts the wrong sign for the scale-refit gain (six independent instances), so
every closed form built on it fails. This asks the weaker but honest question: over the perturbation that
was actually shipped, does the exact quadratic model `dL = g.dw + 0.5 dw'H dw` reproduce the measured
`dL`? The perturbation lives in row-scale space (54,272 numbers), which is small enough for an HVP.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM


def base_and_ratio(ship_path, fit_path, dev):
    """Load both artifacts; the per-row multiplier that turns shipped weights into fitted weights."""
    cfg = read_cfg(ship_path) or get("reference").model
    model = TinyLM(cfg).to(dev).eval()
    load_compressed(ship_path, model)
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    fit = TinyLM(cfg).to(dev).eval()
    load_compressed(fit_path, fit)
    ratio = {}
    for n, p in fit.named_parameters():
        b = base[n]
        q = p.detach()
        if q.dim() == 2:
            num, den = q.norm(dim=1), b.norm(dim=1)
        else:
            num, den = q.abs(), b.abs()
        r = torch.where(den > 0, num / den.clamp_min(1e-30), torch.ones_like(den))
        ratio[n] = r.to(dev)
    return model, cfg, base, ratio


def loss_of(model, weights, batches, dev):
    with torch.no_grad():
        tot, n = 0.0, 0
        for xb, yb in batches:
            xi = torch.as_tensor(xb, device=dev)
            yi = torch.as_tensor(yb, device=dev)
            lo = functional_call(model, weights, (xi,))
            tot += float(F.cross_entropy(lo.reshape(-1, lo.shape[-1]), yi.reshape(-1), reduction="sum"))
            n += yi.numel()
    return tot / n


def quad_model(model, base, ratio, batches, dev, step_of):
    """g . dw and dw' H dw at dw = step_of(ratio), summed one batch at a time (linear in the data)."""
    dw = {n: d.detach() for n, d in step_of(ratio).items()}
    # the fused attention backward has no second derivative; the math backend does
    lin = 0.0
    quad = 0.0
    ntok = sum(int(yb.numel()) for _, yb in batches)
    for xb, yb in batches:
        ones = {n: torch.ones_like(r, requires_grad=True) for n, r in ratio.items()}
        w = {n: p * (ones[n].unsqueeze(1) if p.dim() == 2 else ones[n]) for n, p in base.items() if n in ones}
        xi = torch.as_tensor(xb, device=dev)
        yi = torch.as_tensor(yb, device=dev)
        with sdpa_kernel(SDPBackend.MATH):
            lo = functional_call(model, w, (xi,))
            loss = F.cross_entropy(lo.reshape(-1, lo.shape[-1]), yi.reshape(-1), reduction="sum") / ntok
            grads = torch.autograd.grad(loss, list(ones.values()), create_graph=True)
            dot = sum((g * dw[n]).sum() for g, n in zip(grads, ones, strict=True))
            hv = torch.autograd.grad(dot, list(ones.values()))
        lin += sum(float((g.detach() * dw[n]).sum()) for g, n in zip(grads, ones, strict=True))
        quad += sum(float((h.detach() * dw[n]).sum()) for h, n in zip(hv, ones, strict=True))
        del w, grads, hv, dot, loss, lo, ones
    fit_weights = {n: p * (ratio[n].unsqueeze(1) if p.dim() == 2 else ratio[n]) for n, p in base.items() if n in ratio}
    measured = loss_of(model, fit_weights, batches, dev) - loss_of(model, base, batches, dev)
    return {"lin": lin, "quad": quad, "pred": lin + 0.5 * quad, "measured": measured}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ship", default="model_ref_codes.npz")
    ap.add_argument("--fit", default="model_ref_scales_d0.05_1500.npz")
    ap.add_argument("--valid", default="data/shards_valid")
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    dev = torch.device(args.device)
    model, cfg, base, ratio = base_and_ratio(args.ship, args.fit, dev)
    batches = heldout_batches(args.valid, args.batches, 8, cfg.ctx)
    t0 = time.perf_counter()

    def real(r):
        return {n: (v - 1.0) for n, v in r.items()}

    def shuffled(r):
        g = torch.Generator(device="cpu").manual_seed(0)
        out = {}
        for n, v in r.items():
            idx = torch.randperm(v.numel(), generator=g)
            out[n] = v[idx].to(v.device) - 1.0
        return out

    real_res = quad_model(model, base, ratio, batches, dev, real)
    ctl_res = quad_model(model, base, ratio, batches, dev, shuffled)
    n_scale = sum(v.numel() for v in ratio.values())
    print("%d rows, %d batches, %.1f s" % (n_scale, len(batches), time.perf_counter() - t0))
    for tag, r in (("shipped->fit", real_res), ("row-shuffled", ctl_res)):
        print(
            "%-13s lin %+.5f  quad %+.5f  pred %+.5f  measured %+.5f  err %+.5f"
            % (tag, r["lin"], r["quad"], r["pred"], r["measured"], r["pred"] - r["measured"])
        )
    share = real_res["quad"] / (abs(real_res["lin"]) + abs(real_res["quad"]) + 1e-30)
    print("quadratic share of the predicted drop %.3f" % share)
    print("VERDICT %s" % ("PASS" if abs(real_res["pred"] - real_res["measured"]) <= 0.005 else "FAIL"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
