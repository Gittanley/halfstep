"""What does causal attention cost here, and which available backend is cheapest at the reference shape?

The profile (MEASURED, "After the optimiser kernel") puts 45.9 ms of a 204.3 ms reference step in
attention backward, using torch's memory-efficient kernel. Before writing a hand-fused backward
(trainer/csrc/attn_flash.cu has a forward only), this measures the shape the model actually runs and
every backend torch offers on this card, so the decision is made on the card's own numbers.

    python -m bench.attn_backend                 # CPU prints the shape and exits; GPU times the backends
    python -m bench.attn_backend --device cuda
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from trainer.configs import get

REPEAT = 20


def shape(rung="reference", batch=8, ctx=512):
    cfg = get(rung).model
    return batch, cfg.heads, ctx, cfg.d // cfg.heads, cfg.n_kv or cfg.heads


def time_once(q, k, v, backend, dtype):
    dev = q.device
    qq = q.to(dtype).detach().requires_grad_(True)
    kk = k.to(dtype).detach().requires_grad_(True)
    vv = v.to(dtype).detach().requires_grad_(True)
    ctx = (
        torch.nn.attention.sdpa_kernel([backend])
        if backend is not None
        else torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
    )
    with ctx:
        y = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
        g = torch.ones_like(y)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        t0 = time.perf_counter()
        for _ in range(REPEAT):
            y = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
            torch.autograd.grad(y, (qq, kk, vv), g, retain_graph=False)
        torch.cuda.synchronize() if dev.type == "cuda" else None
    return (time.perf_counter() - t0) / REPEAT * 1e3


def run(dev="cuda", rung="reference", batch=8, ctx=512):
    B, H, T, D, KV = shape(rung, batch, ctx)
    print("shape B=%d H=%d T=%d D=%d n_kv=%d (GQA %s)" % (B, H, T, D, KV, KV != H))
    if not torch.cuda.is_available() or dev == "cpu":
        print("no CUDA: nothing timed")
        return []
    torch.manual_seed(0)
    q = torch.randn(B, H, T, D, device=dev)
    k = torch.randn(B, KV, T, D, device=dev)
    v = torch.randn(B, KV, T, D, device=dev)
    SDP = torch.nn.attention.SDPBackend
    rows = []
    for name, backend, dt in [
        ("efficient fp32", SDP.EFFICIENT_ATTENTION, torch.float32),
        ("math fp32", None, torch.float32),
        ("efficient fp16", SDP.EFFICIENT_ATTENTION, torch.float16),
        ("math fp16", None, torch.float16),
    ]:
        try:
            ms = time_once(q, k, v, backend, dt)
        except Exception as exc:  # a backend the build does not ship
            print("%-16s unavailable: %s" % (name, str(exc).splitlines()[0][:90]))
            continue
        rows.append((ms, name))
        print("%-16s fwd+bwd %7.2f ms" % (name, ms))
    if rows:
        rows.sort()
        print(
            "cheapest: %s at %.2f ms (%.1f%% of a 204.3 ms step)" % (rows[0][1], rows[0][0], 100 * rows[0][0] / 204.3)
        )
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    a = ap.parse_args()
    run(a.device, a.rung, a.batch, a.ctx)
