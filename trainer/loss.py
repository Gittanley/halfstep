"""Cross entropy without the logit tensor.

The flat head makes `B*T*V` fp32 numbers: 134 MB per step at the shipped config. That tensor is written
once and read twice (a max pass, then a logsumexp pass), and it is only ever consumed by the softmax.
This computes the same loss in vocabulary chunks, so the peak is `B*T*chunk`, and it does it in ONE pass
because the shift does not need the max: with int8 activations the logits obey
`|logit| <= ||x||_2 * max_row ||w||_2`, measured at most 70.6 log2 binades from the realised maximum
(`bench/attn_bound.py`), well inside fp32's ~126. A constant shift is exact where the max shift is exact;
it only changes rounding.

Backward recomputes the logits chunk by chunk instead of storing them, which is where the memory comes
from; the gradient is the textbook `(softmax - onehot)`, so it is the same gradient
`F.cross_entropy` produces, not an approximation.
"""

from __future__ import annotations

import torch

CHUNK = 1024


class _ChunkedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, target, chunk):
        n = x.shape[0]
        v = w.shape[0]
        shift = x.norm(dim=1) * w.norm(dim=1).max()  # static softmax shift, see module docstring
        acc = torch.zeros(n, device=x.device, dtype=torch.float32)
        true = torch.zeros(n, device=x.device, dtype=torch.float32)
        with torch.no_grad():
            for lo in range(0, v, chunk):
                hi = min(lo + chunk, v)
                logits = x @ w[lo:hi].T
                acc += (logits - shift[:, None]).exp().sum(dim=1)
                sel = (target >= lo) & (target < hi)
                if sel.any():
                    pick = (target - lo).clamp(0, hi - lo - 1)
                    true = true + torch.where(sel, logits.gather(1, pick[:, None])[:, 0], 0.0)
        lse = shift + acc.log()
        ctx.save_for_backward(x, w, target, lse)
        ctx.chunk = chunk
        return (lse - true).mean()

    @staticmethod
    def backward(ctx, grad):
        x, w, target, lse = ctx.saved_tensors
        n, v = x.shape[0], w.shape[0]
        scale = grad / n
        gx = torch.zeros_like(x)
        gw = torch.zeros_like(w)
        for lo in range(0, v, ctx.chunk):
            hi = min(lo + ctx.chunk, v)
            logits = x @ w[lo:hi].T
            p = (logits - lse[:, None]).exp()
            sel = (target >= lo) & (target < hi)
            if sel.any():
                p[torch.arange(n, device=x.device)[sel], (target - lo)[sel]] -= 1.0
            p *= scale
            gx += p @ w[lo:hi]
            gw[lo:hi] = p.T @ x
        return gx, gw, None, None


def chunked_ce(x, w, target, chunk=CHUNK):
    """Mean cross entropy of `x @ w.T` against `target`, without materialising `x @ w.T`.

    x: (N, d) float32, w: (V, d) float32 (the tied head weight), target: (N,) long in [0, V).
    """
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("expected x (N, d) and w (V, d), got %r and %r" % (tuple(x.shape), tuple(w.shape)))
    if target.min() < 0 or target.max() >= w.shape[0]:
        raise ValueError("target outside the vocabulary")
    return _ChunkedCE.apply(x, w, target, int(chunk))


def chunked_ce_loss(out, targets, w, cfg):
    """Adapter with the same contract as `model.head_nll`, for the flat head only."""
    if cfg.n_pages:
        raise NotImplementedError("chunked cross entropy supports the flat head only")
    return chunked_ce(out.reshape(-1, out.shape[-1]), w, targets.reshape(-1), cfg.chunked_ce or CHUNK)


class _ChunkedCE8(torch.autograd.Function):
    """The same loss with each chunk's logits produced by the int8 dp4a kernel.

    Measured reason this exists (T9.2): the fp32 chunked loss is a capacity lever that costs 18.6% of the
    step on the integer path (344.5 ms against 290.6 ms flat), because it recomputes the head matmul in
    fp32 twice while the flat path's head is one cheap dp4a GEMM. Using the same kernel per chunk should
    recover that: the head weights are already int8 in the shipped artifact, so the codes are the model.

    The gradient of the dequantised weight is exactly `p.T @ x` (chain rule through gamma * codes), so it
    is returned as the gradient of the fp32 master and the STE comes for free.
    """

    @staticmethod
    def forward(ctx, x, _w, packed, target, chunk):
        from trainer.inttorch import _check, _ptr, defs_for_torch, quantize_acts_t  # noqa: PLC0415

        codes, gamma = packed
        n, v = x.shape[0], codes.shape[0]
        d = defs_for_torch()
        q, sx = quantize_acts_t(x)
        deq = codes.to(torch.float32).norm(dim=1) * gamma
        shift = x.norm(dim=1) * deq.max()
        acc = torch.zeros(n, device=x.device, dtype=torch.float32)
        true = torch.zeros(n, device=x.device, dtype=torch.float32)
        for lo in range(0, v, chunk):
            hi = min(lo + chunk, v)
            nu = hi - lo
            logits = torch.empty(n, nu, device=x.device, dtype=torch.float32)
            _check(d.intgemm_forward8_dev(_ptr(q), _ptr(codes[lo:hi]), _ptr(sx), _ptr(gamma[lo:hi]),
                                          n, nu, x.shape[1], _ptr(logits)), "intgemm_forward8_dev")
            acc += (logits - shift[:, None]).exp().sum(dim=1)
            sel = (target >= lo) & (target < hi)
            if sel.any():
                pick = (target - lo).clamp(0, nu - 1)
                true = true + torch.where(sel, logits.gather(1, pick[:, None])[:, 0], 0.0)
        lse = shift + acc.log()
        ctx.save_for_backward(x, codes, gamma, target, lse)
        ctx.chunk = chunk
        return (lse - true).mean()

    @staticmethod
    def backward(ctx, grad):
        from trainer.inttorch import _check, _ptr, defs_for_torch, quantize_acts_t  # noqa: PLC0415

        x, codes, gamma, target, lse = ctx.saved_tensors
        n, v = x.shape[0], codes.shape[0]
        d = defs_for_torch()
        q, sx = quantize_acts_t(x)
        scale = grad / n
        gx = torch.zeros_like(x)
        gw = torch.zeros(v, x.shape[1], device=x.device, dtype=torch.float32)
        for lo in range(0, v, ctx.chunk):
            hi = min(lo + ctx.chunk, v)
            nu = hi - lo
            logits = torch.empty(n, nu, device=x.device, dtype=torch.float32)
            _check(d.intgemm_forward8_dev(_ptr(q), _ptr(codes[lo:hi]), _ptr(sx), _ptr(gamma[lo:hi]),
                                          n, nu, x.shape[1], _ptr(logits)), "intgemm_forward8_dev")
            p = (logits - lse[:, None]).exp()
            sel = (target >= lo) & (target < hi)
            if sel.any():
                p[torch.arange(n, device=x.device)[sel], (target - lo)[sel]] -= 1.0
            p = p * scale
            gw[lo:hi] = p.T @ x
            doq, so = quantize_acts_t(p.contiguous(), gamma[lo:hi])
            dxc = torch.empty(n, x.shape[1], device=x.device, dtype=torch.float32)
            _check(d.intgemm_dx8_dev(_ptr(doq), _ptr(codes[lo:hi].t().contiguous()), _ptr(so),
                                     n, x.shape[1], nu, _ptr(dxc)), "intgemm_dx8_dev")
            gx += dxc
        return gx, gw, None, None, None


def chunked_ce8(x, w, target, chunk=CHUNK):
    """`chunked_ce` with the head matmuls on the int8 dp4a kernels. CUDA only; falls back otherwise."""
    from trainer.inttorch import int8_t  # noqa: PLC0415

    if not x.is_cuda:
        return chunked_ce(x, w, target, chunk)
    return _ChunkedCE8.apply(x, w, int8_t(w), target, int(chunk))


def chunked_ce8_loss(out, targets, w, cfg):
    """Adapter with the same contract as `model.head_nll`, for the flat head only."""
    if cfg.n_pages:
        raise NotImplementedError("chunked cross entropy supports the flat head only")
    return chunked_ce8(out.reshape(-1, out.shape[-1]), w, targets.reshape(-1),
                       cfg.chunked_ce or CHUNK)
