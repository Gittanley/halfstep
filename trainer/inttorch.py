"""trainer/inttorch.py -- the integer GEMMs behind a torch autograd Function.

The shipped model is trained with quantise-on-forward in fp32 (QAT), so the arithmetic it wants is
exactly what the dp4a kernels compute: ternary codes times int8 activations, int32 accumulate,
scales applied after. This module expresses that as a normal autograd op, so it drops into an
nn.Linear-shaped slot and AdamW keeps working on the fp32 masters.

Adopted split (measured, docs/MEASURED.md):
    forward  integer      4.2x faster than the fp32 cuBLAS path at the step's real shapes
    dX       integer      4.2x faster
    dW       torch fp32   the hand-written fp32 wgrad kernel is 0.77-0.98 T-MAC/s, slower than cuBLAS

shortcut: dimensions must be multiples of 4 (the 2-bit packing and the K%4 kernel guard);
every width in the reference config is 512/1536/2048/8192, so this holds. Revisit for odd widths.
"""
import ctypes

import torch

from trainer import intops

CODES_PER_BYTE = 4


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def defs_for_torch():
    """Declare the device-pointer entry points on the loaded DLL (idempotent)."""
    d = intops.lib()
    p = ctypes.c_void_p
    for name, n in (("intgemm_forward_dev", 8), ("intgemm_dx_dev", 7)):
        fn = getattr(d, name)
        fn.argtypes = [p] * 4 + [ctypes.c_int] * 3 + [p] if n == 8 else [p] * 3 + [ctypes.c_int] * 3 + [p]
        fn.restype = ctypes.c_int
    return d


def quantize_acts_t(x):
    """(T,K) float -> (int8 (T,K), float32 (T,)) per-token absmax, the QAT 'acts' recipe."""
    s = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    q = torch.round(x / s).clamp_(-127, 127).to(torch.int8).contiguous()
    return q, s.reshape(-1).contiguous()


def ternary_t(w):
    """(N,K) float master -> (codes int8 (N,K) in {-1,0,1}, gamma (N,)) absmean scale."""
    gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    codes = torch.round(w / gamma).clamp_(-1, 1).to(torch.int8)
    return codes, gamma.reshape(-1).contiguous()


def pack_t(codes):
    """(rows, cols) int8 {-1,0,1} -> (rows, cols/4) uint8, the same layout as q158.pack_codes."""
    rows, cols = codes.shape
    c = (codes.to(torch.int16) + 1).to(torch.uint8).reshape(rows, cols // CODES_PER_BYTE, CODES_PER_BYTE)
    packed = (c[..., 0].to(torch.int32) | (c[..., 1].to(torch.int32) << 2)
              | (c[..., 2].to(torch.int32) << 4) | (c[..., 3].to(torch.int32) << 6))
    return packed.to(torch.uint8).contiguous()


def _check(rc, what):
    if rc:
        raise RuntimeError("%s failed rc=%d: %s"
                           % (what, rc, intops.lib().intgemm_last_error().decode()))


class _IntLinear(torch.autograd.Function):
    """y = x @ (codes * gamma).T with integer forward and integer dX; dW stays fp32 in torch."""

    @staticmethod
    def forward(ctx, x, w):
        d = defs_for_torch()
        codes, gamma = ternary_t(w)
        xq, sx = quantize_acts_t(x)
        T, K = xq.shape
        N = w.shape[0]
        out = torch.empty(T, N, device=x.device, dtype=torch.float32)
        _check(d.intgemm_forward_dev(_ptr(xq), _ptr(pack_t(codes)), _ptr(sx), _ptr(gamma),
                                     T, N, K, _ptr(out)), "intgemm_forward_dev")
        ctx.save_for_backward(x, codes, gamma)
        return out

    @staticmethod
    def backward(ctx, dy):
        d = defs_for_torch()
        (x, codes, gamma) = ctx.saved_tensors
        dy = dy.contiguous()
        # gamma lives on the reduction axis here, so it is folded into dOut before quantising
        doq, so = quantize_acts_t(dy * gamma)
        T, N = doq.shape
        K = x.shape[1]
        dx = torch.empty(T, K, device=x.device, dtype=torch.float32)
        _check(d.intgemm_dx_dev(_ptr(doq), _ptr(pack_t(codes.t().contiguous())), _ptr(so),
                                T, K, N, _ptr(dx)), "intgemm_dx_dev")
        dw = dy.t() @ x
        return dx, dw


def int_linear(x, w):
    """Drop-in for F.linear(x, w) with the integer forward/backward split."""
    return _IntLinear.apply(x, w)
