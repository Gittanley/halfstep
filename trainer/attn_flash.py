"""Forward of the hand-written fused causal attention, checked against torch's SDPA.

Stage 1 only: the forward kernel. The point is the rate, not yet the training path, so this module
exposes a plain function and an autograd Function whose backward is still torch's.
"""

import ctypes
import pathlib

import torch

_LIB = None


def _lib():
    """Load trainer/csrc/attn_flash.dll once."""
    global _LIB
    if _LIB is not None:
        return _LIB
    p = pathlib.Path(__file__).resolve().parent / "csrc"
    exe = p / "intgemm.dll"
    dev = ctypes.CDLL(str(exe)) if exe.exists() else None
    lib = ctypes.CDLL(str(p / "attn_flash.dll"))
    if dev is not None:  # share the already-loaded CUDA context
        del dev
    lib.attn_fwd_dev.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.attn_fwd_dev.restype = ctypes.c_int
    _LIB = lib
    return lib


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def attn_forward(q, k, v, causal=True):
    """q, k, v: (B, H, T, 64) fp32 CUDA -> (out, lse). Causal only."""
    if not causal:
        raise ValueError("attn_forward: causal=False is not implemented")
    if q.dtype is not torch.float32 or k.dtype is not torch.float32 or v.dtype is not torch.float32:
        raise ValueError("attn_forward: q, k, v must be fp32")
    b, h, t, d = q.shape
    if d != 64:
        raise ValueError("attn_forward: head dim must be 64, got %d" % d)
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q)
    lse = torch.empty((b * h, t), dtype=torch.float32, device=q.device)
    rc = _lib().attn_fwd_dev(_ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(lse), b, h, t, ctypes.c_float(1.0 / d**0.5))
    if rc != 0:
        raise RuntimeError("attn_fwd_dev failed with %d" % rc)
    return out, lse


class _Attn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        out, lse = attn_forward(q, k, v)
        ctx.save_for_backward(q, k, v, out, lse)
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, lse = ctx.saved_tensors
        # placeholder: torch's own attention backward on the same inputs, so the forward can be
        # measured and trained before the hand-written backward exists
        qq = q.detach().requires_grad_(True)
        kk = k.detach().requires_grad_(True)
        vv = v.detach().requires_grad_(True)
        y = torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
        (dq, dk, dv) = torch.autograd.grad(y, (qq, kk, vv), do, allow_unused=False)
        return dq, dk, dv


def attn(q, k, v):
    """Autograd wrapper: fused forward, torch backward for now."""
    return _Attn.apply(q, k, v)
