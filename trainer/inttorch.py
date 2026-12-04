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
import torch.nn.functional as F

from trainer import intops

CODES_PER_BYTE = 4


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def defs_for_torch():
    """Declare the device-pointer entry points on the loaded DLL (idempotent)."""
    d = intops.lib()
    p = ctypes.c_void_p
    for name, n in (("intgemm_forward_dev", 8), ("intgemm_dx_dev", 7),
                    ("intgemm_forward8_dev", 8), ("intgemm_dx8_dev", 7)):
        fn = getattr(d, name)
        fn.argtypes = [p] * 4 + [ctypes.c_int] * 3 + [p] if n == 8 else [p] * 3 + [ctypes.c_int] * 3 + [p]
        fn.restype = ctypes.c_int
    return d


def quantize_acts_t(x, gamma=None):
    """(T,K) float -> (int8 (T,K), float32 (T,)) per-row absmax, optionally folding gamma in.

    One device kernel, not the torch chain it replaced: the elementwise quantiser cost 183 ms of a
    376 ms integer step, which is more than the GEMMs it feeds.
    """
    if not x.is_cuda:                      # CPU callers (tests, analysis) keep the torch path
        if gamma is not None:
            x = x * gamma
        sc = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        return (torch.round(x / sc).clamp_(-127, 127).to(torch.int8).contiguous(),
                sc.reshape(-1).contiguous())
    d = defs_for_torch()
    x = x.contiguous()
    if gamma is not None:
        gamma = gamma.contiguous()
    T, K = x.shape
    q = torch.empty(T, K, device=x.device, dtype=torch.int8)
    s = torch.empty(T, device=x.device, dtype=torch.float32)
    _check(d.intqacts_dev(_ptr(x), _ptr(gamma) if gamma is not None else None, _ptr(q), _ptr(s),
                          None, T, K), "intqacts_dev")
    return q, s


def quantize_tensor_t(x):
    """Per-tensor absmax quantisation for the wgrad GEMM, which needs one scalar scale.

    Codes are written with that same single scale. Quantising per row and then scaling by the
    tensor maximum reweights rows by their own maxima, which measured +0.5 nats on wt2.
    """
    if not x.is_cuda:
        scale = x.abs().max().clamp_min(1e-12) / 127.0
        return torch.round(x / scale).clamp_(-127, 127).to(torch.int8).contiguous(), float(scale)
    d = defs_for_torch()
    x = x.contiguous()
    T, K = x.shape
    smax = torch.zeros(1, device=x.device, dtype=torch.float32)
    _check(d.intqmax_dev(_ptr(x), None, _ptr(smax), T, K), "intqmax_dev")
    q = torch.empty(T, K, device=x.device, dtype=torch.int8)
    s = torch.empty(T, device=x.device, dtype=torch.float32)
    _check(d.intqfixed_dev(_ptr(x), _ptr(smax), _ptr(q), _ptr(s), T, K), "intqfixed_dev")
    return q, float(smax)


def ternary_t(w):
    """(N,K) float master -> (codes int8 (N,K) in {-1,0,1}, gamma (N,)) absmean scale.

    Packing is not differentiable, and running it with grad enabled left autograd nodes behind that
    made a gradient-checkpointed recompute save a different number of tensors than the forward did.
    """
    with torch.no_grad():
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
    """y = x @ (codes * gamma).T with integer forward and integer dX; dW integer or fp32."""

    @staticmethod
    def forward(ctx, x, w, dw_int, packed):
        ctx.dw_int = dw_int
        ctx.shape = x.shape
        d = defs_for_torch()
        x2 = x.reshape(-1, x.shape[-1])          # the kernels are 2-D: (tokens, features)
        codes, gamma, pcodes, pcodes_t = packed if packed is not None else pack_all(w)
        xq, sx = quantize_acts_t(x2)
        T, K = xq.shape
        N = w.shape[0]
        out = torch.empty(T, N, device=x.device, dtype=torch.float32)
        _check(d.intgemm_forward_dev(_ptr(xq), _ptr(pcodes), _ptr(sx), _ptr(gamma),
                                     T, N, K, _ptr(out)), "intgemm_forward_dev")
        ctx.packed = (pcodes, pcodes_t)
        ctx.save_for_backward(x2, gamma)
        return out.reshape(*x.shape[:-1], N)

    @staticmethod
    def backward(ctx, dy):
        d = defs_for_torch()
        (x, gamma) = ctx.saved_tensors
        pcodes, pcodes_t = ctx.packed
        dy = dy.reshape(-1, dy.shape[-1]).contiguous()
        # gamma lives on the reduction axis here, so it is folded into dOut before quantising
        doq, so = quantize_acts_t(dy, gamma)
        T, N = doq.shape
        K = x.shape[1]
        dx = torch.empty(T, K, device=x.device, dtype=torch.float32)
        _check(d.intgemm_dx_dev(_ptr(doq), _ptr(pcodes_t), _ptr(so),
                                T, K, N, _ptr(dx)), "intgemm_dx_dev")
        if ctx.dw_int:
            dq, s_o = quantize_tensor_t(dy)
            xq, s_a = quantize_tensor_t(x)
            dw = torch.empty(N, K, device=x.device, dtype=torch.float32)
            _check(d.intgemm_dw_dev(_ptr(dq), _ptr(xq), s_o, s_a, N, K, T, _ptr(dw)),
                   "intgemm_dw_dev")
        else:
            dw = dy.t() @ x
        return dx.reshape(ctx.shape), dw, None, None


def int8_t(w):
    """(N,K) float master -> (codes int8 in [-127,127], gamma (N,)) per-row absmax scale.

    This is the codebook the shipped embedding and position tables use; the blocks are ternary.
    """
    with torch.no_grad():
        gamma = (w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0)
        codes = torch.round(w / gamma).clamp_(-127, 127).to(torch.int8).contiguous()
        return codes, gamma.reshape(-1).contiguous()


class _IntLinear8(torch.autograd.Function):
    """y = x @ (codes8 * gamma).T, integer forward and integer dX, fp32 dW."""

    @staticmethod
    def forward(ctx, x, w, packed):  # noqa: ARG004  (w is carried for symmetry with apply)
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        codes, gamma = packed
        q, sx = quantize_acts_t(x2)
        T, K = q.shape
        N = codes.shape[0]
        out = torch.empty(T, N, device=x.device, dtype=torch.float32)
        d = defs_for_torch()
        _check(d.intgemm_forward8_dev(_ptr(q), _ptr(codes), _ptr(sx), _ptr(gamma),
                                      T, N, K, _ptr(out)), "intgemm_forward8_dev")
        ctx.save_for_backward(x2, gamma)
        # dX reduces over the OUTPUT features, so it needs the weight transposed (K, N) exactly
        # like the ternary path's packed_T
        ctx.codes_t = codes.t().contiguous()
        ctx.shape = shape
        return out.reshape(*shape[:-1], N)

    @staticmethod
    def backward(ctx, dy):
        d = defs_for_torch()
        (x, gamma) = ctx.saved_tensors
        dy = dy.reshape(-1, dy.shape[-1]).contiguous()
        # gamma sits on the reduction axis of dX, so fold it in before quantising
        doq, so = quantize_acts_t(dy, gamma)
        T, N = doq.shape
        K = x.shape[1]
        dx = torch.empty(T, K, device=x.device, dtype=torch.float32)
        _check(d.intgemm_dx8_dev(_ptr(doq), _ptr(ctx.codes_t), _ptr(so), T, K, N, _ptr(dx)),
               "intgemm_dx8_dev")
        # fp32 dW: the head's dlogits are ~1e-4 each, so a per-tensor int8 scale would erase them
        return dx.reshape(ctx.shape), dy.t() @ x, None


def _check_shape(x, w, dw_int=False):
    """The kernels' contract, said out loud: K % 4 for the 2-bit packing and the K%4 guard, T % 4 for
    the wgrad kernel. Without this the wgrad returns rc=1 with an empty error string and the packer
    raises a bare reshape error."""
    K = x.shape[-1]
    if K % CODES_PER_BYTE:
        raise ValueError("input width %d is not a multiple of %d (trainer/inttorch.py packs 4 codes "
                         "per byte)" % (K, CODES_PER_BYTE))
    if w is not None and w.shape[-1] != K:
        raise ValueError("weight width %d does not match input width %d" % (w.shape[-1], K))
    if w is not None and w.shape[0] % CODES_PER_BYTE:  # the transposed packing packs along N
        raise ValueError("output width %d is not a multiple of %d" % (w.shape[0], CODES_PER_BYTE))
    if dw_int and (x.numel() // K) % 4:
        raise ValueError("the integer wgrad needs a token count that is a multiple of 4, got %d"
                         % (x.numel() // K))


def int_linear8(x, w, packed=None):
    """Drop-in for F.linear(x, w) with int8 weights: integer forward and integer dX, fp32 dW."""
    _check_shape(x, w)
    if not x.is_cuda:
        return F.linear(x, w)
    if packed is None:
        packed = int8_t(w)
    return _IntLinear8.apply(x, w, packed)


def pack_all(w):
    """(codes, gamma, packed, packed_transposed) - everything that depends only on the weight."""
    codes, gamma = ternary_t(w)
    return codes, gamma, pack_t(codes), pack_t(codes.t().contiguous())


def int_linear(x, w, dw_int=False, packed=None):
    """Drop-in for F.linear(x, w) with the integer forward/backward split.

    Pass `packed` from pack_all() to avoid re-packing an unchanged weight: packing is 2.1 ms per
    layer, which was most of the difference between a 4.2x kernel and a 1.0x layer.
    """
    _check_shape(x, w, dw_int)
    if not x.is_cuda:  # sibling guard: a CPU tensor handed to the kernel poisons the CUDA context
        return F.linear(x, w)
    return _IntLinear.apply(x, w, dw_int, packed)
