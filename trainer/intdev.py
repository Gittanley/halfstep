"""Device-resident integer layer: allocate once, step device-side.

The per-call entry points in `trainer.intops` run a `cudaMalloc`, a pageable upload, the kernel, and
a pageable download on every invocation. Measured on the prototype's real shape (512 x 8192, K=64)
that was 11.65 ms against 0.065 ms of compute, so 0.55% efficiency and a 2,555 tok/s step.

`DeviceLayer` keeps codes, gamma, activations and scales on the device for the handle's lifetime and
stages transfers through page-locked memory. Same kernels: `trainer/csrc/inttrain.cu` includes the
verified GEMM sources, so nothing here is a second implementation.
"""
import ctypes

import numpy as np

from trainer import intops
from trainer.q158 import pack_codes, pack_ternary_dx, quantize_ternary
from trainer.quant import quantize_acts


class DeviceLayer:
    """One IntLinear's device state. Weights must be set before forward."""

    def __init__(self, N, K, max_tokens):
        self.N, self.K, self.max_tokens = N, K, max_tokens
        self._h = intops.lib().il_create(N, K, max_tokens)
        if not self._h:
            raise RuntimeError("il_create failed for %d x %d, %d tokens" % (N, K, max_tokens))
        self._w = None

    def set_weights(self, w):
        w = np.asarray(w, dtype=np.float32)
        if w.shape != (self.N, self.K):
            raise ValueError("expected weights %r, got %r" % ((self.N, self.K), w.shape))
        q, gamma = quantize_ternary(w)
        codes_t, _ = pack_ternary_dx(w)
        rc = intops.lib().il_set_weights(self._h, intops._ptr(intops._u8(pack_codes(q))),
                                         intops._ptr(intops._u8(codes_t)),
                                         intops._ptr(intops._f32(gamma)))
        if rc:
            raise RuntimeError("il_set_weights rc=%d: %s"
                               % (rc, intops.lib().intgemm_last_error().decode()))
        self._w = w

    def load_f32(self, w):
        """Upload fp32 masters and let the DEVICE derive both ternary layouts.

        The host path (set_weights) fills the codes but leaves the fp32 master buffer unallocated
        in content; il_apply would then repack codes from that uninitialised memory and destroy the
        weights. Training must go through this method."""
        w = np.ascontiguousarray(w, dtype=np.float32)
        if w.shape != (self.N, self.K):
            raise ValueError("expected weights %r, got %r" % ((self.N, self.K), w.shape))
        rc = intops.lib().il_load_f32(self._h, intops._ptr(w))
        if rc:
            raise RuntimeError("il_load_f32 rc=%d: %s"
                               % (rc, intops.lib().intgemm_last_error().decode()))
        self._w = w

    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        M = x.shape[0]
        if self.max_tokens < M:
            raise ValueError("batch %d exceeds handle capacity %d" % (M, self.max_tokens))
        xq, sx = quantize_acts(x)
        # copy=False leaves the result in the handle's pinned buffer: the second copy measured
        # 8.3 ms for a 16 MB logits matrix, i.e. most of the step. The view is valid until the
        # next call on this handle.
        rc = intops.lib().il_forward(self._h, intops._ptr(intops._i8(xq)),
                                     intops._ptr(intops._f32(sx)), M, None)
        if rc:
            raise RuntimeError("il_forward rc=%d: %s"
                               % (rc, intops.lib().intgemm_last_error().decode()))
        self._xq, self._sx = xq, sx
        return self.view(0, (M, self.N))

    def backward(self, dy, s_o, s_a):
        """dy (M, N) float -> (dx (M, K), dw (N, K)). Requires a forward first.

        s_o is the per-tensor scale of the quantised dOut used for dW; s_a the same for the
        activations. dX uses its own per-token scales internally.
        """
        if not hasattr(self, "_xq"):
            raise RuntimeError("call forward() before backward()")
        dy = np.asarray(dy, dtype=np.float32)
        M = dy.shape[0]
        do_q, s_do = quantize_acts(dy)             # per-token scales for dX (gamma folded by caller)
        rc = intops.lib().il_backward(self._h, intops._ptr(intops._i8(do_q)),
                                      intops._ptr(intops._f32(s_do)), float(s_o), float(s_a),
                                      M, None, None)
        if rc:
            raise RuntimeError("il_backward rc=%d: %s"
                               % (rc, intops.lib().intgemm_last_error().decode()))
        return self.view(1, (M, self.K)), self.view(2, (self.N, self.K))

    def backward_f32(self, dy, fold_gamma=True):
        """Backward from a float dOut, quantised on the device. Removes the host-side quantiser that
        measured 37.7 ms of a 40.6 ms backward pass."""
        if not hasattr(self, "_xq"):
            raise RuntimeError("call forward() before backward()")
        dy = np.ascontiguousarray(dy, dtype=np.float32)
        M = dy.shape[0]
        rc = intops.lib().il_backward_f32(self._h, intops._ptr(dy), M, 1 if fold_gamma else 0)
        if rc:
            raise RuntimeError("il_backward_f32 rc=%d: %s"
                               % (rc, intops.lib().intgemm_last_error().decode()))
        return self.view(1, (M, self.K)), self.view(2, (self.N, self.K))

    def view(self, which, shape):
        """Zero-copy numpy view over a pinned staging buffer (0 out, 1 dX, 2 dW)."""
        addr = intops.lib().il_buf(self._h, which)
        if not addr:
            raise RuntimeError("il_buf returned a null pointer")
        flat = np.ctypeslib.as_array((ctypes.c_float * int(np.prod(shape))).from_address(addr))
        return flat.reshape(shape)

    def close(self):
        if getattr(self, "_h", None):
            intops.lib().il_free(self._h)
            self._h = None

    def __del__(self):
        self.close()
