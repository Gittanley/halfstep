"""trainer/intlayer.py -- a linear layer trained end to end with integer GEMMs.

Forward and both backward GEMMs run through the same dp4a library that the standalone programs
verify. The float32 parameters are a LATENT copy: they are quantised to ternary codes before every
use, and updated by the straight-through estimator (STE) - the gradient is taken with respect to
the quantised weights and applied to the latent ones.

Why STE rather than quantise-after-training: ternarising an untrained Gaussian weight loses 0.51 of
its relative L2 norm (measured, tests/test_intlinear.py). There is no post-hoc route.

Scale handling follows I4: the forward applies gamma per output channel, but dX reduces over the
output channels, so the scale would vary along the reduction axis. It is therefore folded into dOut
before quantisation, which is what the I4 measurement priced at 0.47% relative L2.

THE HYBRID SPLIT (settled design, plan line 107): dgrad = W_q^T . dy_q is integer, because W is
ternary and int32 accumulation over it is exact. wgrad = x^T . dy runs on the FLOAT pipe, because
the latent weights must learn at high precision and an int8 wgrad quantises the very quantity the
optimiser consumes. Both are available here so the difference is measurable rather than asserted:
dw_mode="float" is the design, dw_mode="int" is the cheaper alternative that has to earn its place.
"""
import numpy as np

from trainer import intops
from trainer.q158 import pack_codes, quantize_ternary
from trainer.quant import assert_dw_accum_safe, quantize_acts, quantize_tensor


class IntLinear:
    """y = x @ w.T with integer forward, integer dX and integer dW."""

    def __init__(self, weight, dw_mode="float"):
        if dw_mode not in ("float", "int"):
            raise ValueError("dw_mode must be 'float' or 'int', got %r" % (dw_mode,))
        self.dw_mode = dw_mode
        self.w = np.array(weight, dtype=np.float32, copy=True)   # latent, N x K
        if self.w.ndim != 2:
            raise ValueError("expected 2-D weight, got %r" % (self.w.shape,))
        self.refresh()

    # ------------------------------------------------------------------ quantisation
    def refresh(self):
        """Re-derive ternary codes and the forward gamma from the latent weights."""
        if not np.isfinite(self.w).all():
            raise FloatingPointError(
                "latent weights are not finite: the step diverged. Reduce the learning rate; "
                "quantising NaN silently produces garbage codes, so this refuses instead.")
        self.q, self.gamma = quantize_ternary(self.w)
        self.codes = pack_codes(self.q)                  # (N, K/4) for the forward
        self.codes_t = pack_codes(self.q.T)              # (K, N/4) for dX: same quantisation
        self.in_features = self.w.shape[1]
        self.out_features = self.w.shape[0]

    @property
    def ternary_fraction(self):
        return float((self.q == 0).mean())

    # ------------------------------------------------------------------ forward / backward
    def forward(self, x):
        x = np.asarray(x, dtype=np.float32)
        self._x_float = x                                # the float pipe's operand for dW
        self._xq, self._sx = quantize_acts(x)
        return intops.forward(self._xq, self.codes, self._sx, self.gamma)

    def backward(self, dy):
        """dy (M, N) -> dx (M, K). Also stores dw (N, K) for step(). Requires forward() first."""
        if not hasattr(self, "_x_float"):
            raise RuntimeError("call forward() before backward(): dW needs the batch it saw")
        dy = np.asarray(dy, dtype=np.float32)

        # dX (integer, reduction over the output channels): gamma is folded into dOut because
        # the scale axis is the reduction axis, then activations are quantised per token.
        dout_folded = dy * self.gamma[None, :]
        do_q, s_o = quantize_acts(dout_folded)           # (M, N) int8, (M,)
        dx = intops.dx(do_q, self.codes_t, s_o)          # (M, K)

        # dW: the hybrid split. Float (the design) keeps the precision the optimiser consumes;
        # int (the cheap alternative) quantises both operands to int8 with per-tensor scales.
        if self.dw_mode == "float":
            # the true float activation, not the dequantised int8 one: re-quantising here would
            # put the activation error back into the gradient the optimiser consumes
            self._dw = dy.T @ self._x_float               # (N, K), no gamma folding: dW is wrt w
        else:
            T = self._xq.shape[0]
            assert_dw_accum_safe(T)
            do_flat, s_do = quantize_tensor(dout_folded)  # (M, N)
            a_flat, s_a = quantize_tensor(self._xq.astype(np.float32))
            self._dw = intops.dw(do_flat, a_flat, s_do, s_a)
        return dx

    def step(self, lr, decay=0.0):
        """STE update of the latent weights, then re-derive codes and scales."""
        if not hasattr(self, "_dw"):
            raise RuntimeError("call backward() before step(): there is no gradient to apply")
        with np.errstate(over="ignore", invalid="ignore"):
            self.w -= lr * self._dw
            if decay:
                self.w *= (1.0 - lr * decay)
        self.refresh()

    def __call__(self, x):
        return self.forward(x)
