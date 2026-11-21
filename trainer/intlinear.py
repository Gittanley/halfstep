"""trainer/intlinear.py -- an integer linear layer that stands in for nn.Linear.

This is the seam the whole project exists for: a forward pass whose arithmetic is dp4a on int8
against 2-bit ternary codes, with no floating point inside the reduction. The float32 only
appears at the edges, where per-token and per-channel scales are applied.

What is exact and what is not, stated plainly:
  * Given the same quantised inputs and codes, the integer result is EXACT - it equals a numpy
    int32 replay bit for bit (tests/test_intops.py asserts this for the raw kernels).
  * The float model and the integer layer differ, because quantisation is lossy. The size of
    that difference is measured per shape in tests/test_intlinear.py, not assumed.

Nothing here trains yet. This is the forward seam; the backward GEMMs (dW, dX) are already
bit-exact behind the same library and get wired in next.
"""
import numpy as np

from trainer import intops
from trainer.q158 import pack_codes, quantize_ternary
from trainer.quant import quantize_acts


class IntLinear:
    """y = x @ w.T, computed as int8 x ternary with per-token and per-channel scales."""

    def __init__(self, weight):
        """weight is (out_features, in_features) float32, the same layout as nn.Linear."""
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError("expected 2-D weight, got %r" % (w.shape,))
        self.q, self.gamma = quantize_ternary(w)
        self.codes = pack_codes(self.q)          # (N, K/4) uint8
        self.in_features = w.shape[1]
        self.out_features = w.shape[0]

    def forward(self, x):
        """x (M, K) float32 -> (M, N) float32."""
        x = np.asarray(x, dtype=np.float32)
        if x.shape[1] != self.in_features:
            raise ValueError("expected %d input features, got %d"
                             % (self.in_features, x.shape[1]))
        xi, s_x = quantize_acts(x)               # int8 + per-token scale
        return intops.forward(xi, self.codes, s_x, self.gamma)

    @property
    def bits(self):
        """Storage of the weights on this path: 2 bits per parameter, plus one float per row."""
        return self.codes.size * 8, self.gamma.nbytes, self.q.size

    def __call__(self, x):
        return self.forward(x)
