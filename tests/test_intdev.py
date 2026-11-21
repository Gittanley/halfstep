"""Tests for the device-resident integer layer (inttrain.cu / intdev.py).

The point of this layer is measured overhead, not new arithmetic: it must produce the same numbers as
the verified per-call path while removing the per-call cudaMalloc and the double copy of the logits.
"""
import numpy as np
import pytest

from trainer import intops
from trainer.intdev import DeviceLayer
from trainer.q158 import pack_codes, quantize_ternary
from trainer.quant import quantize_acts

N, K, M = 512, 64, 64


def make(N=N, K=K, M=M, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.3, (N, K)).astype(np.float32)
    layer = DeviceLayer(N, K, M)
    layer.set_weights(w)
    x = rng.normal(size=(M, K)).astype(np.float32)
    return layer, w, x


def test_forward_is_bit_exact_against_the_per_call_path():
    layer, w, x = make()
    got = layer.forward(x)
    q, gamma = quantize_ternary(w)
    xq, sx = quantize_acts(x)
    ref = intops.forward(xq, pack_codes(q), sx, gamma)
    assert np.array_equal(got, ref), "handle path changed the arithmetic"


def test_the_result_is_a_view_of_the_handle_buffer_not_a_copy():
    layer, _, x = make()
    first = layer.forward(x)
    addr = first.__array_interface__["data"][0]
    again = layer.forward(x)
    assert again.__array_interface__["data"][0] == addr, "each call should reuse the same buffer"


def test_backward_returns_finite_gradients_of_the_right_shape():
    layer, _, x = make()
    layer.forward(x)
    dy = np.random.default_rng(1).normal(size=(M, N)).astype(np.float32)
    dx, dw = layer.backward_f32(dy)
    assert dx.shape == (M, K) and dw.shape == (N, K)
    assert np.isfinite(dx).all() and np.isfinite(dw).all()
    assert np.abs(dx).max() > 0 and np.abs(dw).max() > 0


def test_set_weights_actually_reaches_the_device():
    layer, w, x = make()
    before = layer.forward(x).copy()
    layer.set_weights(-w)
    after = layer.forward(x)
    assert not np.allclose(before, after), "weights were cached on the host and never uploaded"


def test_a_batch_larger_than_capacity_is_refused():
    layer, _, _ = make(M=M)
    with pytest.raises(ValueError, match="exceeds handle capacity"):
        layer.forward(np.zeros((M + 1, K), dtype=np.float32))


def test_forward_before_weights_are_set_is_refused():
    """A handle with no weights must fail loudly. cudaMalloc does not guarantee zeros, so an
    unweighted forward reads uninitialised codes - it has to raise, not produce a plausible array."""
    layer = DeviceLayer(N, K, M)
    with pytest.raises(RuntimeError, match="il_forward rc=7"):
        layer.forward(np.random.default_rng(0).normal(size=(M, K)).astype(np.float32))
    layer.close()
