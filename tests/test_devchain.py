"""Tests for the device-resident chain (intchain.cu, devmlp.py).

These guard the three things that silently destroy a device training loop: codes that disagree
between the forward and dX layouts, a cross-entropy kernel with the wrong gradient, and an optimiser
that repacks from a buffer the host never filled.
"""
import numpy as np
import pytest

from trainer import intops
from trainer.devmlp import DeviceMLP
from trainer.intdev import DeviceLayer
from trainer.q158 import pack_codes, quantize_ternary


def read(ptr, shape, dtype=np.float32):
    out = np.zeros(shape, dtype=dtype)
    assert intops.lib().chn_copy_d2h(intops._ptr(out), ptr, out.nbytes) == 0
    return out


@pytest.mark.parametrize(("N", "K"), [(16, 8), (512, 64), (64, 512), (8192, 128)])
def test_device_ternary_pack_matches_q158_in_both_layouts(N, K):
    w = np.random.default_rng(N + K).normal(0, 0.2, (N, K)).astype(np.float32)
    layer = DeviceLayer(N, K, 8)
    assert intops.lib().il_load_f32(layer._h, intops._ptr(w)) == 0
    gamma = read(intops.lib().il_dev_ptr(layer._h, 7), (N,))
    # the reference uses the device's own gamma: summation order differs from numpy's by ~1e-7
    q = np.clip(np.rint(w / np.maximum(gamma, 1e-12)[:, None]), -1, 1).astype(np.int8)
    codes = read(intops.lib().il_dev_ptr(layer._h, 5), pack_codes(q).shape, np.uint8)
    codes_t = read(intops.lib().il_dev_ptr(layer._h, 6), pack_codes(q.T).shape, np.uint8)
    assert np.array_equal(codes, pack_codes(q)), "forward codes drifted"
    assert np.array_equal(codes_t, pack_codes(q.T)), "dX codes drifted from the forward codes"
    _, gamma_np = quantize_ternary(w)
    assert np.allclose(gamma, gamma_np, rtol=1e-5)
    layer.close()


def test_cross_entropy_kernel_matches_numpy():
    lib = intops.lib()
    M, V = 5, 300
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 2, (M, V)).astype(np.float32)
    targets = rng.integers(0, V, M).astype(np.int32)
    d_logits = lib.chn_scratch(logits.nbytes)
    d_t = lib.chn_scratch(targets.nbytes)
    d_loss = lib.chn_scratch(4)
    d_d = lib.chn_scratch(logits.nbytes)
    assert lib.chn_copy_h2d(d_logits, intops._ptr(logits), logits.nbytes) == 0
    assert lib.chn_copy_h2d(d_t, intops._ptr(targets), targets.nbytes) == 0
    assert lib.chn_zero(d_loss, 4) == 0
    assert lib.chn_ce(d_logits, d_t, M, V, d_loss, d_d) == 0
    loss = read(d_loss, (1,))[0]
    grad = read(d_d, (M, V))

    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    assert loss == pytest.approx(-np.log(p[np.arange(M), targets]).sum(), rel=1e-5)
    want = p.copy()
    want[np.arange(M), targets] -= 1.0
    assert np.abs(grad - want).max() < 1e-6, "dLogits is not softmax - onehot"
    for p_ in (d_logits, d_t, d_loss, d_d):
        lib.chn_free(p_)


def test_adamw_and_repack_actually_move_the_weights_and_the_codes():
    N, K = 64, 32
    rng = np.random.default_rng(3)
    w = rng.normal(0, 0.2, (N, K)).astype(np.float32)
    layer = DeviceLayer(N, K, 4)
    assert intops.lib().il_load_f32(layer._h, intops._ptr(w)) == 0
    before = read(intops.lib().il_dev_ptr(layer._h, 4), (N, K))
    before_codes = read(intops.lib().il_dev_ptr(layer._h, 5), (N, K // 4), np.uint8)
    grad = rng.normal(0, 1, (N, K)).astype(np.float32)
    assert intops.lib().chn_copy_h2d(intops.lib().il_dev_ptr(layer._h, 2), intops._ptr(grad),
                                     grad.nbytes) == 0
    assert intops.lib().il_apply(layer._h, 1e-2, 0.0, 0.9, 0.999, 1e-8, 1) == 0
    after = read(intops.lib().il_dev_ptr(layer._h, 4), (N, K))
    after_codes = read(intops.lib().il_dev_ptr(layer._h, 5), (N, K // 4), np.uint8)
    assert not np.allclose(before, after), "AdamW never touched the masters"
    assert not np.array_equal(before_codes, after_codes), "codes were not repacked"
    layer.close()


def test_device_mlp_trains_a_fixed_batch_down():
    """Gradient flow through the whole chain. A loop with a broken mask or a stale dW stalls at
    ln(vocab) and looks plausible, so the assertion is on the size of the drop, not on finiteness."""
    m = DeviceMLP(vocab=64, d=16, hidden=2, tokens=8, seed=0)
    rng = np.random.default_rng(1)
    x = rng.normal(size=(8, 16)).astype(np.float32)
    y = rng.integers(0, 64, 8)
    losses = [m.step(x, y, lr=1e-2, step=s) for s in range(1, 151)]
    assert losses[0] == pytest.approx(np.log(64), abs=0.1)
    # the MINIMUM, not the final value: with no warmup, clipping or decay this run reaches 0.236
    # then diverges to 1.383 by step 150 (7.40 by step 300). Ternary codes make the trajectory
    # discrete, so the final value is not a stable quantity - the earlier version of this test
    # passed only because a quantiser race happened to shift the path.
    assert min(losses) < 1.0, "device loop did not learn: min loss %.3f" % min(losses)
    assert np.isfinite(losses).all(), "non-finite loss somewhere in the run"
    m.close()


def test_reported_loss_is_the_cross_entropy_of_the_logits_the_model_produced():
    """An untrained head is not uniform, so the start loss is not ln(vocab). The checkable property
    is that the scalar the loop reports equals the CE of the logits actually on the device."""
    vocab, targets = 32, np.array([1, 2, 3, 4])
    m = DeviceMLP(vocab=vocab, d=8, hidden=1, tokens=4, seed=0)
    x = np.random.default_rng(0).normal(size=(4, 8)).astype(np.float32)
    loss = m.forward(x, targets)
    logits = read(intops.lib().il_dev_ptr(m.head._h, 0), (4, vocab))
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    assert loss == pytest.approx(-np.log(p[np.arange(4), targets]).mean(), rel=1e-5)
    m.close()
    m.close()                       # idempotent: a double free poisons the CUDA context
