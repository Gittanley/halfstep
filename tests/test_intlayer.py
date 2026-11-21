"""Does the integer backward point the same way as autograd, and does a step train?

Four checks, each of which can fail independently:

1. integer dW vs autograd dW on the same quantised weights: cosine similarity, not bit equality,
   because the integer path quantises the operands.
2. integer dX vs autograd dX: same comparison, and it is the harder one because gamma is folded.
3. one STE step must lower the loss of the layer it was taken on.
4. an integer-trained layer must actually fit a target: the loss has to fall by a large factor,
   not just drift.
"""
import warnings

import numpy as np
import pytest
import torch

from trainer.intlayer import IntLinear

N, K, M = 96, 64, 128


def _dense_ternary(N, K, seed):
    """Weights the canonical quantiser reproduces exactly: q in {-1,+1}, no zeros.

    The gradient-direction tests must use these. With a random Gaussian weight the check would
    fail at about 0.89 cosine not because the integer backward is wrong but because
    ternarisation of an untrained matrix is destructive (measured 0.51 relative L2 in
    tests/test_intlinear.py). Mixing the two questions would make a wiring test look like a
    quantisation result.
    """
    rng = np.random.default_rng(seed)
    q = rng.choice(np.array([-1, 1], np.int8), size=(N, K))
    gamma = (rng.random(N).astype(np.float32) + 0.5) / np.float32(np.sqrt(K))
    return gamma[:, None] * q


def _target_and_data(seed=0):
    rng = np.random.default_rng(seed)
    w_true = rng.normal(0.0, 1.0 / np.sqrt(K), (N, K)).astype(np.float32)
    x = rng.normal(0.0, 1.0, (M, K)).astype(np.float32)
    return w_true, x, x @ w_true.T


def _cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_integer_dw_points_like_autograd():
    rng = np.random.default_rng(1)
    w = _dense_ternary(N, K, seed=11)
    x = rng.normal(size=(M, K)).astype(np.float32)
    dy = rng.normal(size=(M, N)).astype(np.float32)

    lin = IntLinear(w)
    lin.forward(x)
    lin.backward(dy)
    dw_int = lin._dw

    wt = torch.from_numpy(w).requires_grad_(True)
    xt = torch.from_numpy(x)
    y = xt @ wt.T
    y.backward(torch.from_numpy(dy))
    dw_ref = wt.grad.numpy()

    assert _cos(dw_int, dw_ref) > 0.9, _cos(dw_int, dw_ref)


def test_integer_dx_points_like_autograd():
    rng = np.random.default_rng(2)
    w = _dense_ternary(N, K, seed=12)
    x = rng.normal(size=(M, K)).astype(np.float32)
    dy = rng.normal(size=(M, N)).astype(np.float32)

    lin = IntLinear(w)
    lin.forward(x)
    dx_int = lin.backward(dy)

    wt = torch.from_numpy(w)
    xt = torch.from_numpy(x).requires_grad_(True)
    y = xt @ wt.T
    y.backward(torch.from_numpy(dy))
    dx_ref = xt.grad.numpy()

    assert _cos(dx_int, dx_ref) > 0.9, _cos(dx_int, dx_ref)


def test_float_wgrad_is_more_accurate_than_integer_wgrad():
    """The hybrid split exists so the optimiser consumes a high-precision gradient. Measured on
    identical weights and inputs, the float dW matches autograd almost exactly while the integer
    dW is limited by its per-tensor quantisation."""
    rng = np.random.default_rng(21)
    w = _dense_ternary(N, K, seed=21)
    x = rng.normal(size=(M, K)).astype(np.float32)
    dy = rng.normal(size=(M, N)).astype(np.float32)

    wt = torch.from_numpy(w).requires_grad_(True)
    (torch.from_numpy(x) @ wt.T).backward(torch.from_numpy(dy))
    ref = wt.grad.numpy()

    scores = {}
    for mode in ("float", "int"):
        lin = IntLinear(w, dw_mode=mode)
        lin.forward(x)
        lin.backward(dy)
        scores[mode] = _cos(lin._dw, ref)
    assert scores["float"] > 0.99, scores
    assert scores["int"] > 0.9, scores
    assert scores["float"] > scores["int"], scores


def test_one_integer_step_lowers_the_loss():
    w_true, x, y = _target_and_data()
    rng = np.random.default_rng(3)
    lin = IntLinear(rng.normal(0.0, 1.0 / np.sqrt(K), (N, K)).astype(np.float32))

    def loss():
        return float(((lin.forward(x) - y) ** 2).mean())

    before = loss()
    pred = lin.forward(x)
    lin.backward(2.0 * (pred - y) / pred.size)
    lin.step(lr=0.5)
    after = loss()
    assert after < before, "STE step raised the loss: %.4f -> %.4f" % (before, after)


def test_the_two_wgrad_modes_have_different_step_size_bands():
    """Measured, and it is the reason both modes exist rather than one being obviously better:
    integer wgrad peaks at lr 0.5 (6.1x loss reduction) and degrades above it, diverging at 4.0.
    Float wgrad improves monotonically to 4.0 (6.4x). An integer gradient carries per-tensor
    quantisation noise that big steps amplify; a float gradient does not."""
    w_true, x, y = _target_and_data(seed=5)

    def run(lr, mode):
        rng = np.random.default_rng(6)
        lin = IntLinear(rng.normal(0.0, 1.0 / np.sqrt(K), (N, K)).astype(np.float32),
                        dw_mode=mode)
        for _ in range(40):
            pred = lin.forward(x)
            lin.backward(2.0 * (pred - y) / pred.size)
            lin.step(lr=lr)
        return float(((lin.forward(x) - y) ** 2).mean())

    assert run(0.5, "int") < run(2.0, "int"), "integer wgrad should degrade with a larger step"
    assert run(4.0, "float") < run(1.0, "float"), "float wgrad should keep improving"
    with pytest.raises(FloatingPointError), warnings.catch_warnings():
        warnings.simplefilter("ignore")          # the divide-by-inf noise before the raise
        run(4.0, "int")


@pytest.mark.parametrize("mode,lr", [("float", 2.0), ("int", 0.5)])
def test_integer_training_fits_a_target(mode, lr):
    """Forty rounds of integer SGD on the same batch, so this measures the optimiser and the
    quantisation, not generalisation. Each mode is run at its own best step size, because
    comparing them at one shared lr would measure tuning rather than precision."""
    w_true, x, y = _target_and_data(seed=5)
    rng = np.random.default_rng(6)
    lin = IntLinear(rng.normal(0.0, 1.0 / np.sqrt(K), (N, K)).astype(np.float32), dw_mode=mode)

    def loss():
        return float(((lin.forward(x) - y) ** 2).mean())

    first = loss()
    for _ in range(40):
        pred = lin.forward(x)
        lin.backward(2.0 * (pred - y) / pred.size)
        lin.step(lr=lr)
    last = loss()
    assert last < first / 5.0, "loss only fell %.1fx: %.5f -> %.5f" % (first / last, first, last)
    # and the ternary structure has to be present, not degenerate to all-zeros
    assert 0.0 <= lin.ternary_fraction < 1.0


def test_codes_and_scales_refresh_after_each_step():
    w_true, x, y = _target_and_data(seed=7)
    rng = np.random.default_rng(8)
    lin = IntLinear(rng.normal(0.0, 1.0 / np.sqrt(K), (N, K)).astype(np.float32))
    codes_before = lin.codes.copy()

    pred = lin.forward(x)
    lin.backward(2.0 * (pred - y) / pred.size)
    lin.step(lr=1.0)
    assert not np.array_equal(codes_before, lin.codes), "codes did not change; refresh() skipped"
    # dX codes must remain the transpose of the SAME quantisation as the forward
    assert np.array_equal(lin.codes_t, __import__("trainer.q158", fromlist=["x"]).pack_codes(lin.q.T))


def test_float32_latent_stays_finite_through_many_steps():
    w_true, x, y = _target_and_data(seed=9)
    rng = np.random.default_rng(10)
    lin = IntLinear(rng.normal(0.0, 1.0 / np.sqrt(K), (N, K)).astype(np.float32))
    for _ in range(30):
        pred = lin.forward(x)
        lin.backward(2.0 * (pred - y) / pred.size)
        lin.step(lr=1.0, decay=0.0)
    assert np.isfinite(lin.w).all()
    assert np.isfinite(lin.gamma).all()
