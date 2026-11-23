"""How much does the integer path cost in accuracy, and what does it buy in bytes?

Two error sources are separable and this file measures them separately, because conflating them
gives a misleading number:

1. Weight ternarisation. With weights as they come out of RANDOM initialisation, forcing them to
   total ternary is destructive - measured ~0.51 relative L2 below. That is not a wiring bug, it
   is why BitNet trains with a straight-through estimator instead of quantising a float model
   after the fact. The test records the band so nobody "fixes" the wiring to hide it.
2. Activation int8 quantisation, which is what an already-ternary model pays on the forward pass.
   Measured below with exactly representable weights, so only this term is left.
"""
import numpy as np
import pytest
import torch

from trainer.intlinear import IntLinear
from trainer.q158 import quantize_ternary

SHAPES = [(512, 2048, 512), (512, 512, 1536), (37, 515, 388)]


def _ternary_weights(N, K, seed=0):
    """A weight matrix the canonical quantiser reproduces EXACTLY.

    "Exactly" requires DENSE ternary, q in {-1,+1} with no zeros. The canonical quantiser derives
    gamma as mean|w| per row, so a row containing zeros has mean|w| = gamma * (fraction nonzero)
    and comes back rescaled. That is measured in the test below; it is the reason a sparse
    ternary export has to carry the trained scale instead of recomputing it.
    """
    rng = np.random.default_rng(seed)
    q = rng.choice(np.array([-1, 1], np.int8), size=(N, K))
    gamma = (rng.random(N).astype(np.float32) + 0.5) / np.float32(np.sqrt(K))
    return gamma[:, None] * q, q, gamma


@pytest.mark.parametrize("M,N,K", SHAPES)
def test_activation_quantisation_error_only(M, N, K):
    """With weights that ternary represents exactly, the remaining error is int8 activations."""
    w, _, _ = _ternary_weights(N, K, seed=1)
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 1.0, (M, K)).astype(np.float32)

    got = IntLinear(w)(x)
    ref = x @ w.T
    rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    assert rel < 0.02, "activation-only relative L2 %.4f for %r" % (rel, (M, N, K))
    agree = float((np.sign(got) == np.sign(ref)).mean())
    assert agree > 0.99, "sign agreement %.3f" % agree


def test_ternary_quantisation_of_untrained_weights_is_destructive():
    """Records the measured fact that decides the training method: quantise-after-training does
    not work. A random Gaussian weight matrix loses about half its L2 norm to ternarisation."""
    rng = np.random.default_rng(0)
    N, K, M = 2048, 512, 256
    w = rng.normal(0.0, 1.0 / np.sqrt(K), (N, K)).astype(np.float32)
    x = rng.normal(0.0, 1.0, (M, K)).astype(np.float32)

    rel = float(np.linalg.norm(IntLinear(w)(x) - x @ w.T) / np.linalg.norm(x @ w.T))
    assert 0.2 < rel < 0.9, "unexpected ternarisation error %.3f" % rel

    # and the cause is visible per element, not only in the product
    q, gamma = quantize_ternary(w)
    recon_err = float(np.linalg.norm(gamma[:, None] * q - w) / np.linalg.norm(w))
    assert recon_err > 0.2, recon_err


def test_a_perfect_ternary_row_keeps_its_scale():
    """gamma = mean|w| counts zeros, so an already-ternary row used to come back deflated by its
    zero fraction and its codes then clipped: re-exporting a shipped artifact moved the loss by 0.65
    nats. A row whose nonzero magnitudes all equal its max is a ternary row already and keeps it."""
    rng = np.random.default_rng(4)
    N, K = 64, 256
    q = rng.integers(-1, 2, (N, K)).astype(np.int8)
    assert 0.05 < float((q == 0).mean()) < 0.5
    gamma = np.full(N, 0.03, np.float32)
    w = gamma[:, None] * q

    q2, gamma2 = quantize_ternary(w)
    assert np.array_equal(q, q2)
    assert gamma2 == pytest.approx(gamma, rel=1e-5)


def test_zeros_still_deflate_a_row_that_is_not_ternary():
    """The guard is "all nonzero magnitudes equal the max", not "the row has zeros", so an ordinary
    weight row still gets the trained mean-abs scale."""
    w = np.array([[1.0, 0.3, 0.0]] * 2, np.float32)
    q, gamma = quantize_ternary(w)
    assert gamma == pytest.approx([1.3 / 3] * 2, rel=1e-5)
    assert q[0].tolist() == [1, 1, 0]


def test_integer_forward_is_deterministic_bit_for_bit():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(64, 128)).astype(np.float32)
    x = rng.normal(size=(16, 128)).astype(np.float32)
    lin = IntLinear(w)
    assert np.array_equal(lin(x), lin(x))


def test_weight_storage_is_two_bits_per_parameter():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(256, 512)).astype(np.float32)
    lin = IntLinear(w)
    code_bits, gamma_bytes, n_params = lin.bits
    assert n_params == 256 * 512
    assert code_bits == n_params * 2                     # 2 bits per weight, exactly
    assert gamma_bytes == 256 * 4                        # one float32 scale per row
    assert code_bits / (n_params * 32) == pytest.approx(1 / 16)


def test_mismatched_input_width_is_refused():
    rng = np.random.default_rng(3)
    lin = IntLinear(rng.normal(size=(8, 16)).astype(np.float32))
    with pytest.raises(ValueError):
        lin(np.zeros((4, 15), np.float32))


def test_torch_and_integer_agree_on_exactly_representable_weights():
    torch.manual_seed(0)
    N, K, M = 2048, 512, 256
    w, _, _ = _ternary_weights(N, K, seed=7)
    x = torch.randn(M, K)
    ref = (x @ torch.from_numpy(w).T).numpy()
    got = IntLinear(w)(x.numpy())
    rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    print("\nactivation-only relative L2: %.4f" % rel)
    assert rel < 0.02
