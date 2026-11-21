"""Correctness of the torch-side integer linear against the fp32 reference it replaces."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from trainer import q158
from trainer.inttorch import int8_t, int_linear, int_linear8, pack_t, quantize_acts_t, quantize_tensor_t, ternary_t

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_pack_matches_the_numpy_packer():
    rng = np.random.default_rng(0)
    q = rng.integers(-1, 2, size=(6, 8)).astype(np.int8)
    assert np.array_equal(pack_t(torch.from_numpy(q)).numpy(), q158.pack_codes(q))


def test_ternary_matches_the_numpy_quantiser():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((4, 8), dtype=np.float64).astype(np.float32)
    q_np, g_np = q158.quantize_ternary(w)
    q_t, g_t = ternary_t(torch.from_numpy(w))
    assert np.array_equal(q_t.numpy(), np.asarray(q_np, dtype=np.int8))
    np.testing.assert_allclose(g_t.numpy(), g_np, rtol=1e-6)


def test_activation_quantiser_round_trips_within_a_code():
    torch.manual_seed(0)
    x = torch.randn(16, 32)
    q, s = quantize_acts_t(x)
    err = (q.float() * s.reshape(-1, 1) - x)
    assert err.abs().max() <= (s.max() / 2 + 1e-6)


@cuda
@pytest.mark.parametrize("T,N,K", [(64, 128, 64), (128, 512, 512), (37, 96, 128)])
def test_forward_matches_the_quantised_activation_reference(T, N, K):
    # The shipped model quantises activations too (--qat acts), so the reference is the same
    # arithmetic with int8 activations, not the unquantised x.
    torch.manual_seed(0)
    x = torch.randn(T, K, device="cuda")
    w = torch.randn(N, K, device="cuda")
    codes, gamma = ternary_t(w)
    xq, sx = quantize_acts_t(x)
    ref = (xq.float() * sx.reshape(-1, 1)) @ (codes.float() * gamma.reshape(-1, 1)).t()
    got = int_linear(x, w)
    rel = (got - ref).abs().max() / ref.abs().max()
    assert rel < 1e-5, "relative error %.3e" % rel


@cuda
def test_activation_quantisation_is_the_only_gap_to_unquantised_x():
    torch.manual_seed(0)
    T, N, K = 512, 512, 512
    x = torch.randn(T, K, device="cuda")
    w = torch.randn(N, K, device="cuda")
    codes, gamma = ternary_t(w)
    ref = x @ (codes.float() * gamma.reshape(-1, 1)).t()
    rel = (int_linear(x, w) - ref).abs().max() / ref.abs().max()
    # int8 acts: one code is 1/127 of the token's max magnitude, so a few codes per dot product
    assert rel < 2e-2, "relative error %.3e" % rel


@cuda
def test_dx_matches_the_fp32_gradient():
    torch.manual_seed(0)
    T, N, K = 256, 512, 512
    x = torch.randn(T, K, device="cuda", requires_grad=True)
    w = torch.randn(N, K, device="cuda")
    codes, gamma = ternary_t(w)
    want = torch.autograd.grad(((x @ (codes.float() * gamma.reshape(-1, 1)).t()) ** 2).sum(), x)[0]
    got = torch.autograd.grad((int_linear(x, w) ** 2).sum(), x)[0]
    # the integer path quantises dOut to int8, so this is a quantisation-level agreement
    rel = (got - want).norm() / want.norm()
    assert rel < 5e-2, "relative error %.3e" % rel


@cuda
def test_dw_is_the_exact_fp32_matmul():
    torch.manual_seed(0)
    T, N, K = 128, 256, 128
    x = torch.randn(T, K, device="cuda")
    w = torch.randn(N, K, device="cuda", requires_grad=True)
    dy = torch.randn(T, N, device="cuda")
    int_linear(x, w).backward(dy)
    want = dy.t() @ x
    rel = (w.grad - want).abs().max() / want.abs().max()
    assert rel < 1e-6, "relative error %.3e" % rel


@cuda
def test_tensor_quantiser_writes_codes_with_one_scale():
    """The wgrad GEMM factors ONE scale out of a sum over tokens. Codes written with per-row scales
    and then multiplied back by the tensor maximum reweight every row by its own maximum; that
    cost +0.5 nats on wt2 before it was found."""
    torch.manual_seed(0)
    x = torch.randn(64, 512, device="cuda") * torch.linspace(1.0, 8.0, 64, device="cuda")[:, None]
    q, s = quantize_tensor_t(x)
    want = (x / s).round().clamp_(-127, 127)
    assert float((q.float() - want).abs().max()) == 0.0
    assert abs(s - float(x.abs().max()) / 127.0) < 1e-6


@cuda
def test_int8_forward_matches_the_quantised_fp32_matmul():
    torch.manual_seed(0)
    T, N, K = 96, 512, 128
    x = torch.randn(T, K, device="cuda")
    w = torch.randn(N, K, device="cuda")
    codes, gamma = int8_t(w)
    got = int_linear8(x, w)
    want = F.linear(x, codes.float() * gamma[:, None])
    rel = (got - want).abs().max() / want.abs().max()
    assert rel < 0.02, "relative error %.4f" % rel


@cuda
def test_int8_dx_matches_the_quantised_fp32_gradient():
    torch.manual_seed(0)
    T, N, K = 64, 256, 128
    x = torch.randn(T, K, device="cuda", requires_grad=True)
    w = torch.randn(N, K, device="cuda")
    dy = torch.randn(T, N, device="cuda")
    int_linear8(x, w).backward(dy)
    codes, gamma = int8_t(w)
    wt = (codes.float() * gamma[:, None])
    want = dy @ wt
    rel = (x.grad - want).abs().max() / want.abs().max()
    assert rel < 0.03, "relative error %.4f" % rel


@cuda
def test_integer_path_survives_gradient_checkpointing():
    """Packing builds autograd nodes if it runs with grad enabled, and then a checkpointed
    recompute saves a different number of tensors than the forward did (CheckpointError)."""
    from trainer.configs import get
    from trainer.loop import TrainCfg, train_step
    from trainer.model import TinyLM

    base = get("tiny").model
    cfg = type(base)(**{**base.__dict__, "checkpoint": True, "int_gemm": True, "int_dw": True})
    torch.manual_seed(0)
    m = TinyLM(cfg).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    ids = torch.randint(0, cfg.vocab, (2, 128), device="cuda")
    tc = TrainCfg(batch_size=2, seq_len=128, lr=1e-3, total_steps=10)
    out = train_step(m, opt, (ids, ids), tc, None)
    assert torch.isfinite(torch.tensor(out["loss"])).item()
