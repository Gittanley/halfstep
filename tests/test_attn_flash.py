"""The hand-written fused attention forward must match torch's SDPA exactly enough to be trusted."""

import pytest
import torch
import torch.nn.functional as F

from trainer.attn_flash import attn_forward


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("shape", [(1, 1, 40), (1, 1, 512), (2, 2, 512), (8, 8, 512)])
def test_forward_matches_sdpa(shape):
    torch.manual_seed(0)
    q, k, v = (torch.randn(*shape, 64, device="cuda") for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out, lse = attn_forward(q, k, v)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-4)

    scores = (q @ k.transpose(-1, -2)) / 8.0
    mask = torch.triu(torch.ones(shape[2], shape[2], device="cuda", dtype=torch.bool), 1)
    scores = scores.masked_fill(mask, float("-inf"))
    want = torch.logsumexp(scores, dim=-1).reshape(-1, shape[2])
    assert torch.allclose(lse, want, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_autograd_wrapper_gives_sdpa_gradients():
    torch.manual_seed(0)
    from trainer.attn_flash import attn

    q, k, v = (torch.randn(2, 2, 128, 64, device="cuda", requires_grad=True) for _ in range(3))
    do = torch.randn(2, 2, 128, 64, device="cuda")
    got = torch.autograd.grad(attn(q, k, v), (q, k, v), do, retain_graph=True)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    want = torch.autograd.grad(y, (q, k, v), do)
    for a, b in zip(got, want, strict=True):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
