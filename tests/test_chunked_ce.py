"""Chunked cross entropy must be the same function, and the same gradient, as the flat one."""

import pytest
import torch
import torch.nn.functional as F

from trainer.loss import chunked_ce


def _setup(n=64, d=32, v=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64) * 0.5
    w = torch.randn(v, d, generator=g, dtype=torch.float64) * 0.1
    t = torch.randint(0, v, (n,), generator=g)
    return x, w, t


def test_loss_matches_flat_cross_entropy_for_every_chunk_that_does_not_divide_the_vocab():
    x, w, t = _setup()
    want = F.cross_entropy(x @ w.T, t)
    for chunk in (1, 7, 64, 512, 1024):
        got = chunked_ce(x, w, t, chunk)
        assert torch.allclose(got, want, atol=1e-10), (chunk, got.item(), want.item())


def test_gradients_match_autograd_of_the_flat_loss():
    x, w, t = _setup()
    x1, w1 = x.clone().requires_grad_(), w.clone().requires_grad_()
    F.cross_entropy(x1 @ w1.T, t).backward()
    x2, w2 = x.clone().requires_grad_(), w.clone().requires_grad_()
    chunked_ce(x2, w2, t, 37).backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-10)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-10)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="peak memory is a CUDA allocator fact")
def test_peak_memory_is_set_by_the_chunk_not_by_the_vocabulary():
    n, d, v = 1024, 512, 32768
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, d, generator=g).cuda() * 0.5
    w = torch.randn(v, d, generator=g).cuda() * 0.1
    t = torch.randint(0, v, (n,), generator=g).cuda()
    x = x.clone().requires_grad_()
    w = w.clone().requires_grad_()
    torch.cuda.reset_peak_memory_stats()
    F.cross_entropy(x @ w.T, t).backward()
    flat = torch.cuda.max_memory_allocated()
    x = x.detach().clone().requires_grad_()
    w = w.detach().clone().requires_grad_()
    torch.cuda.reset_peak_memory_stats()
    chunked_ce(x, w, t, 256).backward()
    part = torch.cuda.max_memory_allocated()
    # the flat path needs the 134 MB logit tensor plus its softmax; the chunked one peaks near 40 MB
    assert part < flat / 3, (part / 2**20, flat / 2**20)
    torch.cuda.empty_cache()
