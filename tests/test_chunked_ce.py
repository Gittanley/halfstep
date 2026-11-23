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


def test_the_logit_tensor_is_never_saved_for_backward():
    """The memory claim is a property of the graph, not of an allocator reading that moves with whatever
    ran before it: no (tokens, vocab) tensor may be retained."""
    n, d, v = 32, 16, 4096
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, d, generator=g).requires_grad_()
    w = torch.randn(v, d, generator=g).requires_grad_()
    t = torch.randint(0, v, (n,), generator=g)
    seen = []
    pack = lambda th: (seen.append(tuple(th.shape)), th)[1]  # noqa: E731
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda th: th):
        chunked_ce(x, w, t, 256).backward()
    assert (n, v) not in seen, seen
    assert max(sh[1] if len(sh) > 1 else 0 for sh in seen) <= 256, seen

@pytest.mark.skipif(not torch.cuda.is_available(), reason="the int8 head needs the dp4a kernels")
def test_the_int8_chunked_head_matches_cross_entropy_and_its_gradient():
    """T9.2: same loss and gradient as F.cross_entropy, within the int8 code's own resolution."""
    from trainer.loss import chunked_ce8

    n, d, v = 512, 64, 256
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(n, d, generator=g, device="cuda")
    w = torch.randn(v, d, generator=g, device="cuda") * 0.05
    t = torch.randint(0, v, (n,), generator=g, device="cuda")
    x1, w1 = x.clone().requires_grad_(), w.clone().requires_grad_()
    ref = F.cross_entropy(x1 @ w1.T, t)
    ref.backward()
    x2, w2 = x.clone().requires_grad_(), w.clone().requires_grad_()
    got = chunked_ce8(x2, w2, t, 64)
    got.backward()
    assert torch.allclose(got.detach(), ref.detach(), rtol=2e-2), (got.item(), ref.item())
    assert torch.allclose(x2.grad, x1.grad, rtol=5e-2, atol=5e-4)
    assert torch.allclose(w2.grad, w1.grad, rtol=5e-2, atol=5e-4)
