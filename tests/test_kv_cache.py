"""Tests for cached generation (trainer/model.py `forward_cached`).

A cache that changes the numbers is worse than no cache: it silently generates different text at ten
times the speed. These pin equality against the uncached forward, which is the reference.
"""
import torch

from trainer.configs import get
from trainer.model import TinyLM


def test_cached_step_matches_the_uncached_forward():
    torch.manual_seed(0)
    model = TinyLM(get("micro").model).eval()
    idx = torch.randint(0, 8192, (2, 9))
    with torch.no_grad():
        full = model(idx)[:, -1]
        logits, past = model.forward_cached(idx, None, 0)
        assert torch.allclose(full, logits[:, -1], atol=1e-5)
        nxt = idx[:, -1:]
        logits2, _ = model.forward_cached(nxt, past, idx.shape[1])
        full2 = model(torch.cat([idx, nxt], dim=1))[:, -1]
    assert torch.allclose(full2, logits2[:, -1], atol=1e-5)


def test_cached_generation_reproduces_greedy_text():
    torch.manual_seed(1)
    model = TinyLM(get("micro").model).eval()
    idx = torch.randint(0, 8192, (1, 6))
    steps = 12
    with torch.no_grad():
        cached = idx.clone()
        logits, past = model.forward_cached(cached, None, 0)
        offset = cached.shape[1]
        for _ in range(steps):
            pick = logits[:, -1].argmax(dim=-1, keepdim=True)
            cached = torch.cat([cached, pick], dim=1)
            logits, past = model.forward_cached(pick, past, offset)
            offset += 1
        plain = idx.clone()
        for _ in range(steps):
            plain = torch.cat([plain, model(plain)[:, -1].argmax(dim=-1, keepdim=True)], dim=1)
    assert torch.equal(cached, plain), (cached.tolist(), plain.tolist())
