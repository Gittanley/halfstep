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


def test_static_cache_matches_the_uncached_forward():
    """The fixed-buffer path exists for CUDA graphs; it must still compute the same logits.

    It takes one position per call by design, so feed an 8-token prompt one token at a time and compare
    each step with the uncached forward at the same length.
    """
    torch.manual_seed(2)
    model = TinyLM(get("micro").model).eval()
    idx = torch.randint(0, 8192, (2, 8))
    cache = model.new_cache(batch=2)
    with torch.no_grad():
        for t in range(idx.shape[1]):
            step = model.forward_cached_static(idx[:, t : t + 1], cache, t)
            full = model(idx[:, : t + 1])[:, -1]
            assert torch.allclose(full, step[:, -1], atol=1e-5), f"position {t}"


def test_grouped_query_attention_shares_kv_heads_and_keeps_the_cached_path():
    """n_kv < heads: fewer k/v projections, same shapes downstream, and the cache still agrees.

    GQA does not reduce attention's arithmetic (every query head still multiplies its own k/v), so
    the measured step time was unchanged at n_kv 4/2/1 -- it is a parameter lever, and this test
    only protects the wiring: parameter count, shape, and cache agreement.
    """
    import dataclasses

    import torch

    from trainer.configs import get
    from trainer.model import TinyLM

    base = get("micro").model
    mha = TinyLM(base)
    gqa = TinyLM(dataclasses.replace(base, n_kv=max(1, base.heads // 2)))
    assert sum(p.numel() for p in gqa.parameters()) < sum(p.numel() for p in mha.parameters())
    assert gqa.blocks[0].n_kv == max(1, base.heads // 2)

    x = torch.randint(0, base.vocab, (2, 3))
    full = gqa(x)
    assert full.shape == (2, 3, base.vocab) and torch.isfinite(full).all()

    first, past = gqa.forward_cached(x[:, :1], None, 0)
    assert first.shape == (2, 1, base.vocab)
    second, _ = gqa.forward_cached(x[:, 1:2], past, 1)
    assert torch.allclose(first[:, 0], full[:, 0], atol=1e-5)
    assert torch.allclose(second[:, 0], full[:, 1], atol=1e-5)
