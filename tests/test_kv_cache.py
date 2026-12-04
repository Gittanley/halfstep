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


def test_the_graph_step_matches_the_static_step():
    # A captured graph that changes the numbers is the same failure as a cache that does: pin equality
    # against `forward_cached_static`, which is the path the exporter and every bench already trust.
    torch.manual_seed(0)
    model = TinyLM(get("tiny").model).eval()
    ids = torch.randint(0, get("tiny").model.vocab, (2, 1))
    ctx = model.cfg.ctx
    a = model.new_cache(2)
    b = model.new_cache(2)
    with torch.no_grad():
        for p in range(6):
            want = model.forward_cached_static(ids, a, p)
            got = model.forward_cached_graph(ids, b, torch.tensor([p]))
            assert torch.allclose(got, want, atol=1e-5), f"step {p} diverged"
        assert ctx > 6


def test_the_chunk_step_matches_the_single_steps():
    """A T-token verify pass must equal T single-token passes, or speculative decoding changes the text."""
    torch.manual_seed(0)
    model = TinyLM(get("micro").model).eval()
    idx = torch.randint(0, 8192, (1, 6))
    draft = torch.randint(0, 8192, (1, 4))
    with torch.no_grad():
        one = model.new_cache(1)
        for p in range(idx.shape[1]):
            logits = model.forward_cached_static(idx[:, p : p + 1], one, p)
        step = torch.stack(
            [model.forward_cached_static(draft[:, i : i + 1], one, idx.shape[1] + i)[0, -1] for i in range(4)]
        )
        two = model.new_cache(1)
        for p in range(idx.shape[1]):
            model.forward_cached_static(idx[:, p : p + 1], two, p)
        chunk = model.forward_cached_chunk(draft, two, idx.shape[1])[0]
    assert torch.allclose(step, chunk, atol=1e-5)
    assert logits.shape[0] == 1


def test_static_cache_carries_the_alibi_distance_term():
    """The bug this pins (2026-12-02): both static paths passed a bare causal mask, so an alibi model
    lost its per-head distance bias in generation. Every rung in trainer/configs.py uses `table`, so no
    test reached it, and the compression lane's exact coder read 5.30 bpc where the windowed path read
    1.19 -- a cache that is numerically worse than no cache, which is the whole point of this file.
    """
    from trainer.model import ModelCfg

    torch.manual_seed(3)
    cfg = ModelCfg(vocab=32, ctx=16, d=32, layers=2, heads=2, ffn=32, norm="rms", pos_enc="alibi")
    model = TinyLM(cfg).eval()
    idx = torch.randint(0, 32, (1, 8))
    with torch.no_grad():
        one = model.new_cache(batch=1, ctx=cfg.ctx)
        for t in range(idx.shape[1]):
            step = model.forward_cached_static(idx[:, t : t + 1], one, t)
            assert torch.allclose(model(idx[:, : t + 1])[:, -1], step[:, -1], atol=1e-5), f"position {t}"
        two = model.new_cache(batch=1, ctx=cfg.ctx)
        model.forward_cached_chunk(idx[:, :4], two, 0)
        chunk = model.forward_cached_chunk(idx[:, 4:], two, 4)
        assert torch.allclose(model(idx)[:, 4:], chunk, atol=1e-5)
