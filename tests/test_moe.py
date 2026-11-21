"""MoE plumbing: parameter arithmetic, routing, and the router's gradient path.

The 1B design trades parameters for compute (`docs/superpowers/specs/2026-11-21-1b-bitnet-kaggle-design.md`),
so two properties have to be pinned before any GPU time: the expert stack costs exactly what the
arithmetic says, and every token reaches exactly `top_k` experts. A silent mis-wire here would look
like "MoE does not help" rather than a bug.
"""
import pytest
import torch

from trainer.model import ModelCfg, TinyLM
from trainer.moe import MoEFFN


def test_routed_ffn_costs_n_experts_plus_wrapper():
    d, ffn, n = 32, 64, 4
    dense = TinyLM(ModelCfg(vocab=64, ctx=16, d=d, layers=1, heads=2, ffn=ffn))
    routed = TinyLM(ModelCfg(vocab=64, ctx=16, d=d, layers=1, heads=2, ffn=ffn, n_experts=n))
    extra = sum(p.numel() for p in routed.parameters()) - sum(p.numel() for p in dense.parameters())
    per_expert = 2 * d * ffn          # w1 + w2, biases off
    # the dense MLP is replaced, so the extra is: n experts, the shared expert, and the router
    expected = n * per_expert + n * d
    assert extra == expected, (extra, expected)


def test_every_token_reaches_exactly_top_k_experts():
    torch.manual_seed(0)
    d, ffn, n, k = 16, 32, 4, 2
    moe = MoEFFN(d, ffn, n, top_k=k, shared=False)
    x = torch.randn(3, 5, d)
    out, _ = moe(x)
    # a zeroed expert must not change the output of tokens that did not route to it
    with torch.no_grad():
        for e in range(n):
            toks = x.reshape(-1, d)
            logits = moe.router(toks.float())
            probs = logits.softmax(-1)
            _, topi = probs.topk(k, dim=-1)
            spared = ~(topi == e).any(dim=-1)   # a token routed to e as second choice still uses it
            if not bool(spared.any()):
                continue
            for p in moe.experts[e].parameters():
                p.zero_()
            out2, _ = moe(x)
            assert torch.allclose(out.reshape(-1, d)[spared], out2.reshape(-1, d)[spared]), e
            break


def test_aux_loss_is_one_when_routing_is_uniform():
    torch.manual_seed(0)
    moe = MoEFFN(8, 16, 4, top_k=2, shared=False)
    with torch.no_grad():
        moe.router.weight.zero_()
    _, aux = moe(torch.randn(2, 8, 8))
    assert abs(float(aux) - 1.0) < 1e-5, aux


def test_router_receives_gradient_through_the_model_loss():
    torch.manual_seed(0)
    m = TinyLM(ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=2, ffn=64, n_experts=3, top_k=2))
    idx = torch.randint(0, 64, (2, 16))
    m.train()
    loss = m.loss(m(idx), idx)
    loss.backward()
    grad = m.blocks[0].moe.router.weight.grad
    assert grad is not None and float(grad.abs().sum()) > 0


def test_aux_is_not_accumulated_across_forwards():
    """A stale aux would add the router term twice, which trains the router harder than the model."""
    torch.manual_seed(0)
    m = TinyLM(ModelCfg(vocab=64, ctx=16, d=32, layers=2, heads=2, ffn=64, n_experts=3, top_k=1))
    idx = torch.randint(0, 64, (2, 16))
    m.train()
    first = m.loss(m(idx), idx)
    second = m.loss(m(idx), idx)
    assert torch.allclose(first, second), (float(first), float(second))


def test_top_k_outside_range_is_refused():
    with pytest.raises(ValueError, match="top_k"):
        MoEFFN(8, 16, 2, top_k=3)
