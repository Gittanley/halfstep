"""Does a stack of integer layers train on real tokens, and where does the gradient go?

The important tests here are the ones that catch a silently missing gradient path (a layer that is
never updated still produces a falling loss as long as something downstream learns) and the ones
that compare direction against the float reference on identical weights.
"""
import numpy as np
import pytest
import torch

from trainer.intmlp import AdamW, IntMLP, model_torch

VOCAB, D, B, T = 8192, 32, 4, 32


def _batch(seed=0):
    rng = np.random.default_rng(seed)
    toks = rng.integers(0, VOCAB, (B, T))
    return toks, np.roll(toks, -1, axis=1)


def _model(seed=0, n_hidden=2):
    return IntMLP(VOCAB, D, seed=seed, n_hidden=n_hidden)


def test_loss_falls_on_a_stacked_integer_model():
    toks, tgt = _batch(5)
    m = _model()
    opt = AdamW(m.params, lr=3e-3)
    first = None
    for i in range(40):
        loss = m.loss_and_grad(toks, tgt)
        if i == 0:
            first = loss
        opt.step()
        m.after_step()
    assert loss < first * 0.9, "loss only went %.3f -> %.3f" % (first, loss)


def test_every_parameter_receives_a_gradient():
    """A layer whose gradient never arrives still lets the loss fall, so this must be checked
    per parameter rather than inferred from the curve."""
    toks, tgt = _batch(1)
    m = _model()
    m.loss_and_grad(toks, tgt)
    for name, par in m.params.items():
        assert np.isfinite(par.grad).all(), name
        assert np.abs(par.grad).max() > 0.0, "no gradient reached %s" % name


def _make_exactly_ternary(m):
    """Give every layer a weight matrix the quantiser reproduces exactly (dense +/-1 times gamma).

    Without this the comparison measures the quantiser, not the gradient chain: a random Gaussian
    matrix loses about half its relative L2 to ternarisation, and the cosine against a float
    reference collapses to ~0.45 for that reason alone.
    """
    rng = np.random.default_rng(99)
    for lin in [*m.linears, m.out]:
        N, K = lin.w.shape
        q = rng.choice(np.array([-1, 1], np.int8), size=(N, K))
        gamma = (rng.random(N).astype(np.float32) + 0.5) / np.float32(np.sqrt(K))
        lin.w = (gamma[:, None] * q).astype(np.float32)
        lin.refresh()
    for key in list(m.params)[1:]:
        i = list(m.params).index(key) - 1
        lin = m.out if key == "out" else m.linears[i]
        m.params[key].array = lin.w              # re-alias the shared buffer


def test_embedding_gradient_points_like_torch():
    """Same weights in both models, so the comparison is the gradient chain, not the values."""
    toks, tgt = _batch(2)
    m = _model()
    _make_exactly_ternary(m)

    mt = model_torch(VOCAB, D, seed=0)
    mt[0].weight.data = torch.from_numpy(m.emb.array).clone()
    li = 0
    for mod in mt.modules():
        if isinstance(mod, torch.nn.Linear):
            src = m.out.w if li == len(m.linears) else m.linears[li].w
            mod.weight.data = torch.from_numpy(np.ascontiguousarray(src)).clone()
            mod.bias.data.zero_()
            li += 1
    assert li == len(m.linears) + 1

    m.loss_and_grad(toks, tgt)

    h = mt[0](torch.from_numpy(toks)).reshape(B * T, -1)
    for mod in mt[1:]:
        h = mod(h)
    logits = h.reshape(B, T, -1)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, VOCAB), torch.from_numpy(tgt).reshape(-1))
    mt.zero_grad()
    loss.backward()

    a = m.emb.grad.ravel().astype(np.float64)
    b = mt[0].weight.grad.numpy().ravel().astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 0.8, cos


def test_after_step_rebuilds_the_ternary_codes():
    toks, tgt = _batch(3)
    m = _model()
    opt = AdamW(m.params, lr=1e-2)
    before = m.linears[0].codes.copy()
    m.loss_and_grad(toks, tgt)
    opt.step()
    m.after_step()
    assert not np.array_equal(before, m.linears[0].codes)


def test_latent_buffers_are_shared_with_the_layers():
    """If Param copies instead of aliasing, AdamW updates a private array and the model silently
    stops learning while the loss still moves (because the output layer's copy is the one used)."""
    m = _model()
    assert m.params["l0"].array is m.linears[0].w
    assert m.params["out"].array is m.out.w


def test_divergence_is_refused_not_quantised():
    toks, tgt = _batch(4)
    m = _model()
    opt = AdamW(m.params, lr=1e9)
    for par in m.params.values():
        par.grad[...] = np.inf
    opt.step()
    with pytest.raises(FloatingPointError):
        m.after_step()


def test_adamw_does_not_decay_one_dimensional_parameters():
    from trainer.intmlp import Param

    p2 = Param(np.zeros((4, 4), np.float32))
    p1 = Param(np.zeros(4, np.float32))
    p2.grad[...] = 0.0
    p1.grad[...] = 0.0
    opt = AdamW({"m2": p2, "v1": p1}, lr=1e-2, wd=0.5)
    p2.array[...] = 1.0
    p1.array[...] = 1.0
    opt.step()
    assert np.allclose(p1.array, 1.0), "1-D parameter was decayed"
    assert np.allclose(p2.array, 1.0 - 1e-2 * 0.5)


def test_lr_schedule_warms_up_then_decays_midway():
    """The reference recipe: warmup to a peak, then a two-stage decay. Pinned because a flat
    schedule silently measures the absence of this behaviour as 'quantisation cost'."""
    from trainer.intmlp import lr_schedule

    at = lr_schedule(peak=1e-2, warmup=10, decay_at=50, decay_factor=0.1)
    assert at(0) == pytest.approx(1e-3)          # first step is a fraction of the peak
    assert at(9) == pytest.approx(1e-2)          # warmup finishes exactly at the peak
    assert at(25) == pytest.approx(1e-2)         # flat between warmup and decay
    assert at(50) == pytest.approx(1e-3)         # decayed midway
    assert at(999) == pytest.approx(1e-3)


def test_clip_grad_scales_the_global_norm_and_accepts_a_dict():
    from trainer.intmlp import Param, clip_grad

    a, b = Param(np.full((4,), 3.0, dtype=np.float32)), Param(np.full((4,), 4.0, dtype=np.float32))
    a.grad = np.full((4,), 3.0, dtype=np.float32)
    b.grad = np.full((4,), 4.0, dtype=np.float32)
    norm = clip_grad({"a": a, "b": b}, max_norm=1.0)
    assert norm == pytest.approx(np.sqrt(4 * 9 + 4 * 16))
    got = np.sqrt((a.grad.astype(np.float64) ** 2).sum() + (b.grad.astype(np.float64) ** 2).sum())
    assert got == pytest.approx(1.0, abs=1e-6)

    # a gradient already inside the bound is left alone
    a.grad = np.full((4,), 0.1, dtype=np.float32)
    b.grad = np.full((4,), 0.1, dtype=np.float32)
    clip_grad({"a": a, "b": b}, max_norm=1.0)
    assert a.grad[0] == pytest.approx(0.1)
