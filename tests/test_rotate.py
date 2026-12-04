"""The rotation must be a reparameterisation, not an approximation.

Two facts are pinned here. First, `hadamard` is orthogonal. Second, a rotated model computes the same
function as the model it came from: same logits to float32 noise, both fresh and after the weights move.
The second test is the one that matters, because two of the three conventions in `rotate_model` were
wrong at first and only the trained case exposed them.
"""

import copy

import pytest
import torch

from trainer.configs import ModelCfg
from trainer.model import TinyLM
from trainer.rotate import fold_ln_gains, hadamard, residual_stats, rotate_model


def _tiny(rot=True, norm="rms"):
    return ModelCfg(vocab=32, ctx=8, d=8, layers=2, heads=2, ffn=16, norm=norm, rot=rot)


def test_hadamard_is_orthogonal():
    for n in (1, 2, 4, 8, 512):
        h = hadamard(n, torch.float64)
        assert torch.allclose(h @ h.t(), torch.eye(n, dtype=torch.float64), atol=1e-12)
    with pytest.raises(ValueError, match="power of two"):
        hadamard(6)


def test_folding_the_norm_gain_does_not_change_the_model():
    torch.manual_seed(0)
    model = TinyLM(_tiny()).double().eval()
    with torch.no_grad():  # a unit gain would make the fold a no-op and the assertion vacuous
        for b in model.blocks:
            b.ln1.weight.uniform_(0.5, 1.5)
            b.ln2.weight.uniform_(0.5, 1.5)
    before = copy.deepcopy(model)
    idx = torch.randint(0, 32, (2, 8))
    with torch.no_grad():
        a = model(idx)
    fold_ln_gains(model)
    with torch.no_grad():
        b = model(idx)
    assert torch.allclose(a, b, atol=1e-10)
    assert torch.allclose(model.blocks[0].ln1.weight, torch.ones(8, dtype=torch.float64))
    assert not torch.allclose(before.blocks[0].qkv.weight, model.blocks[0].qkv.weight)


def test_rotation_is_the_same_function_fresh_and_after_training():
    torch.manual_seed(0)
    model = TinyLM(_tiny()).double()
    idx = torch.randint(0, 32, (2, 8))
    model.eval()
    fresh = copy.deepcopy(model)
    rotate_model(fresh)
    with torch.no_grad():
        assert torch.allclose(model(idx), fresh(idx), atol=1e-8)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(20):
        loss = model.loss(model(idx), idx)
        loss.backward()
        opt.step()
        opt.zero_grad()
    model.eval()
    trained = copy.deepcopy(model)
    with torch.no_grad():
        a = model(idx)
    rotate_model(trained)
    with torch.no_grad():
        b = trained(idx)
    assert torch.allclose(a, b, atol=1e-7)


def test_rotation_needs_the_flag_and_a_mean_free_norm():
    wrong_flag = TinyLM(_tiny(rot=False)).eval()
    with pytest.raises(ValueError, match=r"cfg\.rot"):
        rotate_model(wrong_flag)
    # LayerNorm subtracts the mean and centring does not commute with H, so the rotation is no longer
    # a reparameterisation. The machinery refuses nothing here, but the loss must move: this pins that.
    torch.manual_seed(0)
    ln_model = TinyLM(_tiny(norm="layer")).double().eval()
    idx = torch.randint(0, 32, (2, 8))
    moved = copy.deepcopy(ln_model)
    with torch.no_grad():
        a = ln_model(idx)
    rotate_model(moved)
    with torch.no_grad():
        b = moved(idx)
    assert not torch.allclose(a, b, atol=1e-6)
    stats = residual_stats(ln_model, [(idx, idx)])
    assert stats["absmax_cv"] > 0


@pytest.mark.parametrize(
    ("kw", "name"),
    [
        ({"n_experts": 4}, "n_experts"),
        ({"n_kv": 1}, "n_kv"),
        ({"pos_enc": "rope"}, "rope"),
        ({"subln": True}, "subln"),
    ],
)
def test_rotation_refuses_the_configs_it_cannot_be_exact_on(kw, name):
    """Before this, `--rot --experts 4` died with `AttributeError: 'Block' object has no attribute 'w1'`
    and `--rot --pos-enc rope` silently trained a different function (audit findings 21 and 22)."""
    cfg = ModelCfg(**{**_tiny().__dict__, **kw})
    model = TinyLM(cfg)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(ValueError, match=name):
        rotate_model(model)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))  # untouched
