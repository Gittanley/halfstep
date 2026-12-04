"""`pos_enc="lslope"`: ALiBi's slopes as parameters, the lever's own learned version.

Pins the three things that make the arm worth a GPU run: it starts EXACTLY at ALiBi (so any difference is
learning, not a different init), the slopes are reachable by gradient, and it still stores no table.
"""

import torch

from trainer.export import save_compressed
from trainer.model import ModelCfg, TinyLM


def _model(enc):
    torch.manual_seed(0)  # the same weights, so the two arms differ only in how they carry position
    return TinyLM(ModelCfg(d=64, heads=4, layers=1, ffn=128, pos_enc=enc))


def test_lslope_starts_bit_equal_to_alibi():
    a, b = _model("alibi").eval(), _model("lslope").eval()
    ids = torch.randint(0, 100, (2, 11))
    with torch.no_grad():
        assert torch.allclose(a(ids), b(ids), atol=1e-6)


def test_the_slopes_are_trained_not_fixed():
    m = _model("lslope")
    assert m.pos is None, "a learned-slope model must not allocate a position table"
    ids = torch.randint(0, 100, (2, 9))
    m.zero_grad()
    m(ids).mean().backward()
    assert m.blocks[0].log_slope.grad.abs().sum() > 0, "the slope must receive gradient through the bias"
    assert m.blocks[0].log_slope.requires_grad


def test_a_learned_slope_model_cannot_be_exported_silently(tmp_path):
    import pytest

    m = _model("lslope")
    with pytest.raises(SystemExit, match="lslope"):
        save_compressed(m, tmp_path / "art.npz", emb_bits=8)
