"""Position encodings have to agree between one full forward and one token at a time.

A rotary embedding that forgets its offset, or an ALiBi bias built from the wrong query positions, produces a
model that trains fine and then generates garbage - the same failure the cached-trajectory parity test guards
for the default table. So each encoding is pinned to (a) equal logits from a full forward and from cached
generation, and (b) the parameter count it implies.
"""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from trainer.model import ModelCfg, TinyLM


def _model(pos_enc, **kw):
    cfg = ModelCfg(vocab=64, ctx=16, d=32, layers=2, heads=4, ffn=64, pos_enc=pos_enc, **kw)
    torch.manual_seed(0)
    return TinyLM(cfg).eval()


def _full_and_cached(model, idx):
    with torch.no_grad():
        full = model(idx)
        past, outs = None, []
        for i in range(idx.shape[1]):
            logits, past = model.forward_cached(idx[:, i : i + 1], past, offset=i)
            outs.append(logits)
        return full, torch.cat(outs, dim=1)


def test_rope_and_alibi_reproduce_the_full_forward_under_a_cache():
    idx = torch.randint(0, 64, (2, 12))
    for enc in ("table", "rope", "alibi"):
        full, cached = _full_and_cached(_model(enc), idx)
        assert torch.allclose(full, cached, atol=1e-5), "%s: cached generation drifted from the full forward" % enc


def test_position_tables_are_dropped_exactly_when_attention_carries_position():
    def params(enc):
        return sum(p.numel() for p in _model(enc).parameters())

    table = params("table")
    for enc in ("rope", "alibi"):
        assert table - params(enc) == 16 * 32, "%s should save exactly the ctx*d table" % enc


def test_rope_actually_depends_on_the_offset_it_is_given():
    """A rotary block that ignored its offset would make these two rows identical."""
    model = _model("rope")
    block = model.blocks[0]
    x = torch.randn(1, 4, 32)
    with torch.no_grad():
        a = block._qkv(x, 0)[0]
        b = block._qkv(x, 5)[0]
    assert not torch.allclose(a, b), "rope produced the same q at two different offsets"
