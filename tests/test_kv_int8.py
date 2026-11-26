"""The KV quantiser moves the logits and its error respects the absmax bound.

The reachability test is the one that matters: a patched attention path that silently did nothing
would score an exact zero delta and look like a free win.
"""

import torch

from bench.kv_int8 import QuantKV, kv_bytes, q_absmax
from trainer.configs import get
from trainer.model import TinyLM


def test_quantiser_error_respects_the_absmax_bound():
    t = torch.randn(2, 4, 8, 16)
    for levels in (1, 3, 7, 127):
        got = q_absmax(t, levels)
        bound = t.abs().amax(dim=-1, keepdim=True) / (2 * levels)
        assert (got - t).abs().max() <= float(bound.max()) + 1e-6
        assert got.shape == t.shape


def test_the_patch_reaches_the_attention_and_coarser_grids_move_it_more():
    torch.manual_seed(0)
    cfg = get("tiny").model
    model = TinyLM(cfg).eval()
    idx = torch.randint(0, cfg.vocab, (2, 16))
    with torch.no_grad():
        base = model(idx)
        coarse = QuantKV(model, levels=1)(idx)
        fine = QuantKV(model, levels=127)(idx)
        assert torch.equal(model(idx), base)  # the wrapper restores the original path
    d_coarse = float((coarse - base).abs().max())
    d_fine = float((fine - base).abs().max())
    assert d_coarse > 1e-3, d_coarse
    assert d_fine < d_coarse


def test_kv_bytes_is_monotone_and_counts_the_per_token_scale():
    assert kv_bytes(8, 64, 4) == 2 * 8 * (64 * 4 + 4)
    assert kv_bytes(8, 64, 1) < kv_bytes(8, 64, 4)
    assert kv_bytes(8, 64, 0.5) < kv_bytes(8, 64, 1)
