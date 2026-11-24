"""The merge rules are pure functions of weights, so they are tested on constant tensors."""

import torch

from bench.merge_eval import apply_merge, merge_weights, pairs
from trainer.model import ModelCfg, TinyLM


def _model():
    cfg = ModelCfg(vocab=64, ctx=16, d=16, layers=4, heads=2, ffn=32)
    m = TinyLM(cfg)
    for i, b in enumerate(m.blocks):
        for p in b.parameters():
            p.data.fill_(float(i + 1))
    return m, cfg


def test_stride_pairing_puts_equal_depth_distance_together():
    assert pairs(8, "stride") == [[0, 4], [1, 5], [2, 6], [3, 7]]
    assert pairs(8, "adjacent") == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_mean_merge_averages_and_is_written_to_every_member():
    m, _ = _model()
    g = pairs(4, "stride")  # [[0,2],[1,3]]: constants 1 and 3 -> 2, 2 and 4 -> 3
    apply_merge(m, g, "mean")
    assert torch.allclose(m.blocks[0].qkv.weight, torch.full_like(m.blocks[0].qkv.weight, 2.0))
    assert torch.allclose(m.blocks[2].qkv.weight, m.blocks[0].qkv.weight)
    assert torch.allclose(m.blocks[1].qkv.weight, torch.full_like(m.blocks[1].qkv.weight, 3.0))


def test_rowmax_takes_the_row_whose_scale_is_larger():
    m, _ = _model()
    a = m.blocks[0].qkv.weight
    b = m.blocks[2].qkv.weight
    b.data[: a.shape[0] // 2] = 9.0  # half the rows are larger in the second block
    merged = merge_weights(m, [0, 2], "rowmax")["qkv.weight"]
    half = a.shape[0] // 2
    assert torch.allclose(merged[:half], torch.full_like(merged[:half], 9.0))
    # the untouched rows are 1.0 in block 0 and 3.0 in block 2, so the second block wins them
    assert torch.allclose(merged[half:], torch.full_like(merged[half:], 3.0))


def test_absmax_keeps_the_larger_magnitude_element():
    m, _ = _model()
    a = m.blocks[0].qkv.weight
    b = m.blocks[2].qkv.weight
    b.data[:] = -0.5  # smaller everywhere, but the sign flips: a survivor keeps +1
    merged = merge_weights(m, [0, 2], "absmax")["qkv.weight"]
    assert torch.allclose(merged, torch.full_like(a, 1.0))


def test_one_dimensional_tensors_are_always_averaged():
    m, _ = _model()
    key = "ln1.weight"
    merged = merge_weights(m, [0, 2], "rowmax")[key]
    assert torch.allclose(merged, torch.full_like(merged, 2.0))
