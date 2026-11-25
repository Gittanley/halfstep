"""The scale-only fit must move scales and leave every code where it was: that is the whole claim."""


import torch

from bench import fit_scales
from trainer.configs import TINY
from trainer.model import TinyLM

PROBE = "data/shards_probe"


def test_the_fit_moves_scales_and_keeps_the_codes_fixed():
    torch.manual_seed(0)
    model = TinyLM(TINY.model)
    pairs = [(p, p.detach().clone()) for _, p in fit_scales.scalable(model)]
    assert len(pairs) > 0
    assert fit_scales.rows(model) == sum(p.shape[0] for _, p in pairs)
    fit_scales.fit(model, PROBE, steps=3, lr=2e-2, dev=torch.device("cpu"), log_every=0,
                    batch=TINY.train.batch_size, seq=TINY.train.seq_len)
    moved = 0
    for _, p in fit_scales.scalable(model):
        base = next(b for (q, b) in pairs if q is p)
        live = base.abs().sum(1) > 0  # an all-zero row has no scale to fit
        s = (p.detach() * base).sum(1) / (base * base).sum(1).clamp_min(1e-30)
        # the shipped manifold: each row is exactly one scalar times the row it started as
        assert torch.allclose(p.detach(), s[:, None] * base, atol=1e-6), "a code moved"
        moved += int((s[live] - 1).abs().max() > 0)
    assert moved > 0, "no scale changed, the fit is a no-op"


def test_scalable_skips_the_norms():
    model = TinyLM(TINY.model)
    names = {n for n, _ in fit_scales.scalable(model)}
    assert not any("ln" in n for n in names)
    assert "emb.weight" in names and "pos.weight" in names


def test_patching_with_unity_scales_reproduces_the_shipped_numbers(tmp_path):
    """The cheap repair must be a pure rewrite: every array identical except the scale blocks."""
    import numpy as np

    from bench.fit_scales import patch_npz

    src = tmp_path / "src.npz"
    np.savez_compressed(
        src,
        **{
            "emb.weight": np.arange(6, dtype=np.int8).reshape(-1, 1),
            "emb.weight|scale": np.full((3, 1), 0.5, dtype=np.float32),
            "emb.weight.hi": np.arange(3, dtype=np.int8).reshape(-1, 1),
            "emb.weight.hi|scale": np.full((3, 1), 0.25, dtype=np.float32),
            "meta_emb_hi": np.array([0, 2, 4], dtype=np.int32),
            "pos.weight|scale": np.full((2, 1), 0.125, dtype=np.float32),
            "blocks.0.qkv.weight|gamma": np.full(4, 0.75, dtype=np.float32),
        }
    )
    out = tmp_path / "out.npz"
    patch_npz(src, out, [("emb.weight", np.ones(6, dtype=np.float32)), ("pos.weight", np.ones(2, dtype=np.float32)),
                         ("blocks.0.qkv.weight", np.ones(4, dtype=np.float32))])
    a, b = np.load(src), np.load(out)
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        assert np.allclose(a[k], b[k]), k


def test_a_table_scale_is_split_across_the_two_precision_tables(tmp_path):
    """`emb.weight|scale` holds only the 4-bit rows, `emb.weight.hi|scale` the 8-bit ones, so a whole
    table's row scale has to be split by `meta_emb_hi` instead of written back to one array."""
    import numpy as np

    from bench.fit_scales import patch_npz

    src = tmp_path / "src.npz"
    np.savez_compressed(
        src,
        **{
            "emb.weight": np.zeros((3, 1), dtype=np.int8),
            "emb.weight|scale": np.ones((3, 1), dtype=np.float32),
            "emb.weight.hi": np.zeros((2, 1), dtype=np.int8),
            "emb.weight.hi|scale": np.ones((2, 1), dtype=np.float32),
            "meta_emb_hi": np.array([1, 4], dtype=np.int32),
        }
    )
    out = tmp_path / "out.npz"
    s = np.array([2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)  # rows 0..4, hi rows are 1 and 4
    patch_npz(src, out, [("emb.weight", s)])
    z = np.load(out)
    assert np.allclose(z["emb.weight|scale"].ravel(), [2.0, 4.0, 5.0])
    assert np.allclose(z["emb.weight.hi|scale"].ravel(), [3.0, 6.0])
