"""Offline tests for the delta patch: the int8 budget, the null control, and the file surgery."""

import numpy as np

from bench.patch_delta import control_file, quantise, write


def test_quantise_keeps_the_low_rank_product_and_uses_int8():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 0.05, (32, 8))
    b = rng.normal(0.0, 0.05, (8, 48))
    packed = quantise({"blocks.0.w1.weight": (a, b)})
    qa, qb, scale = packed["blocks.0.w1.weight"]
    assert qa.dtype == np.int8 and qb.dtype == np.int8
    got = (qa.astype(np.float32) @ qb.astype(np.float32)) * scale
    rel = np.linalg.norm(got - a @ b) / np.linalg.norm(a @ b)
    assert rel < 0.05


def test_the_control_keeps_the_byte_budget_and_the_scale_but_not_the_product(tmp_path):
    rng = np.random.default_rng(1)
    packed = quantise(
        {n: (rng.normal(0.0, s, (16, 4)), rng.normal(0.0, s, (4, 24))) for n, s in (("w.a", 0.02), ("w.b", 0.5))}
    )
    src = write_dict(tmp_path / "src.npz", packed)
    dst = control_file(str(src), str(tmp_path / "ctl.npz"), seed=3)
    with np.load(src, allow_pickle=False) as z, np.load(dst, allow_pickle=False) as y:
        for k in ("w.a|a", "w.a|b"):
            assert z[k].shape == y[k].shape and y[k].dtype == np.int8
            assert abs(y[k].std() - z[k].std()) < 0.15 * max(z[k].std(), 1.0)
        assert float(z["w.a|dscale"]) == float(y["w.a|dscale"])
        assert not np.array_equal(z["w.a|a"], y["w.a|a"])


def test_write_adds_only_the_patch_keys(tmp_path):
    rng = np.random.default_rng(2)
    packed = quantise({"blocks.1.qkv.weight": (rng.normal(0, 0.02, (16, 4)), rng.normal(0, 0.02, (4, 8)))})
    src = tmp_path / "shipped.npz"
    keep = {
        "emb.weight|scale": rng.normal(1.0, 0.01, (5,)).astype(np.float32),
        "meta_int8": np.array([1, 2], dtype=np.int32),
    }
    np.savez_compressed(src, **keep)
    out = write(str(src), str(tmp_path / "out.npz"), packed)
    with np.load(out, allow_pickle=False) as z:
        for k, v in keep.items():
            assert np.array_equal(z[k], v)
        assert {"blocks.1.qkv.weight|a", "blocks.1.qkv.weight|b", "blocks.1.qkv.weight|dscale"} <= set(z.files)


def write_dict(path, packed):
    arrays = {}
    for name, (a, b, scale) in packed.items():
        arrays[name + "|a"], arrays[name + "|b"] = a, b
        arrays[name + "|dscale"] = np.array(scale, dtype=np.float32)
    np.savez_compressed(path, **arrays)
    return path
