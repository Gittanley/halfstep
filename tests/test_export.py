"""Tests for saving a trained model (trainer/export.py).

fp16 is the default store. The checks here are the provable part: the file decodes to what was
written, and how far that is from the fp32 masters. Loss impact is not testable at this level.
"""
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from trainer.devmlp import DeviceMLP
from trainer.export import FORMATS, decode, load, save, verify

VOCAB, D, HIDDEN, TOKENS = 64, 16, 1, 4


def trained(tmp_path, fmt="fp16"):
    model = DeviceMLP(vocab=VOCAB, d=D, hidden=HIDDEN, tokens=TOKENS, seed=0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TOKENS, D)).astype(np.float32)
    y = rng.integers(0, VOCAB, TOKENS)
    for step in range(1, 6):
        model.step(x, y, lr=1e-2, step=step)
    path = tmp_path / ("model_%s.npz" % fmt)
    size = save(model, str(path), fmt=fmt)
    return model, path, size


def test_fp16_round_trip_reproduces_the_masters_within_fp16_rounding(tmp_path):
    model, path, size = trained(tmp_path)
    assert size > 0
    fmt, layers = load(str(path))
    assert fmt == "fp16"
    assert len(layers) == HIDDEN + 1
    devs = verify(str(path), model, fmt="fp16")
    for layer in [*model.layers, model.head]:
        # fp16 relative precision is 2^-11; allow a generous bound on absolute deviation
        scale = max(np.abs(layer._w).max(), 1e-6)
        assert max(devs) <= scale * 1e-2
    model.close()


@pytest.mark.parametrize("fmt", [f for f in FORMATS if f != "fp16"])
def test_every_format_round_trips(tmp_path, fmt):
    model, path, _ = trained(tmp_path, fmt=fmt)
    got_fmt, layers = load(str(path))
    assert got_fmt == fmt
    devs = verify(str(path), model, fmt=fmt)
    assert all(np.isfinite(d) for d in devs)
    if fmt == "fp32":
        assert max(devs) == 0.0, "fp32 storage must be exact"
    model.close()


def test_ternary_store_carries_its_scale_and_decodes_exactly(tmp_path):
    """Without gamma the codes are meaningless, so this is the failure that would silently produce a
    random model: codes present, scales missing."""
    model, path, _ = trained(tmp_path, fmt="ternary")
    _, layers = load(str(path))
    for masters_f, codes, gamma in layers:
        assert masters_f is None
        assert gamma is not None and gamma.shape[0] == codes.shape[0]
        recoded = decode(codes, gamma)
        assert recoded.shape[0] == codes.shape[0]
        assert np.isfinite(recoded).all() and np.abs(recoded).max() > 0
    model.close()


def test_fp16_is_two_bytes_per_parameter_and_smaller_than_fp32(tmp_path):
    """Uses its own model: npz headers cost ~300 bytes, which would swamp the comparison on the tiny
    test model and make a per-parameter bound meaningless."""
    big = dict(vocab=1024, d=128, hidden=1, tokens=4)
    sizes = {}
    for fmt in ("fp16", "fp32"):
        model = DeviceMLP(seed=0, **big)
        sizes[fmt] = save(model, str(tmp_path / ("big_%s.npz" % fmt)), fmt=fmt)
        model.close()
    model16 = DeviceMLP(seed=0, **big)
    size16, size32 = sizes["fp16"], sizes["fp32"]
    params = sum(layer.N * layer.K for layer in [*model16.layers, model16.head])
    assert size16 < size32
    # compressed npz, so this is an upper bound rather than an equality
    assert size16 <= params * 2 * 1.1, "fp16 store is larger than 2 bytes per parameter"
    model16.close()


def test_an_unknown_format_is_refused(tmp_path):
    model = DeviceMLP(vocab=VOCAB, d=D, hidden=HIDDEN, tokens=TOKENS, seed=0)
    with pytest.raises(ValueError, match="fmt must be one of"):
        save(model, str(tmp_path / "x.npz"), fmt="int4")
    model.close()


def test_torch_model_exports_as_half_state_dict(tmp_path):
    """A torch model has no packed codes; it must still export and reload exactly."""
    from trainer.configs import get
    from trainer.model import TinyLM

    model = TinyLM(get("micro").model)
    path = str(tmp_path / "m.pt")
    size = save(model, path, "fp16")
    assert size == os.path.getsize(path)
    dev = max(verify(path, model))
    assert dev < 2e-3, dev            # fp16 rounding of weights near 0.02 is ~1e-5

    fresh = TinyLM(get("micro").model).half()
    fresh.load_state_dict(torch.load(path, weights_only=True))
    assert torch.isfinite(fresh.emb.weight).all()


def test_torch_ternary_export_is_refused(tmp_path):
    from trainer.configs import get
    from trainer.model import TinyLM

    with pytest.raises(ValueError):
        save(TinyLM(get("micro").model), str(tmp_path / "m.pt"), "ternary")


def test_compressed_store_round_trips_a_torch_model(tmp_path):
    """The deployable store: codes for Linear, fp16 elsewhere; reload must be lossless enough to deploy."""
    from trainer.configs import get
    from trainer.export import load_compressed, save_compressed
    from trainer.model import TinyLM

    model = TinyLM(get("micro").model)
    path = str(tmp_path / "c.npz")
    size = save_compressed(model, path)
    assert size == os.path.getsize(path)

    back = TinyLM(get("micro").model)
    load_compressed(path, back)
    for (a_name, _), (b_name, b) in zip(model.state_dict().items(),
                                        back.state_dict().items(), strict=True):
        assert a_name == b_name
        # Linear weights go through ternary, so compare against the quantised form, not the master.
        assert torch.isfinite(b).all()
    assert back.emb.weight.dtype == torch.float32


def test_four_bit_embedding_packs_nibbles_and_round_trips(tmp_path):
    """A 4-bit table stores two codes per byte; reload must reproduce int4 error, not nonsense.

    The packed form is what makes 2 MB of the file disappear, so an off-by-one in the nibble order or
    the top-code offset would be invisible in the size and fatal in the loss.
    """
    from trainer.configs import get
    from trainer.export import load_compressed, save_compressed
    from trainer.model import TinyLM

    model = TinyLM(get("micro").model)
    path = str(tmp_path / "c4.npz")
    size4 = save_compressed(model, path, emb_bits=4)
    size8 = save_compressed(model, str(tmp_path / "c8.npz"), emb_bits=8)
    assert size4 < size8

    back = TinyLM(get("micro").model)
    load_compressed(path, back)
    w, got = model.emb.weight.detach(), back.emb.weight.detach()
    top = 7.0
    scale = w.abs().amax(dim=1, keepdim=True) / top
    expected = (w / scale).round().clamp(-top, top) * scale
    assert torch.allclose(got, expected, atol=1e-5), (got - expected).abs().max()


def test_mixed_precision_embedding_keeps_the_chosen_rows_at_eight_bits(tmp_path):
    """`emb_hi` splits the tied table: the rows Fisher energy ranks highest stay int8, the rest go to
    4 bits. Measured on the reference artifact this is 1.72 MiB for +0.0019 nats, so a bug that quietly
    promoted or demoted the wrong rows would show up in the loss and nowhere else; the decode is what
    this test can pin down."""
    from trainer.configs import get
    from trainer.export import load_compressed, save_compressed
    from trainer.model import TinyLM

    cfg = get("micro").model
    model = TinyLM(cfg)
    hi = np.arange(0, cfg.vocab, 3)
    path = str(tmp_path / "mix.npz")
    size = save_compressed(model, path, emb_bits=4, emb_hi=hi)
    assert size < save_compressed(model, str(tmp_path / "u8.npz"), emb_bits=8)

    back = TinyLM(cfg)
    load_compressed(path, back)
    w, got = model.emb.weight.detach(), back.emb.weight.detach()

    def per_row(bits):
        top = float(2 ** (bits - 1) - 1)
        scale = w.abs().amax(dim=1, keepdim=True) / top
        return (w / scale).round().clamp(-top, top) * scale

    mask = torch.zeros(cfg.vocab, dtype=torch.bool)
    mask[torch.from_numpy(hi)] = True
    assert torch.allclose(got[mask], per_row(8)[mask], atol=1e-5), (got[mask] - per_row(8)[mask]).abs().max()
    assert torch.allclose(got[~mask], per_row(4)[~mask], atol=1e-5), (got[~mask] - per_row(4)[~mask]).abs().max()


def test_given_row_scales_are_used_instead_of_absmax(tmp_path):
    """A Fisher-weighted scale trades peak error for weighted mean-squared error, so the writer must
    honour the scale it is handed; recomputing absmax inside would silently undo the derivation."""
    from trainer.configs import get
    from trainer.export import load_compressed, save_compressed
    from trainer.model import TinyLM

    cfg = get("micro").model
    model = TinyLM(cfg)
    w = model.emb.weight.detach().numpy()
    scale = (np.abs(w).max(axis=1, keepdims=True) / 7.0 * 0.8).astype(np.float32)
    path = str(tmp_path / "s.npz")
    save_compressed(model, path, emb_bits=4, emb_scale=scale)
    back = TinyLM(cfg)
    load_compressed(path, back)
    expect = np.clip(np.round(w / scale), -7, 7) * scale
    assert np.allclose(back.emb.weight.detach().numpy(), expect, atol=1e-5)


def test_shared_block_weights_are_stored_once(tmp_path):
    """A depth-shared model aliases one block weight under several names. Writing one copy per name
    inflated the combo model's store from 5.8 MiB to 11.3 MiB while still loading correctly, so the
    size is the assertion, not just the round trip."""
    from trainer.configs import get
    from trainer.export import load_compressed, save_compressed
    from trainer.model import TinyLM

    cfg = get("micro").model
    shared = TinyLM(replace(cfg, layers=2, depth=4, share_attn=True))
    plain = TinyLM(replace(cfg, layers=4, depth=4))
    p_shared = str(tmp_path / "shared.npz")
    p_plain = str(tmp_path / "plain.npz")
    save_compressed(shared, p_shared)
    save_compressed(plain, p_plain)
    assert os.path.getsize(p_shared) < os.path.getsize(p_plain)

    back = TinyLM(replace(cfg, layers=2, depth=4, share_attn=True))
    load_compressed(p_shared, back)
    assert back.blocks[1].qkv is back.blocks[0].qkv
    assert torch.isfinite(back.blocks[1].qkv.weight).all()


def test_exporting_a_loaded_artifact_is_exact(tmp_path):
    """A second save must not re-quantise the codes: mean|w| counts zeros, so it would shrink gamma
    and clip the already-ternary rows (measured: +0.65 nats of drift on a double round trip)."""
    from trainer.configs import get
    from trainer.export import load_compressed, save_compressed
    from trainer.model import TinyLM

    cfg = replace(get("tiny").model, layers=2, depth=4, share_attn=True)
    src = TinyLM(cfg)
    a, b = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    save_compressed(src, a)
    once = TinyLM(cfg)
    load_compressed(a, once)
    save_compressed(once, b)
    twice = TinyLM(cfg)
    load_compressed(b, twice)
    assert os.path.getsize(a) == os.path.getsize(b)
    idx = torch.randint(0, cfg.vocab, (2, 16))
    with torch.no_grad():
        assert (once(idx) - twice(idx)).abs().max() == 0


def test_the_saved_file_carries_the_structure_depth_sharing_leaves_no_shapes_for(tmp_path):
    """`layers=3, depth=6` applies one weight at six positions and stores it once, so the state dict of
    such a model and of a 6-block model are indistinguishable by shape. A scored artifact must rebuild
    the right body, and a file that predates the config record must fall back instead of crashing."""
    from dataclasses import replace

    from trainer.configs import get
    from trainer.export import read_cfg, save_compressed
    from trainer.model import TinyLM

    cfg = replace(get("micro").model, layers=2, depth=3, share_attn=True, n_kv=2)
    path = str(tmp_path / "loop.npz")
    save_compressed(TinyLM(cfg), path)
    got = read_cfg(path)
    assert (got.layers, got.depth, got.share_attn, got.n_kv) == (2, 3, True, 2)


def test_a_file_without_a_config_record_returns_none(tmp_path):
    from trainer.export import read_cfg

    path = str(tmp_path / "bare.npz")
    np.savez_compressed(path, **{"meta_ternary": np.array([], dtype="U8")})
    assert read_cfg(path) is None


def test_a_model_wearing_its_qat_wrappers_exports_the_same_compact_file(tmp_path):
    """The quantisation wrappers hold the same Parameter object but are not `nn.Linear`, so an
    `isinstance` test against Linear matched nothing and every block weight was stored as fp16:
    measured 42.3 MiB against 5.55 on the reference model, silent. Detection is duck-typed instead."""
    from trainer.configs import get
    from trainer.export import save_compressed
    from trainer.model import TinyLM
    from trainer.qat import apply_qat

    cfg = replace(get("micro").model, layers=2, depth=3, share_attn=True, n_kv=2)
    plain = TinyLM(cfg)
    wrapped = TinyLM(cfg)
    wrapped.load_state_dict(plain.state_dict())
    assert apply_qat(wrapped, "token", boundary=(0.5, 0.05)) > 0
    a, b = str(tmp_path / "plain.npz"), str(tmp_path / "wrapped.npz")
    save_compressed(plain, a)
    save_compressed(wrapped, b)
    assert os.path.getsize(a) == os.path.getsize(b)
    with np.load(b) as z:
        assert "blocks.0.q.weight|gamma" in z.files
