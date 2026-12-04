"""The binary the browser runs must be the artifact, not a re-derivation of it.

The bug this pins (2026-11-30): the exporter computed each block matrix's gamma as
`w.abs().mean(dim=1)` over the ALREADY dequantised matrix, i.e. gamma * (non-zero share) = 0.63 gamma.
Every block matrix in the browser was 63% of its stored size. The kernel matched its own reference to
6.7e-06 the whole time, because that reference was derived by the same transform: a parity test against
a suspect derivation proves nothing. So this test reads the bytes back and compares them to the artifact.
"""

import struct

import numpy as np
import pytest
import torch

from trainer.configs import get
from trainer.export import load_compressed, save_compressed
from trainer.model import TinyLM
from trainer.q158 import CODES_PER_BYTE, DECODE
from wasm.export_model import build, pack_nibbles, stored_state


def _artifact(tmp_path, emb_bits, bitcos=False):
    cfg = get("tiny").model
    model = TinyLM(cfg)
    path = tmp_path / "art.npz"
    save_compressed(model, path, emb_bits=emb_bits, bitcos=bitcos)
    return cfg, model, path


def _ternary_names(cfg):
    """Per layer, in the order the exporter writes: grouped files split q from kv, plain ones fuse them."""
    if cfg.n_kv and cfg.n_kv != cfg.heads:
        return ("q", "kv", "proj", "w1", "w2")
    return ("qkv", "proj", "w1", "w2")


def _ternary_shape(name, cfg):
    d, ffn = cfg.d, cfg.ffn
    h = ffn * 2 // 3 // 32 * 32 if cfg.swiglu else ffn  # torch keeps 2/3 for swiglu, model.py:127
    return {
        "qkv": (3 * d, d),
        "q": (d, d),
        "kv": (2 * cfg.n_kv * (d // cfg.heads), d),
        "proj": (d, d),
        "w1": (2 * h if cfg.swiglu else ffn, d),  # gate rows then up rows, fused by the exporter
        "w2": (d, h),
    }[name]


def _read_matrices(blob, off, cfg, out):
    """The two-bit ternary blocks plus their per-row scales, low-bit-plane first."""
    for layer in range(cfg.layers):
        for name in _ternary_names(cfg):
            rows, cols = _ternary_shape(name, cfg)
            nbytes = rows * cols // CODES_PER_BYTE
            codes = np.frombuffer(blob[off : off + nbytes], dtype=np.uint8).reshape(rows, cols // CODES_PER_BYTE)
            off += nbytes
            gamma = np.frombuffer(blob[off : off + rows * 4], dtype="<f4")
            off += rows * 4
            q = np.empty((rows, cols), dtype=np.int8)
            for lane in range(CODES_PER_BYTE):
                q[:, lane::CODES_PER_BYTE] = DECODE[(codes >> (2 * lane)) & 3]
            out["blocks.%d.%s.weight" % (layer, name)] = torch.from_numpy(q.astype(np.float32)) * torch.tensor(
                gamma[:, None]
            )
    return off


def _read_binary(blob, cfg, emb_bits):
    """Parse the flat file back into float tensors, mirroring wasm/hst.c."""
    assert blob[:4] == b"HST2"
    ver, vocab, ctx, d, layers, heads, ffn = struct.unpack("<7i", blob[4:32])
    assert (vocab, ctx, d, layers, heads, ffn) == (cfg.vocab, cfg.ctx, cfg.d, cfg.layers, cfg.heads, cfg.ffn)
    # version 4 appends the norm flag, version 5 the rope flag and the KV head count; every earlier
    # offset is shared, so all three must parse.
    assert ver in (3, 4, 5)
    tied, swiglu, bits, alibi = struct.unpack("<4i", blob[32:48])
    assert bits == emb_bits
    assert bool(alibi) == (cfg.pos_enc == "alibi")
    off = 48
    if ver >= 4:
        (rms,) = struct.unpack("<i", blob[48:52])
        assert bool(rms) == (cfg.norm == "rms")
        off = 52
    if ver >= 5:
        rope, n_kv = struct.unpack("<2i", blob[52:60])
        assert bool(rope) == (cfg.pos_enc == "rope")
        assert n_kv == (cfg.n_kv or 0)
        off = 60
    out = {}
    off = _read_matrices(blob, off, cfg, out)
    cells = vocab * d
    nbytes = cells // 2 if emb_bits == 4 else cells
    raw = np.frombuffer(blob[off : off + nbytes], dtype=np.uint8)
    off += nbytes
    top = (1 << (emb_bits - 1)) - 1
    if emb_bits == 4:
        pair = raw.reshape(-1, 1)
        codes = np.empty(cells, dtype=np.int8)
        codes[0::2] = (pair[:, 0] & 15).astype(np.int8) - top
        codes[1::2] = (pair[:, 0] >> 4).astype(np.int8) - top
    else:
        codes = raw.view(np.int8)
    scale = np.frombuffer(blob[off : off + vocab * 4], dtype="<f4")
    off += vocab * 4
    out["emb.weight"] = torch.from_numpy(codes.reshape(vocab, d).astype(np.float32)) * torch.tensor(scale[:, None])
    if cfg.pos_enc == "table":
        pos = np.frombuffer(blob[off : off + ctx * d], dtype=np.int8).reshape(ctx, d)
        off += ctx * d
        pscale = np.frombuffer(blob[off : off + ctx * 4], dtype="<f4")
        off += ctx * 4
        out["pos.weight"] = torch.from_numpy(pos.astype(np.float32)) * torch.tensor(pscale[:, None])
    for layer in range(layers):
        for ln in ("ln1", "ln2"):
            for p in ("weight", "bias"):
                key = "blocks.%d.%s.%s" % (layer, ln, p)
                out[key] = torch.from_numpy(np.frombuffer(blob[off : off + d * 4], dtype="<f4").copy())
                off += d * 4
    for key in ("lnf.weight", "lnf.bias"):
        out[key] = torch.from_numpy(np.frombuffer(blob[off : off + d * 4], dtype="<f4").copy())
        off += d * 4
    return out, off


@pytest.mark.parametrize("emb_bits", [8, 4])
def test_the_binary_reproduces_the_artifact_weights(tmp_path, emb_bits):
    cfg, model, path = _artifact(tmp_path, emb_bits)
    truth = TinyLM(cfg)
    load_compressed(path, truth)
    ref = truth.state_dict()
    dst = tmp_path / "model.bin"
    with dst.open("wb") as f:
        build(cfg, ref, stored_state(path), f, emb_bits)
    got, end = _read_binary(dst.read_bytes(), cfg, emb_bits)
    assert end == dst.stat().st_size, "header + payload must account for every byte"
    for key, want in ref.items():
        assert torch.allclose(got[key], want.float(), atol=1e-6), "%s differs from the artifact" % key


def test_a_bitcos_artifact_exports_to_the_same_weights(tmp_path):
    """Artifacts that store zero-masks + signs instead of 2-bit codes must export identically."""
    cfg, _model, path = _artifact(tmp_path, 8, bitcos=True)
    truth = TinyLM(cfg)
    load_compressed(path, truth)
    dst = tmp_path / "model.bin"
    with dst.open("wb") as f:
        build(cfg, truth.state_dict(), stored_state(path), f, 8)
    got, _ = _read_binary(dst.read_bytes(), cfg, 8)
    for key, want in truth.state_dict().items():
        assert torch.allclose(got[key], want.float(), atol=1e-6), "%s differs from the artifact" % key


def test_an_alibi_artifact_exports_without_a_position_table(tmp_path):
    """ALiBi needs no table: the file must be smaller by exactly the table it no longer stores."""
    import dataclasses

    table_cfg = get("tiny").model
    alibi_cfg = dataclasses.replace(table_cfg, pos_enc="alibi")
    sizes = {}
    for name, cfg in (("table", table_cfg), ("alibi", alibi_cfg)):
        model = TinyLM(cfg)
        art = tmp_path / ("%s.npz" % name)
        save_compressed(model, art, emb_bits=8)
        truth = TinyLM(cfg)
        load_compressed(art, truth)
        dst = tmp_path / ("%s.bin" % name)
        with dst.open("wb") as f:
            build(cfg, truth.state_dict(), stored_state(art), f, 8)
        got, end = _read_binary(dst.read_bytes(), cfg, 8)
        assert end == dst.stat().st_size
        for key, want in truth.state_dict().items():
            assert torch.allclose(got[key], want.float(), atol=1e-6), "%s differs" % key
        assert ("pos.weight" in truth.state_dict()) is (name == "table")
        sizes[name] = dst.stat().st_size
    assert sizes["table"] - sizes["alibi"] == table_cfg.ctx * table_cfg.d + table_cfg.ctx * 4


def test_a_swiglu_artifact_round_trips_with_the_fused_gate_and_up(tmp_path):
    """The fused w1 block carries gate rows then up rows at 2/3 width, and the file ends exactly there."""
    import dataclasses

    cfg = dataclasses.replace(get("tiny").model, ffn=192, swiglu=True)  # h = 128, so w1 holds 256 rows
    model = TinyLM(cfg)
    art = tmp_path / "swiglu.npz"
    save_compressed(model, art, emb_bits=8)
    truth = TinyLM(cfg)
    load_compressed(art, truth)
    dst = tmp_path / "swiglu.bin"
    with dst.open("wb") as f:
        build(cfg, truth.state_dict(), stored_state(art), f, 8)
    got, end = _read_binary(dst.read_bytes(), cfg, 8)
    assert end == dst.stat().st_size
    assert "blocks.0.wg.weight" in truth.state_dict()
    assert truth.state_dict()["blocks.0.wg.weight"].shape == (128, cfg.d)
    expect = dict(truth.state_dict())
    for layer in range(cfg.layers):
        gate = expect.pop("blocks.%d.wg.weight" % layer)
        up = expect.pop("blocks.%d.w1.weight" % layer)
        expect["blocks.%d.w1.weight" % layer] = torch.cat([gate, up])  # one fused gate-then-up block
    for key, want in expect.items():
        assert torch.allclose(got[key], want.float(), atol=1e-6), "%s differs from the artifact" % key


def test_an_artifact_without_a_stored_gamma_is_refused(tmp_path):
    cfg, _model, path = _artifact(tmp_path, 8)
    with np.load(path, allow_pickle=False) as z:
        arrays = {name: z[name] for name in z.files}
    del arrays["blocks.0.qkv.weight|gamma"]
    broken = tmp_path / "broken.npz"
    np.savez(broken, **arrays)
    with pytest.raises(SystemExit, match="without \\|gamma"):
        stored_state(broken)


def test_pack_nibbles_is_low_nibble_first():
    q = np.array([[-7, 0, 3, 7]], dtype=np.int8)
    blob = pack_nibbles(q, 4)
    assert blob.tolist() == [0x70, 0xEA], "low nibble holds the first element, offset by +7"
