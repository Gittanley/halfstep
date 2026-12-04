"""The kernel's swiglu MLP against torch's, on a rigged tiny artifact.

The shipped kernel used to read a single `w1` of `2*n_ffn` rows, run one `gelu_ip` over all of them and
hand `w2` the first `n_ffn` of them: that computes `gelu(gate x) @ w2` with the up half discarded, which
is not `silu(gate x) * (up x)`. No swiglu artifact ships yet, so nothing could have measured it; this
builds one at d=64/2 layers/4 heads/ffn=192 (hidden width 128, so `ffn_buf` holds 256 entries).

The gate is a discrimination gate, not an absolute tolerance: the same random-init model's fp32 path sits
3.97e-03..8.78e-03 from torch (see `docs/MEASURED.md` `## 2026-12-04 12:2x`), so the number that decides
the test is the ratio between the kernel's distance to the truth and a mutant's.
"""

import json
import pathlib
import struct
import subprocess

import numpy as np
import pytest

from tests.test_wasm_rope_gqa import (
    EXPORTS,
    NODE,
    TOKENS,
    ZIG,
    _export,
    _kernel_logits,
    _torch_logits,
)
from wasm.export_model import stored_state

pytestmark = pytest.mark.skipif(ZIG is None or NODE is None, reason="needs zig to build the wasm and node to run it")

# measured on this shape by `_measure` (2026-12-04 14:0x): kernel-vs-torch 6.235e-03, gate-only-vs-torch
# 2.132e-01 = 34.2x, so the cap sits above the floor and the mutant clears the margin by 11x
FLOOR_CAP = 1e-2
MUTANT_MARGIN = 3.0

# the pre-fix step: the up half is projected and never multiplied in, so `w2` reads the gate half alone
UP_MULTIPLY = "            for (int i = 0; i < n_h; i++) ffn_buf[i] *= ffn_buf[n_h + i];\n"


def _cfg():
    from trainer.model import ModelCfg

    # ffn=192 keeps 2/3 = 128 hidden channels, the width `trainer/model.py:127` computes for swiglu
    return ModelCfg(
        vocab=208,
        ctx=64,
        d=64,
        layers=2,
        heads=4,
        ffn=192,
        swiglu=True,
        tied=True,
        pos_enc="table",
        norm="rms",
    )


def _build(src, out):
    cmd = [
        ZIG,
        "cc",
        "--target=wasm32-freestanding",
        "-O3",
        "-msimd128",
        "-mbulk-memory",
        "-nostdlib",
        "-Wl,--no-entry",
        "-Wl,--initial-memory=134217728",
        "-Wl,--max-memory=268435456",
        *[a for s in EXPORTS for a in ("-Wl,--export=" + s,)],
        str(src),
        "-o",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def _maxdiff(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def _mutant(tmp_path):
    src = pathlib.Path("wasm/hst.c").read_text(encoding="utf-8")
    assert src.count(UP_MULTIPLY) == 1
    mut = tmp_path / "hst_gate_only.c"
    mut.write_text(src.replace(UP_MULTIPLY, ""), encoding="utf-8")
    return _build(mut, tmp_path / "hst_gate_only.wasm")


def _measure(tmp_path, name, gain):
    cfg = _cfg()
    art, blob = _export(tmp_path, name, cfg, gain=gain)
    ref = _torch_logits(art, cfg, rope=False)  # (T, vocab): the dump prints every position
    wasm = _build(pathlib.Path("wasm/hst.c"), tmp_path / ("%s.wasm" % name))
    got = _kernel_logits(tmp_path, wasm, blob)
    gate_only = _kernel_logits(tmp_path, _mutant(tmp_path), blob)
    to_ref = _maxdiff(got, ref)
    to_mut = _maxdiff(gate_only, ref)
    print(
        "\nswiglu %s gain %.1f | kernel-vs-torch %.3e | gate-only-vs-torch %.3e | ratio %.1fx"
        % (name, gain, to_ref, to_mut, to_mut / to_ref)
    )
    print(json.dumps({"to_ref": to_ref, "to_mut": to_mut, "ratio": to_mut / to_ref}))
    return cfg, got, ref, to_ref, to_mut


def test_the_swiglu_mlp_matches_torch_and_the_fused_gate_is_pinned(tmp_path):
    cfg, got, ref, to_ref, to_mut = _measure(tmp_path, "swiglu", gain=1.0)
    assert got.shape == ref.shape == (len(TOKENS), cfg.vocab)
    assert to_ref <= FLOOR_CAP, "kernel is %.3e from torch, cap %.3e" % (to_ref, FLOOR_CAP)
    assert to_mut >= MUTANT_MARGIN * to_ref, (
        "gate-only reads %.3e from torch against the real step's %.3e: the up half is not pinned" % (to_mut, to_ref)
    )
    # argmax is the part that has to agree at every position, not the last bits of a cancelling logit
    assert (got.argmax(1) == ref.argmax(1)).all()


def test_the_exporter_writes_the_swiglu_widths_the_kernel_reads(tmp_path):
    cfg = _cfg()
    art, blob = _export(tmp_path, "swiglu_shapes", cfg, gain=1.0)
    state = stored_state(art)
    gate, up = state["blocks.0.wg.weight"], state["blocks.0.w1.weight"]
    # 2-bit codes: d/4 = 16 bytes per row, and both halves are the same width so the concat lines up
    assert gate[0].shape == up[0].shape == (cfg.ffn * 2 // 3 // 32 * 32, cfg.d // 4)
    assert gate[1].shape == up[1].shape == (cfg.ffn * 2 // 3 // 32 * 32,)
    data = blob.read_bytes()
    assert data[:4] == b"HST2"
    # version, vocab, ctx, d, layers, heads, ffn -- ffn stays torch's width; the kernel derives 2/3
    assert struct.unpack("<7i", data[4:32]) == (5, 208, 64, 64, 2, 4, 192)
    # tied, swiglu, emb_bits, alibi, rms
    assert struct.unpack("<5i", data[32:52]) == (1, 1, 8, 0, 1)
    # rope, n_kv: a table model with plain MHA carries neither
    assert struct.unpack("<2i", data[52:60]) == (0, 0)
