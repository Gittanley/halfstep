"""P12.7: rope positions and grouped-query attention, measured against torch.

The kernel reads a v5 artifact now: rotary positions instead of a learned table, and fewer KV heads
than query heads. Both change the same arithmetic and both can fail quietly -- a rotation applied after
the KV write, a KV head index that ignores the group, a stride left at `n_d` -- so the gate is the
kernel's logits against PyTorch's on the artifact's own weights, at every position of an eight-token
prompt. A v5 file that sets neither flag must reproduce the v4 math exactly, so both cases run.

The gate is a discrimination, not an absolute 1e-4, because on a randomly initialised model the
kernel's own fp32 reassociation sits at 4e-3 to 9e-3 absolute (2.5e-3 to 6.3e-3 relative) no matter
which path runs, and rope moves the logits by less than that. Measured on this model at d=64 and
T=32: rope on vs off shifts the logits 1.64e-3, so an absolute gate cannot tell rope is applied at
all. Scaling q, kv and proj by 5 after init raises the rope effect to 5.91e-2 against a 3.63e-3
floor, and the kernel then sits 16.2x closer to the rope reference than to the unrotated one, so a
kernel that skips the rotation (measured 4.26e-2) or ignores the group (8.28e-1) fails the cap.
"""

import dataclasses
import json
import pathlib
import shutil
import struct
import subprocess

import numpy as np
import pytest
import torch

from trainer.configs import get
from trainer.export import load_compressed, save_compressed
from trainer.model import TinyLM
from wasm.export_model import build, stored_state

ZIG_CANDIDATES = (
    shutil.which("zig"),
    "C:/Users/RatOrMouse/tools/zig-0.15.2/zig.exe",
    "/c/Users/RatOrMouse/tools/zig-0.15.2/zig.exe",
)
ZIG = next((z for z in ZIG_CANDIDATES if z and pathlib.Path(z).exists()), None)
NODE = shutil.which("node")

# the same export flags the shipped artifact uses, so this is the browser's build, not a test-only one
EXPORTS = (
    "__heap_base",
    "hst_init",
    "hst_reset",
    "hst_pos",
    "hst_vocab",
    "hst_ctx",
    "hst_layers",
    "hst_buf",
    "hst_probe",
    "hst_dim",
    "hst_step",
    "hst_logits",
)
TOKENS = [1, 2, 3, 4, 5, 6, 7, 8]

# the random model's logits cancel, so its distance to torch is a floor this large; the gate is a cap
# above that floor plus a ratio between the two references, never a 1e-4 that no fp32 path can pass
FLOOR_CAP = 1e-2
ROPE_MARGIN = 3.0
ATTN_GAIN = 5.0

DUMP_JS = """import fs from "node:fs";
const b = fs.readFileSync(process.argv[2]);
const m = new WebAssembly.Module(fs.readFileSync(process.argv[3]));
const ex = new WebAssembly.Instance(m, {}).exports;
const h = new Uint8Array(ex.memory.buffer);
const p = (ex.__heap_base.value + 15) & ~15;
h.set(b, p);
const ok = ex.hst_init(p, b.length);
if (ok < 0) throw new Error("init " + ok);
const v = ex.hst_vocab(), at = ex.hst_logits() >> 2;
const out = [];
for (const t of TOKENS) {
  ex.hst_step(t);
  out.push(Array.from(new Float32Array(ex.memory.buffer).subarray(at, at + v)));
}
console.log(JSON.stringify(out));
"""


def _build_wasm(tmp_path):
    wasm = tmp_path / "hst.wasm"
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
        *[arg for sym in EXPORTS for arg in ("-Wl,--export=" + sym,)],
        "wasm/hst.c",
        "-o",
        str(wasm),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return wasm


def _export(tmp_path, name, cfg, gain=1.0):
    """Save, then build the kernel image from the SAME model: the artifact carries `gain` in its weights."""
    torch.manual_seed(0)
    model = TinyLM(cfg)
    with torch.no_grad():
        for block in model.blocks:
            # the plain block fuses one qkv matrix; the grouped block splits q from kv
            proj = [block.q, block.kv] if hasattr(block, "q") else [block.qkv]
            for matrix in (*proj, block.proj):
                matrix.weight.mul_(gain)
    art = tmp_path / ("%s.npz" % name)
    save_compressed(model, art, emb_bits=8)
    blob = tmp_path / ("%s.bin" % name)
    with open(blob, "wb") as f:
        build(cfg, model.state_dict(), stored_state(art), f, 8)
    return art, blob


def _torch_logits(art, cfg, rope):
    model = TinyLM(cfg)
    load_compressed(art, model)
    model.eval()
    if not rope:
        for block in model.blocks:
            block._rope = lambda t, _offset: t
    ids = torch.tensor([TOKENS])
    with torch.no_grad():
        return model(ids)[0].numpy()


def _kernel_logits(tmp_path, wasm, blob):
    js = tmp_path / "dump.mjs"
    js.write_text(DUMP_JS.replace("TOKENS", json.dumps(TOKENS)), encoding="utf-8")
    r = subprocess.run(["node", str(js), str(blob), str(wasm)], capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-400:]
    return np.array(json.loads(r.stdout))


def _measure(tmp_path, wasm, name, cfg, gain=1.0):
    art, blob = _export(tmp_path, name, cfg, gain)
    kernel = _kernel_logits(tmp_path, wasm, blob)
    rope = _torch_logits(art, cfg, rope=True)
    norope = _torch_logits(art, cfg, rope=False)
    return {
        "header": struct.unpack("<7i", blob.read_bytes()[4:32]),
        "flags": struct.unpack("<5i", blob.read_bytes()[32:52]),
        "new": struct.unpack("<2i", blob.read_bytes()[52:60]),
        "scale": float(np.abs(rope).max()),
        "effect": float(np.abs(rope - norope).max()),
        "to_rope": float(np.abs(kernel - rope).max()),
        "to_norope": float(np.abs(kernel - norope).max()),
        "same": bool((kernel.argmax(1) == rope.argmax(1)).all()),
    }


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
@pytest.mark.skipif(ZIG is None, reason="zig is not on PATH (set one in ZIG_CANDIDATES)")
def test_rope_and_grouped_kv_agree_with_torch_at_every_position(tmp_path):
    wasm = _build_wasm(tmp_path)
    cfg = dataclasses.replace(
        get("tiny").model,
        vocab=208,
        ctx=64,
        d=64,
        layers=2,
        heads=4,
        n_kv=2,
        ffn=128,
        pos_enc="rope",
        norm="rms",
        tied=True,
    )
    m = _measure(tmp_path, wasm, "rope", cfg, ATTN_GAIN)
    assert m["header"] == (5, 208, 64, 64, 2, 4, 128)
    # the two new ints sit right after the v4 block: rope flag, then the KV head count (0 = one per head)
    assert m["new"] == (1, 2)
    assert m["flags"] == (1, 0, 8, 0, 1)

    assert m["same"], "the kernel and torch must pick the same token at every position"
    assert m["to_rope"] <= FLOOR_CAP, "worst |logit diff| %.3e over %d positions" % (m["to_rope"], len(TOKENS))
    # the point of the test: rope is applied, and to the right heads, so the kernel lands nearer the
    # rotated reference than the unrotated one. A kernel that skips the rotation loses this by 7x.
    assert m["to_norope"] >= ROPE_MARGIN * m["to_rope"], (
        "kernel is %.3e from the rope reference and %.3e from the unrotated one: %.2fx, wanted %.1fx"
        % (m["to_rope"], m["to_norope"], m["to_norope"] / max(m["to_rope"], 1e-30), ROPE_MARGIN)
    )
    # and rope at these positions has to be worth seeing: a bug that turns the rotation into a no-op
    # inside torch would shrink this to nothing and make the ratio above meaningless
    assert m["effect"] > 0.0


@pytest.mark.skipif(NODE is None, reason="node is not on PATH")
@pytest.mark.skipif(ZIG is None, reason="zig is not on PATH (set one in ZIG_CANDIDATES)")
def test_a_v5_file_without_rope_or_groups_is_the_v4_math(tmp_path):
    # same widths as the rope case, but a learned position table and one KV head per query head: this
    # file carries the two new header ints set to zero and must still step exactly like a v4 artifact
    wasm = _build_wasm(tmp_path)
    cfg = dataclasses.replace(
        get("tiny").model,
        vocab=208,
        ctx=64,
        d=64,
        layers=2,
        heads=4,
        ffn=128,
        pos_enc="table",
        norm="rms",
        tied=True,
    )
    m = _measure(tmp_path, wasm, "table", cfg)
    assert m["new"] == (0, 0)
    assert m["same"]
    assert m["to_rope"] <= FLOOR_CAP, "worst |logit diff| %.3e" % m["to_rope"]
