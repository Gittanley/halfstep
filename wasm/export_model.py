"""Export a shipped ternary artifact into the flat binary the WASM runtime reads.

One file, one header, no compression: the browser needs `fetch` + one pass, so the layout is
little-endian and every tensor is packed at the width the kernel reads it:

  ternary rows -> 2-bit codes, 4 per byte (trainer/q158.py's mapping) + one fp32 gamma per row
  embedding    -> `--emb-bits` (8 = int8 per entry, 4 = two nibbles per byte) + one fp32 scale per row
  position     -> int8 per entry + one fp32 scale per row
  norms        -> fp32 vectors

Run: python -m wasm.export_model --src model_ref_codes.npz --out web/model.bin
"""

import argparse
import json
import pathlib
import struct

import numpy as np
import torch

from trainer.configs import get
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM
from trainer.q158 import CODES_PER_BYTE, encode_value, unpack_bitcos

MAGIC = b"HST2"
TERNARY = ("qkv", "proj", "w1", "w2")
# grouped-query attention stores `q` (d x d) and a narrower `kv` ((2*n_kv*hd) x d) instead of one fused
# `qkv`: the kernel reads the same five names in this order when n_kv differs from n_heads
TERNARY_GQA = ("q", "kv", "proj", "w1", "w2")


def stored_state(path):
    """Codes, gamma and integer tables exactly as the artifact stores them.

    Never recompute a per-row scale from dequantised weights: `w.abs().mean(dim=1)` over an already
    quantised matrix returns gamma * (non-zero share), which scaled every block matrix to 0.63 of its
    stored size and made the browser model read 4.1511 nats against the artifact's 1.1189 on one
    TinyStories window (2026-11-30). tests/test_wasm_export.py fails if the two ever diverge again.
    """
    state = {}
    with np.load(path, allow_pickle=False) as z:
        bitcos = set(z["meta_bitcos"].tolist()) if "meta_bitcos" in z.files else set()
        for name in z["meta_ternary"].tolist():
            codes = z[name]
            if name in bitcos:
                codes = unpack_bitcos(codes)
            if name + "|gamma" not in z.files:
                raise SystemExit("artifact stores %s without |gamma; cannot export it faithfully" % name)
            state[name] = (codes, z[name + "|gamma"])
        for name in ("emb.weight", "pos.weight"):
            if name not in z.files:
                continue  # an alibi model stores no position table at all
            if name + "|scale" not in z.files:
                raise SystemExit("artifact stores %s without |scale" % name)
            state[name] = (z[name], z[name + "|scale"])
        state["meta_int8"] = set(z["meta_int8"].tolist()) if "meta_int8" in z.files else set()
    return state


def ternary_codes(w):
    """Per-row ternary codes plus gamma, the same rule trainer/qat.py::ternary uses."""
    rows = w.shape[0]
    gamma = w.abs().mean(dim=1).clamp(min=1e-12).to(torch.float32)
    q = torch.round(w / gamma[:, None]).clamp(-1, 1).to(torch.int8).numpy()
    codes = np.zeros((rows, w.shape[1] // CODES_PER_BYTE), dtype=np.uint8)
    for lane in range(CODES_PER_BYTE):
        codes |= np.vectorize(encode_value, otypes=[np.uint8])(q[:, lane::CODES_PER_BYTE]) << (2 * lane)
    return codes, gamma.numpy()


def int_rows(w, bits=8):
    """Per-row integer codes (unpacked) plus the scale that puts them back on the fp32 axis."""
    top = 2 ** (bits - 1) - 1
    scale = (w.abs().amax(dim=1).clamp(min=1e-12) / top).to(torch.float32)
    q = torch.round(w / scale[:, None]).clamp(-top, top).to(torch.int8).numpy()
    return q, scale.numpy()


def pack_nibbles(q, bits=4):
    """Two codes per byte, low nibble first -- the same layout `trainer/export.py::_int_table` writes."""
    top = 2 ** (bits - 1) - 1
    flat = (q.astype(np.int16) + top).reshape(-1, 2)
    return ((flat[:, 0] | (flat[:, 1] << 4)) & 0xFF).astype(np.uint8)


def load_model(path):
    cfg = read_cfg(path)
    if cfg is None:
        cfg = get("reference").model
    model = TinyLM(cfg)
    load_compressed(path, model)
    return cfg, model.float().state_dict()


def write_norms(cfg, sd, out):
    """The norm vectors in the order the kernel reads them. An rms model stores no bias at all, so its
    slot is filled with zeros: the layout must stay fixed or every later offset shifts."""
    zero = np.zeros(cfg.d, dtype="<f4")
    for layer in range(cfg.layers):
        for ln in ("ln1", "ln2"):
            for p in ("weight", "bias"):
                key = "blocks.%d.%s.%s" % (layer, ln, p)
                out.write(np.asarray(sd.get(key, zero)).astype("<f4").tobytes())
    out.write(sd["lnf.weight"].numpy().astype("<f4").tobytes())
    out.write(np.asarray(sd.get("lnf.bias", zero)).astype("<f4").tobytes())


def build(cfg, sd, state, out, emb_bits=8):
    if emb_bits not in (8, 4):
        raise SystemExit("--emb-bits must be 8 or 4, got %r" % (emb_bits,))
    if emb_bits == 4 and cfg.d % 8:
        raise SystemExit("4-bit embedding needs d divisible by 8, got d=%d" % cfg.d)
    if getattr(cfg, "lowrank", 0):
        raise SystemExit(
            "a lowrank FFN has no wasm form: the kernel reads dense w1/w2, so merge "
            "w1 = ub @ ua and w2 = db @ da into a dense checkpoint before exporting"
        )
    if cfg.pos_enc == "rope" and (cfg.d // cfg.heads) % 2:
        raise SystemExit("rope needs an even head width, got d=%d over %d heads" % (cfg.d, cfg.heads))
    if cfg.pos_enc == "table" and "pos.weight" not in state:
        raise SystemExit("a table model must store pos.weight; this artifact does not")
    out.write(MAGIC)
    # version 4: header version, rms flag present; rope/n_kv (v5) are not written because no shipped model
    # uses rope (export_model refuses it) and the wasm binary on disk speaks v4 at most.
    out.write(struct.pack("<7i", 4, cfg.vocab, cfg.ctx, cfg.d, cfg.layers, cfg.heads, cfg.ffn))
    out.write(
        struct.pack(
            "<5i",
            int(cfg.tied),
            int(cfg.swiglu),
            emb_bits,
            int(cfg.pos_enc == "alibi"),
            int(cfg.norm == "rms"),
        )
    )
    gqa = bool(cfg.n_kv) and cfg.n_kv != cfg.heads
    if gqa and cfg.heads % cfg.n_kv:
        raise SystemExit("heads=%d does not divide into n_kv=%d groups" % (cfg.heads, cfg.n_kv))
    for layer in range(cfg.layers):
        for name in (TERNARY_GQA if gqa else TERNARY):
            key = "blocks.%d.%s.weight" % (layer, name)
            codes, gamma = state[key]
            if name == "w1" and cfg.swiglu:
                # the kernel's w1 is the gate and up rows fused (silu(gate) * up), so the codes are
                # concatenated row-wise and the gammas with them: no re-quantisation, which would
                # recompute every gamma from dequantised weights and scale the rows to 0.63x
                gcodes, ggamma = state["blocks.%d.wg.weight" % layer]
                codes = np.concatenate([gcodes, codes], axis=0)
                gamma = np.concatenate([ggamma, gamma], axis=0)
            out.write(np.ascontiguousarray(codes, dtype=np.uint8).tobytes())
            out.write(gamma.astype("<f4").tobytes())
    # the embedding is written at the width the artifact stores when the caller asks for that width;
    # any other width re-quantises the stored table, which is a measured nats cost, not a free step
    hi, hi_scale = state["emb.weight"]
    if "emb.weight|%d" % emb_bits in state["meta_int8"]:
        blob = hi  # already at the requested width, already packed (4 bits = two nibbles per byte)
    else:
        q, hi_scale = int_rows(sd["emb.weight"], emb_bits)
        blob = q if emb_bits == 8 else pack_nibbles(q, emb_bits)
    out.write(np.ascontiguousarray(blob, dtype=np.uint8).tobytes())
    out.write(hi_scale.astype("<f4").tobytes())
    if cfg.pos_enc == "table":
        pos, pos_scale = state["pos.weight"]
        out.write(np.ascontiguousarray(pos, dtype=np.int8).tobytes())
        out.write(pos_scale.astype("<f4").tobytes())
    write_norms(cfg, sd, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="model_ref_codes.npz")
    ap.add_argument("--out", default="web/model.bin")
    ap.add_argument("--emb-bits", type=int, default=8, choices=(8, 4))
    args = ap.parse_args()
    cfg, sd = load_model(args.src)
    state = stored_state(args.src)
    dst = pathlib.Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as f:
        build(cfg, sd, state, f, args.emb_bits)
    info = {
        "src": args.src,
        "bytes": dst.stat().st_size,
        "emb_bits": args.emb_bits,
        "params": int(sum(v.numel() for v in sd.values())),
        "cfg": cfg.__dict__,
    }
    pathlib.Path(dir_name := str(dst) + ".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("wrote %s: %.2f MiB, %d params taken" % (dir_name, info["bytes"] / 2**20, info["params"]))


if __name__ == "__main__":
    main()
