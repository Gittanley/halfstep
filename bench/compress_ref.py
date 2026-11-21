"""Compression ladder measured on the trained reference model, not on a toy.

Reports per format: bytes on disk, bytes per parameter, and weight error against the fp32 masters.
Weight error is sum|err| / sum|w|, the metric bench/quant_error.py uses, so numbers stay comparable.
1-D tensors (norm scales) stay fp32 in every format: they are 0.0% of the parameters and quantising
them buys nothing.

CPU only. Run: python -m bench.compress_ref ck2.pt
"""
import os
import sys
import tempfile

import numpy as np

from trainer.configs import get
from trainer.loop import load_ckpt
from trainer.model import TinyLM
from trainer.q158 import DECODE, pack_ternary
from trainer.quant import quantize_tensor


def _decode_codes(codes, gamma, shape):
    q = np.empty(shape, np.int8)
    for lane in range(4):
        part = q[:, lane::4]
        q[:, lane::4] = DECODE[(codes >> (2 * lane)) & 3][:, :part.shape[1]]
    return q.astype(np.float32) * gamma[:, None]


def rows_of(model):
    for name, p in model.named_parameters():
        yield name, p.detach().cpu().float().numpy()


def measure(model, enc, params):
    """Bytes on disk and weight error for one encoding of the whole model."""
    arrays, err, tot = {}, 0.0, 0.0
    hist = np.zeros(4, np.int64)
    for name, w in rows_of(model):
        if w.ndim == 1:
            arrays[name] = w          # stored exactly, so it contributes no error
            tot += float(np.abs(w).sum())
            continue
        if enc == "fp32":
            arrays[name] = w
            got = w
        elif enc == "fp16":
            arrays[name] = w.astype(np.float16)
            got = arrays[name].astype(np.float32)
        elif enc == "int8":
            q, scale = quantize_tensor(w)
            arrays[name] = q
            got = q.astype(np.float32) * scale
        else:
            codes, gamma = pack_ternary(w)
            arrays[name] = codes
            arrays[name + "/gamma"] = gamma
            got = _decode_codes(codes, gamma, w.shape)
        err += float(np.abs(got - w).sum())
        tot += float(np.abs(w).sum())
        if enc == "ternary":
            for lane in range(4):
                hist += np.bincount(((codes >> (2 * lane)) & 3).ravel(), minlength=4)

    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        np.savez_compressed(f.name, **arrays)
        size = os.path.getsize(f.name)
    os.unlink(f.name)
    bits = None
    if enc == "ternary":
        n = hist.sum()
        pr = hist[hist > 0] / n
        # -sum p log2 p over the 3 used symbols, plus one fp32 gamma per row
        bits = (-(pr * np.log2(pr)).sum() * n + 32 * hist.size) / params
    return size, size / params, 100.0 * err / tot, bits


def main(ckpt="ck2.pt"):
    model = TinyLM(get("reference").model)
    load_ckpt(ckpt, model)
    params = sum(p.numel() for p in model.parameters())
    print("checkpoint %s | %d params | 1-D tensors stay fp32" % (ckpt, params))
    print("%-10s %10s %12s %12s" % ("format", "MB", "bytes/param", "weight MRE"))
    for enc in ("fp32", "fp16", "int8", "ternary"):
        size, bpp, rel, bits = measure(model, enc, params)
        note = "" if bits is None else "   entropy floor %.2f bytes/param (%.1f MB)" % (
            bits / 8, bits * params / 8 / 2 ** 20)
        print("%-10s %10.2f %12.3f %11.1f%%%s" % (enc, size / 2 ** 20, bpp, rel, note))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "ck2.pt")
