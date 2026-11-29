"""What a byte of the artifact costs: nats per MiB freed, per tensor group.

The artifact is stored as uint8 codes plus float scales, so the byte count is a function of the code width,
not of the weight precision. This tool asks the pricing question the four levers need: if I drop tensor
group g from 8 to b bits, how many MiB does the file lose, and what does the forward error say it costs?

Cost model: `bench/quant_damage.py` measured ~0.6 nats per unit relative MSE up to rel MSE 0.11 (and 4x
steeper past it), so nats(b) = 0.6 * relMSE(b). Bytes are measured on the real array, zlib-9, the way
`trainer/export.py` writes them. Recorded nats are quoted where the table exists, so the model can be
checked rather than trusted.
"""

from __future__ import annotations

import zlib

import numpy as np
import torch

from bench.quant_damage import MEASURED_DELTA, stats

NATS_PER_RELMSE = 0.6
GROUPS = ("emb.weight", "pos.weight")


def coded_bytes(w, bits):
    """Bytes the exporter spends: 4 ternary codes or 2 nibbles per byte, plus one fp32 scale per row."""
    if bits <= 2:
        # trainer/export.py::_layer_state: 4 ternary codes per uint8
        gamma = np.abs(w).mean(axis=1, keepdims=True)  # trainer/export.py ternarises against the row gamma
        code = np.clip(np.round(w / gamma), -1, 1).astype(np.int8)
        q = (code[:, 0::4] + 1).astype(np.uint8)  # 0..2, 2 bits per code, 4 codes per byte
        for i in range(1, 4):
            q |= (code[:, i::4] + 1).astype(np.uint8) << (2 * i)
    else:
        top = 2 ** (bits - 1) - 1
        q = np.round(w / (np.abs(w).max(axis=1, keepdims=True) / top)).clip(-top, top).astype(np.int8)
        if bits <= 4:
            u = (q + top).astype(np.uint8)
            q = (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8)
    scale = np.abs(w).max(axis=1, keepdims=True).astype(np.float32)
    payload = q.tobytes() + scale.tobytes()
    return len(zlib.compress(payload, 9))


def price(w, bits, recorded=None):
    _mse, rel, _snr = stats(w, bits)
    nats = NATS_PER_RELMSE * rel
    return nats, rel, recorded


def main():
    sd = torch.load("ck.pt-090000.pt", map_location="cpu", weights_only=False)
    arrays = {}
    for k, v in sd["model"].items():
        if k.endswith(".weight") and v.ndim == 2:
            arrays[k] = v.detach().cpu().numpy().astype(np.float64)
    print("arrays: %d, %.2f MiB fp32" % (len(arrays), sum(a.nbytes for a in arrays.values()) / 2**20))
    for g in GROUPS:
        w = arrays[g]
        base = coded_bytes(w, 8)
        print("\n%s %r  8-bit coded %.2f MiB" % (g, tuple(w.shape), base / 2**20))
        print("| bits | coded MiB | MiB freed | relMSE | nats pred | nats recorded | nats/MiB |")
        for bits in (8, 6, 4, 3, 2):
            cb = coded_bytes(w, bits)
            nats, rel, rec = price(w, bits, MEASURED_DELTA.get(bits) if g == "emb.weight" else None)
            freed = (base - cb) / 2**20
            pm = nats / freed if freed > 1e-9 else float("nan")
            print(
                "| %d | %.3f | %.3f | %.3e | %.4f | %s | %s |"
                % (
                    bits,
                    cb / 2**20,
                    freed,
                    rel,
                    nats,
                    "--" if rec is None else "%+.4f" % rec,
                    "%.3f" % pm if np.isfinite(pm) else "--",
                )
            )
    # the shipped layout: embedding and position table int8, every block weight ternary-packed
    shipped = sum(coded_bytes(a, 8 if k in GROUPS else 2) for k, a in arrays.items())
    print("\nshipped layout (emb+pos int8, blocks ternary-packed): %.2f MiB, the file is 7.45 MiB" % (shipped / 2**20))
    for bits in (6, 4, 3):
        alt = sum(coded_bytes(a, bits if k in GROUPS else 2) for k, a in arrays.items())
        nats = sum(NATS_PER_RELMSE * stats(a, bits)[1] for k, a in arrays.items() if k in GROUPS)
        freed = (shipped - alt) / 2**20
        print("  emb+pos at %d bits: %.2f MiB freed for +%.4f nats = %.3f nats/MiB" % (bits, freed, nats, nats / freed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
