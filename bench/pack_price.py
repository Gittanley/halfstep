"""bench/pack_price.py -- what each ternary packing scheme costs on the shipped codes.

The candidates are cheap to price and expensive to build, so price them on the real artifact before
writing a packer: 2-bit (shipped), base-243 (5 trits/byte, 1.585 b/w), BITCOS (1-bit zero mask plus one
sign bit per nonzero), and 3:4 structured sparsity (1.25 b/w, needs a training constraint so it is a
bound only). Each is measured RAW and after zlib, per tensor and in the file's own layout, because
savez_compressed deflates every array separately -- a concatenated stream flatters any layout by
sharing a window across tensors.

This prints prices, not verdicts; the verdicts are in docs/MEASURED.md.
"""

import math
import zlib

import numpy as np

from trainer.q158 import pack_bitcos, unpack_bitcos, unpack_codes

ART = "model_ref_codes.npz"


def code_entropy(p):
    """Bits per weight of a symmetric ternary code with zero fraction p: -p*log2 p - (1-p)*log2((1-p)/2).

    Read off ONE measured number, the zero fraction, and it reproduces the measured entropy bound exactly
    (p = 0.342 -> 1.5847 bits/weight -> 0.1981 bytes/param). It is also nearly flat in p, which is why no
    amount of pushing weights toward zero makes a ternary table smaller.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"zero fraction must be strictly between 0 and 1, got {p}")
    return -p * math.log2(p) - (1.0 - p) * math.log2((1.0 - p) / 2.0)


def codes_of(path=ART):
    """Every ternary tensor in the artifact, as its own 2-bit code byte array."""
    z = np.load(path)
    return [z[str(n)] for n in z["meta_ternary"]]


def base243(q):
    """5 ternary codes per byte: one uint8 per 5 codes, value = sum (v+1) * 3**i."""
    v = q.astype(np.uint32) + 1
    pad = (-len(v)) % 5
    if pad:
        v = np.concatenate([v, np.ones(pad, np.uint32)])
    g = v.reshape(-1, 5)
    return (g[:, 0] + 3 * g[:, 1] + 9 * g[:, 2] + 27 * g[:, 3] + 81 * g[:, 4]).astype(np.uint8).tobytes()


def main():
    arrays = codes_of()
    q = np.concatenate([unpack_codes(a).reshape(-1) for a in arrays])
    n = q.size
    p = np.array([float((q == 0).mean()), float((q > 0).mean()), float((q < 0).mean())])
    h = float(-(p * np.log2(np.maximum(p, 1e-12))).sum())
    nz = 1.0 - p[0]
    def enc_2bit(a):
        return a.tobytes()

    def enc_b243(a):
        return base243(unpack_codes(a).reshape(-1))

    def enc_bitcos(a):
        return pack_bitcos(a).tobytes()

    tot = {}
    for name, enc in (("2-bit", enc_2bit), ("base-243", enc_b243), ("BITCOS", enc_bitcos)):
        blobs = [enc(a) for a in arrays]
        tot[name] = (sum(len(b) for b in blobs), sum(len(zlib.compress(b, 6)) for b in blobs))
    print(
        "%d tensors, %d weights, %.1f%% zeros, H0 = %.4f bits/weight (p = %s)"
        % (len(arrays), n, 100 * p[0], h, np.round(p, 4))
    )
    print("%-10s %12s %12s %12s %12s" % ("layout", "raw B/param", "zlib B/param", "raw b/w", "zlib b/w"))
    for name, (raw, comp) in tot.items():
        print("%-10s %12.4f %12.4f %12.4f %12.4f" % (name, raw / n, comp / n, 8 * raw / n, 8 * comp / n))
    print("%-10s %12.4f %12s %12.4f %12s" % ("H0 bound", h / 8, "-", h, "-"))
    print("%-10s %12.4f %12s %12.4f %12s" % ("1.25 b/w 3:4", 1.25 / 8, "-", 1.25, "-"))
    print(
        "BITCOS raw is 1 + %.3f sign bits = %.3f b/w; the file already deflates to %.3f b/w"
        % (nz, 1 + nz, 8 * tot["2-bit"][1] / n)
    )
    # a round trip is the only proof a layout is lossless on this data
    bad = [
        i
        for i, a in enumerate(arrays)
        if not np.array_equal(unpack_bitcos(pack_bitcos(a)), a)
    ]
    print("BITCOS round-trip mismatches: %d" % len(bad))


if __name__ == "__main__":
    main()
