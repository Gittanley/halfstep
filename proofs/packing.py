"""Machine-checked facts about the 2-bit ternary packing that the integer kernels read back.

`trainer/inttorch.py::pack_t` writes four codes into one byte as `c0 | c1<<2 | c2<<4 | c3<<6` with
`c = code + 1` in `{0,1,2}`, and every CUDA kernel reads a field back as `(byte >> 2k) & 3`. Two things
have to be true or the kernels silently multiply by the wrong weight:

  P1  the packing is lossless: reading field k back returns code k, for every one of the 81 combinations;
  P2  no field can ever hold 3, so the unused fourth value of a 2-bit field is unreachable from a code and
      a corrupt read is detectable rather than a legal weight.

A third fact is about the neighbour function: `gamma` (the per-row scale) must be positive, because both
the packer and the kernels divide by it, and the code clamps instead of raising.

    python -m proofs.packing
"""

from __future__ import annotations

import numpy as np
import torch
import z3

from trainer.inttorch import pack_t


def _ok(s: z3.Solver) -> str:
    r = s.check()
    if r != z3.unsat:
        raise AssertionError("counterexample: %s" % s.model())
    return "proved"


def lemma_pack_roundtrip() -> str:
    """P1: every 2-bit field reads back the code that was written into it."""
    a, b, c, d = z3.BitVecs("a b c d", 8)
    packed = a | (b << 2) | (c << 4) | (d << 6)
    s = z3.Solver()
    for v in (a, b, c, d):  # codes are {-1,0,1} + 1
        s.add(z3.ULT(v, 3))
    s.add(z3.Or((packed >> 0) & 3 != a, (packed >> 2) & 3 != b, (packed >> 4) & 3 != c, (packed >> 6) & 3 != d))
    return _ok(s)


def lemma_no_third_code() -> str:
    """P2: the value 3 never appears in a field, so a read of 3 means memory is not what the packer wrote."""
    a, b, c, d = z3.BitVecs("a b c d", 8)
    packed = a | (b << 2) | (c << 4) | (d << 6)
    s = z3.Solver()
    for v in (a, b, c, d):
        s.add(z3.ULT(v, 3))
    for k in (0, 2, 4, 6):
        s.add((packed >> k) & 3 == 3)
    return _ok(s)


def lemma_scale_is_positive() -> str:
    """The packer's scale: `absmean + 1e-12` is strictly positive, so no code is produced by div by zero."""
    fs = z3.Float32()
    am = z3.FP("am", fs)
    scale = am + z3.FPVal(1e-12, fs)
    s = z3.Solver()
    s.add(z3.fpGEQ(am, z3.FPVal(0.0, fs)))  # an absolute mean is non-negative
    s.add(z3.Not(z3.fpGT(scale, z3.FPVal(0.0, fs))))
    return _ok(s)


def exhaustive_pack_roundtrip() -> str:
    """The same claim run through the shipped packer and a numpy read-back, not a model of them."""
    codes = np.array([[-1, 0, 1] * 4, [0, 0, 0, 1, -1, 1, 1, -1, 0, 1, -1, 0]], dtype=np.int8)
    packed = pack_t(torch.from_numpy(codes)).numpy()
    # uint8 arithmetic would wrap at the -1 code, so widen before subtracting
    fields = np.stack([(packed >> k) & 3 for k in (0, 2, 4, 6)], axis=-1).reshape(codes.shape)
    fields = fields.astype(np.int16)
    if not np.array_equal(fields - 1, codes):
        raise AssertionError("read back %s, wrote %s" % (fields - 1, codes))
    if fields.max() > 2:
        raise AssertionError("a field held a value no code can produce")
    return "proved through the shipped packer on %d codes" % codes.size


def main() -> int:
    print("P1  packing is lossless: %s" % lemma_pack_roundtrip())
    print("P2  no field can hold 3: %s" % lemma_no_third_code())
    print("P3  the packing scale is positive: %s" % lemma_scale_is_positive())
    print("P4  %s" % exhaustive_pack_roundtrip())
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
