"""Batched Newton-Schulz: the same iterates, three launches instead of eighteen per multiplication.

`bench.muon2` measured Newton-Schulz at 0.45 TFLOP/s against this card's 1.88 TFLOP/s cuBLAS fp32 rate.
The arithmetic is not the problem: 18 matrices x 3 matmuls x 5 iterations is 270 small kernels per step,
each one a launch plus a wave-limited GEMM. Matrices of the same shape can be orthogonalised as one
`bmm`, which keeps every matrix's iterate independent (no block structure is involved) and collapses the
launch count by the group size. The tied embedding is grouped on its own, so the prediction is 18 -> 4
launches for the micro rung.

    python -m bench.ns_batch --check     # CPU: batched vs per-matrix agreement, and the launch count
"""

import time

import torch

from trainer.nsbatch import batched


def check():
    from bench.muon2 import newton_schulz  # noqa: PLC0415 - muon2 imports this module at top level

    g = torch.Generator().manual_seed(0)
    shapes = [(256, 256), (768, 256), (1024, 256), (256, 1024), (8192, 256), (256, 256)]
    mats = [torch.randn(*s, generator=g) for s in shapes]
    per = [newton_schulz(m, 5) for m in mats]
    bat = batched(mats, 5)
    worst = max(float((p - q).abs().max()) for p, q in zip(per, bat, strict=True))
    n_shapes = len({tuple(s) for s in shapes})
    print("per-matrix vs batched: max abs diff %.3e over %d matrices" % (worst, len(mats)))
    print("launches per multiplication: %d -> %d" % (len(mats), n_shapes))
    assert worst < 1e-5

    # CPU cost of the two paths, same work
    for name, fn in (("per-matrix", lambda: [newton_schulz(m, 5) for m in mats]),
                     ("batched", lambda: batched(mats, 5))):
        t = time.perf_counter()
        fn()
        print("%-10s %.1f ms on CPU" % (name, 1e3 * (time.perf_counter() - t)))


if __name__ == "__main__":
    import sys

    if "--check" in sys.argv:
        check()
