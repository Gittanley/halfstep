"""Batched Newton-Schulz: the same iterates, three launches instead of eighteen per multiplication.

`bench.muon2` measured Newton-Schulz at 0.45 TFLOP/s against this card's 1.88 TFLOP/s cuBLAS fp32 rate.
The arithmetic is not the problem: 18 matrices x 3 matmuls x 5 iterations is 270 small kernels per step,
each one a launch plus a wave-limited GEMM. Matrices of the same shape can be orthogonalised as one
`bmm`, which keeps every matrix's iterate independent (no block structure is involved) and collapses the
launch count by the group size.

Lives in `trainer/` rather than `bench/` because the shipped optimizer uses it: `trainer/loop.py::Muon`
takes the batched path when `batch_ns` is set, and `bench/ns_batch.py` is the check harness.
"""

from __future__ import annotations

import torch


def batched(tensors: list[torch.Tensor], steps: int = 5, coefs: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)):
    """Orthogonalise a list of 2-D tensors, one `bmm` per distinct shape."""
    a, b, c = coefs
    out = [None] * len(tensors)
    groups: dict[tuple[int, int], list[int]] = {}
    for i, t in enumerate(tensors):
        groups.setdefault(tuple(t.shape), []).append(i)
    for shape, idx in groups.items():
        m, n = shape
        transposed = m > n
        x = torch.stack([tensors[i].float().T if transposed else tensors[i].float() for i in idx])
        x = x / (x.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
        for _ in range(steps):
            aa = x @ x.transpose(1, 2)
            x = a * x + (b * aa + c * (aa @ aa)) @ x
        for k, i in enumerate(idx):
            out[i] = (x[k].T if transposed else x[k]).to(tensors[i].dtype)
    return out
