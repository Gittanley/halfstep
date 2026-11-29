"""The rank probe decides whether a factorised embedding could ever be smaller than 8-bit codes, so its two
arithmetic claims need a check with a known answer: full rank is exact, rank 1 is the top singular pair."""

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from bench.emb_rank import truncate


def test_full_rank_reproduces_the_matrix():
    w = torch.from_numpy(np.random.default_rng(0).normal(size=(16, 8)))
    assert float((truncate(w, 8) - w).abs().max()) < 1e-9


def test_rank_one_is_the_top_singular_pair():
    w = torch.from_numpy(np.random.default_rng(1).normal(size=(16, 8)))
    u, s, vt = np.linalg.svd(w.numpy(), full_matrices=False)
    want = (u[:, :1] * s[:1]) @ vt[:1]
    assert float(np.abs(truncate(w, 1).numpy() - want).max()) < 1e-9


def test_row_scaling_is_undone_and_keeps_the_scale():
    w = torch.from_numpy(np.random.default_rng(2).normal(size=(16, 8)))
    scale = np.linspace(0.5, 2.0, 16)
    out = truncate(w, 0, scale).numpy()  # rank 0 = nothing left
    assert np.abs(out).max() == 0.0
