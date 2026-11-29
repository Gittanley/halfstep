"""The ternary row scale is co-adapted with the codes: weight-MSE optimality is not loss optimality.

Measured on `ck.pt-090000.pt`'s ternary block matrices, held-out on `data/shards_valid` (CPU, no training):

    rule        relMSE   held-out nats
    masters        -     6.90360        (un-damped: the network learned at the ternary scale)
    mean|w|     0.3394   1.53517        <- what the exporter uses, and the shipped artifact scores 1.5050 here
    least-sq    0.2853   3.45434        <- exact per-row MSE minimiser for the SAME codes: +1.92 nats

The scale is not an export-time free parameter. With codes fixed, a row's gamma multiplies that row's whole
contribution, and the trained network is balanced against exactly the gamma QAT gave it; minimising weight
error moves the forward off that balance. So `bench/quant_axes.py`'s relMSE ordering must never be read as a
nats ordering, and `bench/alloc.py`-style pricing may not be applied to quantiser scale axes.
"""

import numpy as np

from bench.quant_scale import ls_scale
from trainer.q158 import quantize_ternary


def _rel_mse(w, q, gamma):
    deq = q * np.asarray(gamma, dtype=np.float64).reshape(-1, 1)
    return float(((w - deq) ** 2).mean() / (w**2).mean())


def test_the_least_squares_scale_is_the_mse_minimiser_and_keeps_the_codes():
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((6, 96)) * 0.03).astype(np.float32)
    q, gamma = quantize_ternary(w)
    ls = ls_scale(w, q)
    assert _rel_mse(w.astype(np.float64), q, ls) < _rel_mse(w.astype(np.float64), q, gamma)
    # a scale below the optimum on both sides must be worse: the closed form is a real minimum
    for mult in (0.8, 1.2):
        assert _rel_mse(w.astype(np.float64), q, ls * mult) > _rel_mse(w.astype(np.float64), q, ls)


def test_the_least_squares_scale_leaves_zero_rows_alone():
    w = np.zeros((3, 32), dtype=np.float32)
    w[1] = 0.02
    q, gamma = quantize_ternary(w)
    ls = ls_scale(w, q)
    assert ls[0] == 0.0 and ls[2] == 0.0
    assert ls[1] > 0.0
