"""The Cauchy-Schwarz score bound must never sit below a realised score, or a static softmax shift
would silently clip the row it is supposed to bound."""

import numpy as np

from bench.attn_bound import _shift_stats


def test_score_bound_is_never_below_the_realised_maximum():
    rng = np.random.default_rng(0)
    for _ in range(20):
        b, h, t, hd = 1, 2, 16, 8
        qi = rng.integers(-127, 128, (b, h, t, hd)).astype(np.int8)
        ki = rng.integers(-127, 128, (b, h, t, hd)).astype(np.int8)
        sq = rng.uniform(0.01, 0.5, (b, h, t)).astype(np.float32)
        sk = rng.uniform(0.01, 0.5, (b, h, t)).astype(np.float32)
        s_int = np.einsum("bhtd,bhsd->bhts", qi.astype(np.int32), ki.astype(np.int32))
        d_bin, mass = _shift_stats(s_int, qi, ki, sq, sk, hd)
        assert d_bin.min() > -1e-9, d_bin.min()
        # the failure mode is underflow of the whole row: only rows whose static shift stays inside
        # the exponent range keep their mass, which is the criterion the measurement applies
        assert np.all(mass.ravel()[d_bin < 60] > 0)


def test_static_shift_reproduces_the_exact_softmax_when_the_range_allows_it():
    logits = np.array([[-3.0, 0.5, 2.0, -1.0]], dtype=np.float64)
    p_exact = np.exp(logits - logits.max(axis=1, keepdims=True))
    p_exact /= p_exact.sum(axis=1, keepdims=True)
    shift = 4.0  # any constant that keeps the exponents inside the fp64 range
    p_static = np.exp(logits - shift)
    p_static /= p_static.sum(axis=1, keepdims=True)
    assert np.allclose(p_static, p_exact, atol=1e-15)
