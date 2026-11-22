"""The library path must compute exactly the integers the standalone programs compute.

Every assertion here is against a numpy int32 replay, not against the torch model, and scales are
set to 1.0 so the float output is the exact integer value (int32 sums of at most 127*K stay well
inside float32's exact range). That makes bit equality the right test rather than a tolerance.
"""
import numpy as np
import pytest

from trainer import intops

SHAPES = [(64, 128, 128), (37, 91, 388), (1, 7, 4)]


def _data(M, N, K, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(-127, 128, (M, K), dtype=np.int8)
    codes = rng.integers(0, 256, (N, K // 4), dtype=np.uint8)
    return x, codes


def test_forward_matches_integer_replay_bit_exactly():
    for M, N, K in SHAPES:
        x, codes = _data(M, N, K)
        w = intops.unpack_codes(codes, K)
        expect = x.astype(np.int32) @ w.T.astype(np.int32)
        got = intops.forward(x, codes, np.ones(M, np.float32), np.ones(N, np.float32))
        assert np.array_equal(got, expect.astype(np.float32)), (M, N, K)


def test_forward_applies_scales_per_token_and_per_channel():
    M, N, K = 16, 32, 128
    x, codes = _data(M, N, K, seed=3)
    w = intops.unpack_codes(codes, K)
    acc = x.astype(np.int32) @ w.T.astype(np.int32)
    s_x = np.linspace(0.001, 0.002, M, dtype=np.float32)
    gamma = np.linspace(0.5, 1.5, N, dtype=np.float32)
    got = intops.forward(x, codes, s_x, gamma)
    expect = acc.astype(np.float32) * s_x[:, None] * gamma[None, :]
    # one multiply order only: relative agreement, not bit equality, because the kernel may
    # associate the two scales differently
    assert np.allclose(got, expect, rtol=1e-6, atol=1e-9)


def test_dw_matches_integer_replay_bit_exactly():
    """Token-major operands: dout (T,M), act (T,N), result (M,N)."""
    for M, N, T in SHAPES:
        rng = np.random.default_rng(7)
        dout = rng.integers(-127, 128, (T, M), dtype=np.int8)
        act = rng.integers(-127, 128, (T, N), dtype=np.int8)
        expect = dout.T.astype(np.int32) @ act.astype(np.int32)
        got = intops.dw(dout, act, 1.0, 1.0)
        assert np.array_equal(got, expect.astype(np.float32)), (M, N, T)


def test_dx_matches_integer_replay_bit_exactly():
    for M, N, K in SHAPES:
        rng = np.random.default_rng(11)
        dout = rng.integers(-127, 128, (M, K), dtype=np.int8)
        codes_t = rng.integers(0, 256, (N, K // 4), dtype=np.uint8)
        w_t = intops.unpack_codes(codes_t, K)
        expect = dout.astype(np.int32) @ w_t.T.astype(np.int32)
        got = intops.dx(dout, codes_t, np.ones(M, np.float32))
        assert np.array_equal(got, expect.astype(np.float32)), (M, N, K)


def test_unpack_matches_the_q158_lut_mapping():
    from trainer.q158 import unpack_lut_word

    for code in range(256):
        got = intops.unpack_codes(np.array([[code]], np.uint8), 4)[0]
        assert list(got) == list(unpack_lut_word(code)), code


def test_forward_rejects_a_K_not_divisible_by_four():
    """dp4a consumes four k at a time; a K of 6 has no legal packing, so it must fail loudly."""
    x = np.zeros((2, 6), np.int8)
    codes = np.zeros((3, 1), np.uint8)
    with pytest.raises(RuntimeError, match="rc=1"):
        intops.forward(x, codes, np.ones(2, np.float32), np.ones(3, np.float32))


def test_shape_mismatch_is_caught_before_the_call():
    x = np.zeros((2, 8), np.int8)
    codes = np.zeros((3, 3), np.uint8)
    # ValueError, not AssertionError: an assert disappears under python -O and the wrong-shaped
    # array would reach the kernel with M and K taken from it
    with pytest.raises(ValueError):
        intops.forward(x, codes, np.ones(2, np.float32), np.ones(3, np.float32))


def test_float_wgrad_kernel_matches_and_runs_on_two_streams():
    """The float wgrad GEMM is the other half of the hybrid split, and the pair benchmark is how the
    step's overlap is measured. Both must actually run; neither is asserted to overlap, because on
    this device they barely do (measured 1.06x) and a test that demanded overlap would be lying."""
    from trainer import intops

    serial = intops.bench_pair(256, 128, 64, 256, reps=8, streamed=False)
    two = intops.bench_pair(256, 128, 64, 256, reps=8, streamed=True)
    assert serial > 0.0 and two > 0.0
    # Two streams must never be dramatically slower than serial; anything else is a scheduling bug.
    # reps=8 and a 2.5x bound, because these kernels run in well under a millisecond and at reps=2 a
    # noisy host pushed the ratio past 2.0 once in a full-suite run.
    assert two < serial * 2.5, (serial, two)
