import pathlib

import numpy as np

from trainer.q158 import (
    cuh_source,
    pack_ternary,
    quantize_ternary,
    unpack_codes,
    unpack_lut_word,
    unpack_ternary,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
CUH = ROOT / "trainer" / "csrc" / "q1_58.cuh"


def test_lut_matches_scalar_unpack_for_all_256_bytes():
    """The device/host LUT contract: byte -> four int8 lanes {-1,0,+1}."""
    for b in range(256):
        lanes = unpack_lut_word(b).astype(np.int16)
        codes = (b >> np.arange(0, 8, 2)) & 3
        expected = np.where(codes == 0, -1, np.where(codes == 2, 1, 0))
        assert lanes.shape == (4,)
        assert (lanes == expected).all(), b


def test_cuh_on_disk_matches_the_generator():
    assert CUH.exists(), "run: python -c \"from trainer.q158 import write_cuh; write_cuh('trainer/csrc/q1_58.cuh')\""
    assert CUH.read_text() == cuh_source(), "q1_58.cuh drifted from build_lut(); regenerate it"


def test_roundtrip_is_exact_on_a_multiple_of_four():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(8, 16)).astype(np.float32)
    packed, gamma = pack_ternary(w)
    back = unpack_ternary(packed, gamma, 16)
    q_ref = np.clip(np.rint(w / np.abs(w).mean(axis=1)[:, None]), -1, 1) * np.abs(w).mean(axis=1)[:, None]
    assert np.allclose(back, q_ref, atol=1e-6)


def test_padding_handles_non_multiple_of_four():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(4, 13)).astype(np.float32)
    packed, gamma = pack_ternary(w)
    assert packed.shape == (4, 4)
    back = unpack_ternary(packed, gamma, 13)
    assert back.shape == (4, 13)


def test_padding_bytes_decode_to_zero_not_garbage():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(2, 6)).astype(np.float32)
    packed, gamma = pack_ternary(w)
    wide = unpack_codes(packed)  # 8 lanes, last two are padding
    assert (wide[:, 6:] == 0).all()


def test_gamma_is_per_row_mean_abs():
    w = np.array([[1.0, -0.5, 0.25, 0.0], [0.5, 0.4, 0.3, 0.2]], dtype=np.float32)
    _, gamma = pack_ternary(w)
    assert np.allclose(gamma, [0.4375, 0.35])


def test_a_ternary_row_keeps_its_own_scale():
    """mean|w| counts the zeros, so a row that is already ternary must not be shrunk and re-clipped."""
    w = np.array([[1.0, -1.0, 0.0, 0.0], [0.5, -0.5, 0.5, 0.0]], dtype=np.float32)
    q, gamma = quantize_ternary(w)
    assert np.allclose(gamma, [1.0, 0.5])
    assert np.allclose(q * gamma[:, None], w)


def test_quantising_twice_is_the_second_time_a_no_op():
    rng = np.random.default_rng(3)
    w = rng.normal(size=(6, 8)).astype(np.float32)
    q, gamma = quantize_ternary(w)
    q2, gamma2 = quantize_ternary(q * gamma[:, None])
    assert (q2 == q).all() and np.allclose(gamma2, gamma)


def test_dx_codes_are_the_transpose_of_the_same_quantisation():
    """The backward must use the SAME signs the forward used, not a re-quantisation."""
    from trainer.q158 import pack_ternary_dx, quantize_ternary

    rng = np.random.default_rng(7)
    w = rng.normal(size=(12, 8)).astype(np.float32)
    q, gamma = quantize_ternary(w)
    codes_t, gamma_t = pack_ternary_dx(w)
    assert codes_t.shape == (8, 3)  # (cols, ceil(rows/4))
    assert np.allclose(gamma, gamma_t)
    back = unpack_codes(codes_t)[:, :12].T  # un-transpose
    assert (back == q).all()


def test_pack_codes_pads_with_zero_value():
    from trainer.q158 import pack_codes

    codes = pack_codes(np.array([[1, -1, 0]], dtype=np.int8))
    assert codes.shape == (1, 1)
    assert (unpack_codes(codes) == np.array([[1, -1, 0, 0]], dtype=np.int8)).all()


def test_bitcos_round_trip_is_exact():
    """The zero-mask layout must return the same code bytes, including the padding lane."""
    import numpy as np

    from trainer.q158 import pack_bitcos, pack_codes, unpack_bitcos
    rng = np.random.default_rng(11)
    q = rng.integers(-1, 2, (7, 13)).astype(np.int8)
    q[0] = 0                       # an all-zero row
    q[1] = 1                       # an all-one row
    codes = pack_codes(q)
    assert np.array_equal(unpack_bitcos(pack_bitcos(codes)), codes)


def test_bitcos_beats_two_bit_only_after_compression_on_sparse_rows():
    """Why it is not shipped: the layout is larger raw and only ties after deflate."""
    import zlib

    import numpy as np

    from trainer.q158 import pack_bitcos, pack_codes
    rng = np.random.default_rng(5)
    q = np.where(rng.random((512, 512)) < 0.34, 0, rng.choice([-1, 1], (512, 512))).astype(np.int8)
    codes = pack_codes(q)
    bc = pack_bitcos(codes)
    assert bc.size < codes.size                      # 1 bit mask + signs is smaller than 2 bits
    raw_gain = 1 - bc.size / codes.size
    comp_gain = 1 - len(zlib.compress(bc.tobytes(), 6)) / len(zlib.compress(codes.tobytes(), 6))
    assert raw_gain > 0.15 and abs(comp_gain) < 0.1   # after deflate the two layouts are within 10%
