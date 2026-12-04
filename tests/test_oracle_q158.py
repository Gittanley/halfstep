"""Differential oracle for trainer/q158.py: bit-level pure-python reference vs the vectorised codec.

The reference is written from the PACKING SPEC (four 2-bit codes per byte, lane i at bits 2i, decode
table {-1:0, 0:1, +1:2, reserved:3}), never by calling the module under test, so a lane-order, shift or
padding mistake shows up as an equality failure instead of agreeing with itself.
"""

import os

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trainer import q158

# One knob so a mutation run can cut the example budget: HYP_MAX=30 pytest ...
MAX = int(os.environ.get("HYP_MAX", "0")) or 400

SPEC = {-1: 0, 0: 1, 1: 2}  # weight -> 2-bit code
SPEC_DECODE = {0: -1, 1: 0, 2: 1, 3: 0}


def ref_pack(mat):
    """(rows, cols) of {-1,0,+1} -> list of byte rows, lane i at bits 2i."""
    rows = []
    for row in mat:
        codes = [SPEC[int(v)] for v in row]
        while len(codes) % 4:  # padding is code 1 (weight 0), per pack_codes
            codes.append(1)
        out = []
        for k in range(0, len(codes), 4):
            b = 0
            for lane in range(4):
                b |= codes[k + lane] << (2 * lane)
            out.append(b)
        rows.append(out)
    return np.array(rows, dtype=np.uint8)


def ref_unpack(codes):
    """(rows, nbytes) -> flat list of decoded weights, 4 per byte, low lane first."""
    out = []
    for row in codes:
        for b in row:
            for lane in range(4):
                out.append(SPEC_DECODE[(int(b) >> (2 * lane)) & 3])
    return out


def ref_lut_word(byte):
    """The __dp4a word: four int8 lanes packed little-endian."""
    word = 0
    for lane in range(4):
        code = (byte >> (2 * lane)) & 3
        word |= (SPEC_DECODE[code] & 0xFF) << (8 * lane)
    return np.frombuffer(np.uint32(word).tobytes(), dtype=np.int8).tolist()


TERNARY = st.integers(-1, 1)


@settings(max_examples=MAX, deadline=None)
@given(
    rows=st.integers(1, 5),
    cols=st.integers(1, 40),
    data=st.data(),
)
def test_pack_codes_matches_the_bit_layout(rows, cols, data):
    mat = np.array([[data.draw(TERNARY) for _ in range(cols)] for _ in range(rows)], dtype=np.int8)
    got = q158.pack_codes(mat)
    assert got.tobytes() == ref_pack(mat).tobytes(), (mat.shape, got, ref_pack(mat))
    assert q158.unpack_codes(got).ravel()[:, None].size == got.size * 4
    flat = q158.unpack_codes(got)[:, :cols].ravel().tolist()
    assert flat == [v for row in mat for v in row]


@settings(max_examples=MAX * 5, deadline=None)
@given(byte=st.integers(0, 255))
def test_lut_path_equals_the_lane_decoder(byte):
    assert q158.unpack_lut_word(byte).tolist() == ref_unpack(np.array([[byte]], np.uint8))


@settings(max_examples=MAX * 5, deadline=None)
@given(byte=st.integers(0, 255))
def test_generated_lut_word_equals_the_spec(byte):
    assert int(q158.build_lut()[byte]) == int(
        np.frombuffer(np.array(ref_lut_word(byte), np.int8).tobytes(), dtype=np.uint32)[0]
    )


@settings(max_examples=MAX, deadline=None)
@given(rows=st.integers(1, 4), cols=st.integers(1, 24), data=st.data())
def test_bitcos_round_trip_returns_the_same_code_bytes(rows, cols, data):
    mat = np.array([[data.draw(TERNARY) for _ in range(cols)] for _ in range(rows)], dtype=np.int8)
    packed = q158.pack_codes(mat)
    blob = q158.pack_bitcos(packed)
    assert q158.unpack_bitcos(blob).tobytes() == packed.tobytes()
    # the blob is smaller than the 2-bit layout whenever zeros are common, and never larger by much
    assert len(blob) <= packed.size + 8 + (packed.size * 4 + 7) // 8 + 8


@settings(max_examples=MAX, deadline=None)
@given(rows=st.integers(1, 4), cols=st.integers(1, 20), data=st.data())
def test_quantised_codes_are_ternary_and_inside_half_a_scale(rows, cols, data):
    w = np.array(
        [
            [data.draw(st.floats(-4, 4, allow_nan=False, allow_infinity=False)) for _ in range(cols)]
            for _ in range(rows)
        ],
        dtype=np.float32,
    )
    q, gamma = q158.quantize_ternary(w)
    assert set(np.unique(q).tolist()) <= {-1, 0, 1}
    assert np.all(gamma > 0)
    # a weight whose magnitude is below the scale quantises to 0 or +-gamma, never further
    recon = q.astype(np.float32) * gamma[:, None]
    err = np.abs(recon - w)
    inside = np.abs(w) <= gamma[:, None]
    bound = np.broadcast_to(gamma[:, None], w.shape)
    assert np.all(err[inside] <= bound[inside] * 0.5 + 1e-6)


def test_already_ternary_rows_keep_their_own_scale():
    w = np.array([[0.0, 0.75, 0.0, -0.75], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    q, gamma = q158.quantize_ternary(w)
    assert gamma[0] == pytest.approx(0.75), gamma
    assert q[0].tolist() == [0, 1, 0, -1]


def test_pack_ternary_dx_is_the_transposed_pack():
    w = np.array([[0.5, -0.5, 0.0], [0.25, 0.0, -0.75]], dtype=np.float32)
    codes, gamma = q158.pack_ternary(w)
    codes_t, gamma_t = q158.pack_ternary_dx(w)
    assert gamma_t.tobytes() == gamma.tobytes()
    q, _ = q158.quantize_ternary(w)
    assert codes_t.tobytes() == q158.pack_codes(q.T).tobytes()


def test_rejects_a_non_matrix():
    with pytest.raises(ValueError):
        q158.pack_codes(np.zeros(3, np.int8))
    with pytest.raises(ValueError):
        q158.quantize_ternary(np.zeros(3, np.float32))
