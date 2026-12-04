"""Differential oracles for the two ternary packers that must agree byte for byte.

`trainer/q158.py::pack_codes` (numpy, used by the CUDA/dp4a path and the artifacts) and
`wasm/export_model.py::ternary_codes` (python-lane loop, used by the wasm binary) implement the same
2-bit layout twice. Nothing pinned them to each other, so a lane-order or code-table slip in one would
ship weights the other disagrees with; the mutation run left `encode_value` unconstrained.

The spec: lane i of a byte holds code 2i bits up, code = {-1: 0, 0: 1, +1: 2}, and DECODE maps the
codes back to {-1, 0, +1}.
"""

import os

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from trainer.q158 import CODES_PER_BYTE, DECODE, encode_value, pack_codes, unpack_codes
from wasm.export_model import ternary_codes

MAX = int(os.environ.get("HYP_MAX", "0")) or 300

SPEC = {-1: 0, 0: 1, 1: 2}


# exactly representable ternary matrices: rounding w/gamma for these is exact, so the two packers see
# the same codes and any remaining difference is a packing bug, not a quantiser tie
def ternary_matrix(rows, cols, seed):
    """Codes at UNIT magnitude, so mean|w| is in (0, 1] and w/gamma rounds back to the same codes."""
    g = np.random.default_rng(seed)
    return g.integers(-1, 2, size=(rows, cols)).astype(np.int8)


def test_encode_value_matches_the_spec():
    for v, code in SPEC.items():
        assert encode_value(v) == code
        assert int(DECODE[encode_value(v)]) == v


def test_encode_value_refuses_a_value_outside_the_alphabet():
    with pytest.raises(KeyError):
        encode_value(2)


@given(
    rows=st.integers(1, 6),
    lanes=st.integers(1, 12),
    seed=st.integers(0, 9999),
)
@settings(max_examples=MAX, deadline=None)
def test_the_wasm_packer_agrees_with_the_numpy_packer(rows, lanes, seed):
    """Two independent implementations of the same layout must emit identical bytes."""
    q = ternary_matrix(rows, lanes * CODES_PER_BYTE, seed)
    w = torch.from_numpy(q.astype(np.float32))
    wasm_codes, wasm_gamma = ternary_codes(w)
    want_gamma = w.abs().mean(dim=1).clamp(min=1e-12).numpy()
    assert np.allclose(wasm_gamma, want_gamma), "the exporter's row scale must be mean|w|"
    # every nonzero magnitude is equal, so w/gamma rounds to +-1 and the exporter's own quantiser
    # reproduces `q` exactly; what must then match is the BYTE layout of the two packers
    assert np.array_equal(wasm_codes, pack_codes(q)), "wasm and numpy packers disagree"
    assert np.array_equal(unpack_codes(wasm_codes), q), "wasm bytes do not decode to the codes"


def test_a_padded_row_pads_with_code_one():
    """Padding must be a zero code, so a padded lane adds nothing to the dp4a accumulation."""
    q = np.array([[-1, 0, 1]], dtype=np.int8)  # 3 columns -> 1 padding lane
    packed = pack_codes(q)
    assert unpack_codes(packed)[0].tolist() == [-1, 0, 1, 0], "padding lane must decode to zero"


def test_the_layout_is_lane_zero_at_the_low_bits():
    """A single +1 in lane k sets 0b10 at bit 2k; every other lane is a zero code (0b01) there."""
    for lane in range(CODES_PER_BYTE):
        q = np.zeros((1, CODES_PER_BYTE), dtype=np.int8)
        q[0, lane] = 1
        other = sum(SPEC[0] << (2 * j) for j in range(CODES_PER_BYTE) if j != lane)
        assert int(pack_codes(q)[0, 0]) == (SPEC[1] << (2 * lane)) | other
        assert unpack_codes(pack_codes(q))[0, lane] == 1
