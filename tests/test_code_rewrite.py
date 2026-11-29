"""The rewrite in bench/code_rewrite.py must fold the patch into the codes exactly, or the notational
difference between "patch bytes" and "flipped codes" would be measured on a corrupted model."""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from bench.code_rewrite import pack, patch_delta, rewrite
from trainer.q158 import unpack_codes


def test_pack_inverts_unpack_for_signed_codes():
    q = np.array([[-1, 0, 1, 0, 1, -1, 1, 0]], dtype=np.int8)
    assert np.array_equal(unpack_codes(pack(q)).astype(np.int8), q)


def _file(tmp_path, codes, gamma, a, b, dscale):
    p = tmp_path / "art.npz"
    np.savez_compressed(
        p,
        w=pack(codes),
        **{"w|gamma": gamma, "w|a": a, "w|b": b, "w|dscale": np.float32(dscale), "meta_ternary": np.array(["w"])},
    )
    return p


def test_the_rewrite_folds_the_patch_into_the_nearest_codes(tmp_path):
    codes = np.array([[-1, 0, 1, 1]], dtype=np.int8)
    gamma = np.array([0.5], dtype=np.float32)
    a, b = np.ones((1, 1), dtype=np.int8), np.array([[6]], dtype=np.int8)  # 6 * 0.02 = 0.12 per code
    src = _file(tmp_path, codes, gamma, a, b, 0.02)
    with np.load(src) as z:
        delta = patch_delta(z, "w")
    dst = tmp_path / "out.npz"
    stats = rewrite(src, dst)
    with np.load(dst) as z:
        assert not any("|a" in k or "|b" in k for k in z.files)  # the factors are spent
        got = unpack_codes(z["w"]).astype(np.int8)
    want = np.clip(np.rint((gamma[:, None] * codes + delta) / gamma[:, None]), -1, 1).astype(np.int8)
    assert np.array_equal(got, want)
    assert stats[0][1] == int((want != codes).sum())  # the flip count is the honest one
    assert np.array_equal(delta, np.array([[0.12]], dtype=np.float32))


def test_a_patch_that_cannot_reach_a_boundary_flips_nothing(tmp_path):
    """A correction far below half a code step must leave every code where it is: that is the whole
    finding, so it cannot be an accident of the fold."""
    codes = np.array([[-1, 0, 1, 1]], dtype=np.int8)
    gamma = np.array([1.0], dtype=np.float32)
    src = _file(tmp_path, codes, gamma, np.ones((1, 1), np.int8), np.array([[1]], np.int8), 0.01)
    stats = rewrite(src, tmp_path / "out.npz")
    assert stats[0][1] == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
