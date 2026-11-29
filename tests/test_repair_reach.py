"""bench/repair_reach.py turns a patch file into a reach number and a set of arms into an exponent. Both are
used to decide whether more repair bytes are worth fitting, so each half needs a check with a known answer."""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from bench.repair_reach import fit, reach


def _file(tmp_path, gamma, a, b, dscale):
    p = tmp_path / "p.npz"
    np.savez(
        p,
        **{
            "w|gamma": np.array(gamma, dtype=np.float32),
            "w|a": np.array(a, dtype=np.int8),
            "w|b": np.array(b, dtype=np.int8),
            "w|dscale": np.float32(dscale),
            "meta_ternary": np.array(["w"]),
        },
    )
    return p


def test_reach_is_the_patch_over_the_row_scale(tmp_path):
    # one row, gamma 0.5, patch 0.25 per element -> reach exactly 0.5 code steps
    p = _file(tmp_path, [0.5], np.ones((1, 1), np.int8), np.full((1, 2), 5, np.int8), 0.05)
    mean, mx = reach(p)
    assert abs(mean - 0.5) < 1e-6
    assert abs(mx - 0.5) < 1e-6


def test_gain_exponent_recovers_a_quadratic_from_three_arms():
    base = 1.5
    arms = [(0.01, 0.001), (0.02, 0.004), (0.04, 0.016)]  # gains 4x when reach doubles
    assert abs(fit(arms)[0] - 2.0) < 0.01
    assert base > 1.0


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__]))
