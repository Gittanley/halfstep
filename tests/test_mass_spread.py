"""MATH 1.33: the mass estimate is accurate and no tensor leaves the G band at the shipped checkpoint."""

from __future__ import annotations

import pathlib

import pytest

CKPT = pathlib.Path("ck.pt-090000.pt")


@pytest.mark.skipif(not CKPT.exists(), reason="shipped checkpoint not present")
def test_no_tensor_leaves_the_band_and_the_strided_mass_is_accurate():
    from bench.mass_spread import check

    assert check(str(CKPT))
