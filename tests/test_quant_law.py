"""M1: curvature-vs-magnitude correlation must be recoverable from a synthetic dump."""

import numpy as np
import pytest

from bench.quant_law import corr_rows, summary


def _dump(tmp_path, corr):
    rng = np.random.default_rng(0)
    n = 4096
    w = rng.normal(size=n)
    g = corr * w + np.sqrt(max(1e-9, 1 - corr**2)) * rng.normal(size=n)
    p = tmp_path / "d.npz"
    np.savez(p, w=w, g=g, tensor=np.zeros(n, int))
    return str(p)


@pytest.mark.parametrize("corr", [0.9, 0.0])
def test_squared_correlation_is_recovered(tmp_path, corr):
    s = summary(corr_rows(_dump(tmp_path, corr)))
    assert s["tensors"] == 1
    assert abs(s["mean_corr_w2_g2"] - corr**2) < 0.15
