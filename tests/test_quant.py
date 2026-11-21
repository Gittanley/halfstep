import numpy as np
import pytest

from trainer.quant import (
    ACC_DW_SAFE_T,
    ACC_SAFE_K,
    ACT_MAX,
    assert_accum_safe,
    assert_dw_accum_safe,
    dequant_acts,
    quant_error_bound,
    quantize_acts,
)


def test_activation_absmax_overflow_is_clamped_not_wrapped():
    x = np.array([[1e4, 1e-2, 1e-2]], dtype=np.float32)
    q, s = quantize_acts(x)
    assert q.max() <= ACT_MAX and q.min() >= -ACT_MAX
    assert q[0, 0] == ACT_MAX
    back = dequant_acts(q, s)
    assert np.isfinite(back).all() and back[0, 0] > 0


def test_per_token_scaling_is_independent_across_rows():
    x = np.array([[1.0, -1.0], [1000.0, -1000.0]], dtype=np.float32)
    q, s = quantize_acts(x)
    assert q[0, 0] == ACT_MAX and q[1, 0] == ACT_MAX
    assert s[0] < s[1] * 1e-2


def test_accum_safe_rejects_large_k():
    assert_accum_safe(ACC_SAFE_K)
    with pytest.raises(ValueError) as e:
        assert_accum_safe(20000)
    assert "16384" in str(e.value)


def test_roundtrip_error_within_bound():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 64)).astype(np.float32)
    q, s = quantize_acts(x)
    err = np.abs(dequant_acts(q, s) - x)
    assert err.max() <= np.abs(x).max(axis=1).max() / ACT_MAX + 1e-6


def test_quant_error_bound_is_half_gamma():
    assert quant_error_bound(2.0) == 1.0


def test_per_tensor_quantisation_is_used_for_gradients():
    from trainer.quant import quantize_tensor
    x = np.array([[1.0, -2.0], [0.5, 0.25]], dtype=np.float32)
    q, s = quantize_tensor(x)
    assert q[0, 1] == -127
    assert abs(s - 2.0 / 127) < 1e-9
    err = np.abs(q.astype(np.float32) * s - x).max()
    assert err <= s / 2 + 1e-6


def test_dw_accumulator_bound_is_the_int32_limit():
    assert ACC_DW_SAFE_T == (2 ** 31 - 1) // (127 * 127)   # 133144, not 133142
    assert_dw_accum_safe(ACC_DW_SAFE_T)
    with pytest.raises(ValueError):
        assert_dw_accum_safe(ACC_DW_SAFE_T + 1)
