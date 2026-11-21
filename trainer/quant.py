"""trainer/quant.py -- int8 activations + guards that stop silent overflow."""
import numpy as np

ACT_MAX = 127
ACC_SAFE_K = 16384          # int32 accumulator bound for ternary x int8


def quantize_acts(x: np.ndarray, eps: float = 1e-8):
    """Per-token absmax int8 quantization. x: (tokens, dim) -> (int8, float32 scale)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("expected (tokens, dim), got %r" % (x.shape,))
    absmax = np.abs(x).max(axis=1)
    scale = np.maximum(absmax / ACT_MAX, eps).astype(np.float32)
    q = np.clip(np.rint(x / scale[:, None]), -ACT_MAX, ACT_MAX).astype(np.int8)
    return q, scale


def dequant_acts(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.asarray(q, dtype=np.float32) * np.asarray(scale, dtype=np.float32)[:, None]


def assert_accum_safe(k: int) -> None:
    """Ternary weights are in {-1,0,1} and activations in [-127,127], so the
    worst-case |accumulator| is 127*k. int32 holds 2^31-1, hence k <= 16384."""
    if k > ACC_SAFE_K:
        raise ValueError(
            "K=%d exceeds the int32 accumulator bound of %d (worst case 127*K). "
            "Split the reduction into two passes." % (k, ACC_SAFE_K))


def quant_error_bound(gamma: float) -> float:
    """Worst-case per-element error of ternary rounding, in weight units."""
    return 0.5 * float(gamma)


# --- gradient path -------------------------------------------------------
# The dW reduction runs over TOKENS, so a per-token scale cannot be applied
# after the integer accumulation: every term in the sum would need its own
# scale. Gradients therefore use a per-tensor (or per token-block) scale.
ACC_DW_SAFE_T = (2 ** 31 - 1) // (127 * 127)   # 133,142 tokens per reduction


def quantize_tensor(x, eps=1e-12):
    """Per-tensor absmax int8. x: anything -> (int8, float32 scale)."""
    x = np.asarray(x, dtype=np.float32)
    absmax = float(np.abs(x).max()) if x.size else 0.0
    scale = float(max(absmax / ACT_MAX, eps))
    q = np.clip(np.rint(x / scale), -ACT_MAX, ACT_MAX).astype(np.int8)
    return q, scale


def assert_dw_accum_safe(tokens):
    """Each dW term is bounded by 127*127, so int32 holds 133,144 token terms."""
    if tokens > ACC_DW_SAFE_T:
        raise ValueError(
            "T=%d exceeds the int32 dW accumulator bound of %d tokens; split the "
            "reduction over token blocks and add the scaled partial sums in fp32."
            % (tokens, ACC_DW_SAFE_T))
