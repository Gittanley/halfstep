"""The boundary amplitude's valid range, and the gradient multiplier it really applies."""

A_MAX = 1.0


def boundary_ok(a: float) -> bool:
    """trainer/qat.py::ternary_boundary raises outside [0, 1]: above 1 the row mean of k turns negative."""
    return 0.0 <= a <= A_MAX


def boundary_gain(a: float, p: float) -> float:
    """Peak gradient multiplier, `max(k)/mean(k)`, for a row whose bump holds fraction `p` of its weights.

    `trainer/qat.py::ternary_boundary` builds `k = 1 + a*(2g - 1)` and then divides by `mean(k)` so the
    mean scale stays 1. Inside the bump `g` is 1 and outside it is 0, so `mean(k) = 1 + a*(2p - 1)` and
    `max(k) = 1 + a`. The lever is therefore not a shape change but a LOCALISED learning-rate multiplier,
    growing as `(1+a)/(1+a(2p-1))`: about 2.8x at `a = 0.5` and `1/p` as `a -> 1`.
    """
    return (1.0 + a) / (1.0 + a * (2.0 * p - 1.0))
