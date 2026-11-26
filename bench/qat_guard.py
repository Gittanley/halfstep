"""The boundary amplitude's valid range, checkable without building a model."""

A_MAX = 1.0


def boundary_ok(a: float) -> bool:
    """trainer/qat.py::ternary_boundary raises outside [0, 1]: above 1 the row mean of k turns negative."""
    return 0.0 <= a <= A_MAX
