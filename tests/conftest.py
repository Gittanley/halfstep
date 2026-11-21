"""Session hooks shared by the test suite."""

from tests import _nvcc


def pytest_sessionstart(session):
    """Start the three bit-exact GEMM verifiers side by side instead of one after another."""
    _nvcc.start_verifiers()
