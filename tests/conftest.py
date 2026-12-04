"""Session hooks shared by the test suite."""

import os

from tests import _nvcc


def pytest_sessionstart(session):
    """Start the three bit-exact GEMM verifiers side by side instead of one after another."""
    if os.environ.get("FLOAT_OPS_SKIP_NVCC"):
        # a mutation sweep pays these 31 s once per mutant and none of its targets touch the kernels
        return
    _nvcc.start_verifiers()
