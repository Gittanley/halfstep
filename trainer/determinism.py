"""trainer/determinism.py -- make a GPU run reproducible, and prove it.

Measured on this machine (GTX 1650 SUPER, torch 2.14.1+cu130), three identical 60-step micro
runs that differed only in reduction scheduling:

    5.1043214798   5.1035399437   5.0707769394      spread 0.0335 (0.66%)

After enable(), repeated runs are bit-identical. The cost is about 4.3% throughput (45,924 vs
47,980 tok/s on the micro rung), which is cheap next to drawing conclusions from cuBLAS
scheduling.

Why this lives in a module and not in the CLI: a guarantee that only holds when the user
remembers a flag is not a guarantee. Callers that bypass it are exactly the ones who will
compare two arms and believe the difference.

Two things this module learned the hard way, both measured:

1. The noise does NOT show on every path. Four 60-step runs on the flat-tensor path were
   bit-identical even with determinism off, while the same runs on the memmapped shard path
   spread across 5.0288-5.0947. A test written against the tensor path would have passed while
   the real training path stayed unreproducible.
2. Enabling late still works here: with the CUDA context created first, then enable(), three
   runs were bit-identical (5.0952062607). The warning is kept because the workspace hint is
   documented to matter at context creation, so late use is verified, not guaranteed.
"""
import os
import warnings

ENV = "CUBLAS_WORKSPACE_CONFIG"
WORKSPACE = ":4096:8"          # required value when deterministic algorithms are enabled

# Set at import time, before torch creates any CUDA context in the common case where this
# module is imported before the model is moved to the GPU.
os.environ.setdefault(ENV, WORKSPACE)

import torch  # noqa: E402  (must follow the environment setup above)


def enable(verbose=False):
    """Turn on deterministic kernels. Returns a short status string."""
    already_cuda = torch.cuda.is_initialized()
    os.environ.setdefault(ENV, WORKSPACE)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    status = "deterministic algorithms on"
    if already_cuda:
        status += " (CUDA context already existed; cuBLAS workspace hint may be too late)"
        warnings.warn(status, stacklevel=2)
    if verbose:
        print(status)
    return status


def enabled():
    return torch.are_deterministic_algorithms_enabled()


def assert_gpu_reproducible(make_run, repeats=2):
    """Run `make_run` several times and require identical results. Test helper.

    `make_run` must build its own model, optimizer and data source from scratch, so that the
    only thing shared between repeats is the code.
    """
    if not torch.cuda.is_available():
        return None
    enable()
    out = [make_run() for _ in range(repeats)]
    for a, b in zip(out, out[1:], strict=True):
        if a != b:
            raise AssertionError("GPU run not reproducible: %r != %r" % (a, b))
    return out
