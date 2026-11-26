"""trainer/rulestep.py -- the whole optimiser update for one tensor in one CUDA launch.

The torch path in `trainer/steopt.py` runs ~15 elementwise kernels per tensor and there are 76
tensors, so a reference step spent 74 ms of its 281 ms in the optimizer alone (measured: profile of
one step, `_tmp/prof_step.py`). `trainer/csrc/rule_step.cu` does the same arithmetic in one
bandwidth-bound pass, reading g/m/v/p once and writing m/v/p once.

Only the three rules the arms actually use are fused; everything else (`clip`, `tag`, `mix`,
`aug_sched`, `aug_p*`) stays on the torch path, so this file can only change the arithmetic it
implements. The modes mirror `RULES` including epsilon placement:

    0 adam: u = mh / (sqrt(vh) + 1e-8)
    1 grad: u = (mh + c*g) / sqrt(vh + (g/b)^2 + 1e-12)
    2 aug:  u = (mh + c*g) / (sqrt(vh) + 1e-8)

Build:
    nvcc -O3 -use_fast_math -std=c++17 -shared -arch=native -o trainer/csrc/rule_step.dll trainer/csrc/rule_step.cu
"""

import ctypes
import functools
import pathlib
import sys

DLL_PATH = pathlib.Path(__file__).parent / "csrc" / ("rule_step.dll" if sys.platform == "win32" else "rule_step.so")
MODES = {"adam": 0, "grad": 1, "aug": 2}

# This kernel writes weights without going through torch, so `p._version` does not move and a cache
# keyed on it goes stale (trainer/model.py kept repacking never, which stalled int runs at the init
# plateau). Every kernel-side weight write bumps this counter instead.
WEIGHT_EPOCH = [0]


@functools.cache
def lib():
    """Load the DLL once. Raises with the build command if it is missing."""
    if not DLL_PATH.exists():
        raise FileNotFoundError(
            "rule-step library missing: build it with\n"
            "  nvcc -O3 -use_fast_math -std=c++17 -shared -arch=native -o trainer/csrc/rule_step.dll "
            "trainer/csrc/rule_step.cu"
        )
    d = ctypes.CDLL(str(DLL_PATH))
    d.rule_step_f32.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_long] + [ctypes.c_float] * 8 + [ctypes.c_int]
    d.rule_step_f32.restype = ctypes.c_int
    return d


def step(p, g, m, v, mode, b1, b2, bc1, bc2, lr, wd, c=0.0, b=1.0):
    """p, g, m, v are float32 CUDA tensors of one shape; updates p, m, v in place."""
    rc = lib().rule_step_f32(
        p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel(), b1, b2, bc1, bc2, lr, wd, c, b, mode
    )
    if rc != 0:
        raise RuntimeError("rule_step_f32 returned status %d" % rc)
    WEIGHT_EPOCH[0] += 1
