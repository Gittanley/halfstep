"""trainer/intops.py -- Python access to the three verified integer GEMMs.

The library is a thin C ABI over the same .cu files that tests/test_gemm_*.py verify against an
exact CPU integer replay. Kernel source is shared, not copied, so this path cannot drift from the
measured one.

Contract, all int8 unless stated:
    forward(x[M,K], codes[N,K/4], s_x[M], gamma[N]) -> float32 [M,N]
        out = int32_acc * s_x[m] * gamma[n]
    dw(dout[T,M], act[T,N], s_o, s_a)                -> float32 [M,N]
        out = int32_acc * s_o * s_a, with the token axis T reduced; both operands token-major
        (dout is (T,M) because that is how the kernel stages it, and how torch produces it)
    dx(dout[M,K], codes_t[N,K/4], s_o[M])            -> float32 [M,N]
        out = int32_acc * s_o[m]; the caller folds gamma into dout before quantising

Codes are 2-bit ternary packed four per byte; the byte -> value map is the one in q1_58.py
(0 -> -1, 2 -> +1, 1 and 3 -> 0), which is what the device LUT holds.
"""
import ctypes
import functools
import pathlib
import sys

import numpy as np

_SRC = pathlib.Path(__file__).parent / "csrc"
DLL_PATH = _SRC / ("intgemm.dll" if sys.platform == "win32" else "intgemm.so")


def _declare_chain(d):
    """Argument and return types for the device-resident chain (intchain.cu, inttrain.cu).

    Split out of lib() so the loader stays under the statement limit. Every entry point returns a
    status code and the Python wrappers raise on it, which is how four bugs in this project surfaced.
    """
    vp = ctypes.c_void_p
    f32p = ctypes.POINTER(ctypes.c_float)
    pack_sig = [vp, vp, vp, ctypes.c_int, ctypes.c_int]
    copy_sig = [vp, vp, ctypes.c_size_t]
    for name, args in (
        ("il_dev_ptr", [vp, ctypes.c_int]),
        ("il_load_f32", [vp, f32p]),
        ("il_fwd_dev", [vp, vp, ctypes.c_int]),
        ("il_bwd_dev", [vp, vp, ctypes.c_int]),
        ("il_bwd_dev_f32w", [vp, vp, vp, ctypes.c_int]),
        ("il_apply", [vp] + [ctypes.c_float] * 5 + [ctypes.c_int]),
        ("il_zero_grad", [vp]),
        ("il_apply_gamma", [vp] + [ctypes.c_float] * 5 + [ctypes.c_int]),
        ("chn_dgamma", [vp, vp, vp, vp, ctypes.c_int, ctypes.c_int]),
        ("chn_ter_pack_gamma", [vp, vp, vp, ctypes.c_int, ctypes.c_int]),
        ("chn_relu_fwd", [vp, ctypes.c_int]),
        ("chn_relu_bwd", [vp, vp, ctypes.c_int]),
        ("chn_ter_pack", pack_sig),
        ("chn_ter_pack_t", pack_sig),
        ("chn_ter_pack_from_codes", [vp, vp, ctypes.c_int, ctypes.c_int]),
        ("chn_adamw", [vp, vp, vp, vp, ctypes.c_int] + [ctypes.c_float] * 5 + [ctypes.c_int]),
        ("chn_ce", [vp, vp, ctypes.c_int, ctypes.c_int, vp, vp]),
        ("chn_dw_f32", [vp, vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp]),
        ("chn_dw_f32_v2", [vp, vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, vp]),
        ("chn_copy_h2d", copy_sig),
        ("chn_copy_d2h", copy_sig),
        ("chn_copy_d2d", copy_sig),
        ("chn_zero", [vp, ctypes.c_size_t]),
    ):
        fn = getattr(d, name)
        fn.argtypes = args
        fn.restype = vp if name == "il_dev_ptr" else ctypes.c_int
    d.chn_scratch.argtypes = [ctypes.c_size_t]
    d.chn_scratch.restype = vp
    d.chn_free.argtypes = [vp]
    d.chn_free.restype = None


@functools.cache
def lib():
    """Load the DLL once. Raises with a clear message if it was never built."""
    if not DLL_PATH.exists():
        raise FileNotFoundError(
            "integer GEMM library missing: build it with\n"
            "  nvcc -O3 -std=c++17 -shared -o trainer/csrc/intgemm.dll trainer/csrc/intgemm.cu")

    d = ctypes.CDLL(str(DLL_PATH))
    i8p = ctypes.POINTER(ctypes.c_byte)
    u8p = ctypes.POINTER(ctypes.c_ubyte)
    f32p = ctypes.POINTER(ctypes.c_float)

    d.intgemm_forward.argtypes = [i8p, u8p, f32p, f32p, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, f32p]
    d.intgemm_forward.restype = ctypes.c_int
    d.intgemm_dw.argtypes = [i8p, i8p, ctypes.c_float, ctypes.c_float, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, f32p]
    d.intgemm_dw.restype = ctypes.c_int
    d.intgemm_dx.argtypes = [i8p, u8p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p]
    d.intgemm_dx.restype = ctypes.c_int
    d.intgemm_dw_dev.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    d.intgemm_dw_dev.restype = ctypes.c_int
    d.intqacts_dev.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int]
    d.intqacts_dev.restype = ctypes.c_int
    for _n, _a in (("intqmax_dev", [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2),
                   ("intqfixed_dev", [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2)):
        _f = getattr(d, _n)
        _f.argtypes = _a
        _f.restype = ctypes.c_int
    d.intgemm_bench_pair.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, f32p]
    d.intgemm_bench_pair.restype = ctypes.c_int
    d.intgemm_last_error.restype = ctypes.c_char_p
    # handle API: persistent device state, page-locked staging (see inttrain.cu)
    d.il_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
    d.il_create.restype = ctypes.c_void_p
    d.il_set_weights.argtypes = [ctypes.c_void_p, u8p, u8p, f32p]
    d.il_set_weights.restype = ctypes.c_int
    d.il_forward.argtypes = [ctypes.c_void_p, i8p, f32p, ctypes.c_int, f32p]
    d.il_forward.restype = ctypes.c_int
    d.il_backward.argtypes = [ctypes.c_void_p, i8p, f32p, ctypes.c_float, ctypes.c_float,
                              ctypes.c_int, f32p, f32p]
    d.il_backward.restype = ctypes.c_int
    d.il_backward_f32.argtypes = [ctypes.c_void_p, f32p, ctypes.c_int, ctypes.c_int]
    d.il_backward_f32.restype = ctypes.c_int
    d.il_buf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    d.il_buf.restype = ctypes.c_void_p
    d.il_free.argtypes = [ctypes.c_void_p]
    d.il_free.restype = None
    _declare_chain(d)
    return d


def bench_pair(M, N, K, T, reps=5, streamed=False):
    """Wall time in ms for an integer forward GEMM and a float wgrad GEMM, serial or on two streams.

    Device-resident operands, so this measures pipe overlap rather than host transfer cost.
    """
    ms = np.zeros(1, dtype=np.float32)
    rc = lib().intgemm_bench_pair(M, N, K, T, reps, 1 if streamed else 0,
                                  ms.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    if rc:
        raise RuntimeError("intgemm_bench_pair failed rc=%d: %s"
                           % (rc, lib().intgemm_last_error().decode()))
    return float(ms[0])


def _i8(a):
    return np.ascontiguousarray(a, dtype=np.int8)


def _u8(a):
    return np.ascontiguousarray(a, dtype=np.uint8)


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_byte)) if a.dtype == np.int8 else \
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)) if a.dtype == np.uint8 else \
        a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _check(rc, what, arrays):
    if rc:
        msg = lib().intgemm_last_error().decode(errors="replace")
        raise RuntimeError("%s failed rc=%d (%s); kept alive: %d arrays"
                           % (what, rc, msg, len(arrays)))


def forward(x, codes, s_x, gamma):
    x, codes, s_x, gamma = _i8(x), _u8(codes), _f32(s_x), _f32(gamma)
    M, K = x.shape
    N = codes.shape[0]
    if codes.shape[1] != K // 4:
        raise ValueError("codes must be (N, K/4), got %r for K=%d" % (codes.shape, K))
    out = np.empty((M, N), dtype=np.float32)
    rc = lib().intgemm_forward(_ptr(x), _ptr(codes), _ptr(s_x), _ptr(gamma),
                               M, N, K, _ptr(out))
    _check(rc, "intgemm_forward", (x, codes, s_x, gamma, out))
    return out


def dw(dout, act, s_o, s_a):
    """dout (T, M) and act (T, N), token-major; returns dW (M, N)."""
    dout, act = _i8(dout), _i8(act)
    T, M = dout.shape
    if act.shape[0] != T:
        raise ValueError("act must have the same token count (T, N): %r vs T=%d" % (act.shape, T))
    N = act.shape[1]
    out = np.empty((M, N), dtype=np.float32)
    rc = lib().intgemm_dw(_ptr(dout), _ptr(act), float(s_o), float(s_a), M, N, T, _ptr(out))
    _check(rc, "intgemm_dw", (dout, act, out))
    return out


def dx(dout, codes_t, s_o):
    dout, codes_t, s_o = _i8(dout), _u8(codes_t), _f32(s_o)
    M, K = dout.shape
    N = codes_t.shape[0]
    if codes_t.shape[1] != K // 4:
        raise ValueError("codes_t must be (N, K/4), got %r for K=%d" % (codes_t.shape, K))
    out = np.empty((M, N), dtype=np.float32)
    rc = lib().intgemm_dx(_ptr(dout), _ptr(codes_t), _ptr(s_o), M, N, K, _ptr(out))
    _check(rc, "intgemm_dx", (dout, codes_t, s_o, out))
    return out


_CODE_VALUE = np.array([-1, 0, 1, 0], dtype=np.int8)


def unpack_codes(codes, K):
    """(N, K/4) 2-bit codes -> (N, K) values -1/0/+1. Pure numpy, used as the test reference."""
    c = np.asarray(codes, dtype=np.uint8)
    out = np.empty((c.shape[0], c.shape[1] * 4), dtype=np.int8)
    for j in range(4):
        out[:, j::4] = _CODE_VALUE[(c >> (2 * j)) & 3]
    return out[:, :K]
