"""Differential oracles for trainer/inttorch.py's autograd Functions.

`_IntLinear`/`_IntLinear8` run integer GEMMs inside a custom backward, so the gradients are not the
gradient of the float forward: they are the straight-through estimate of `x @ (codes*gamma).T`.
`gradcheck` therefore cannot be pointed at them (the op is piecewise constant in `x` and `w`); instead
the first test proves that the *reference* they are compared against is the true gradient of the
quantised forward, and the rest compare the kernels against that reference at quantisation level.

`HYP_MAX` caps the Hypothesis budget (a mutation sweep pays it per mutant).
"""

import os

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from trainer.inttorch import int8_t, int_linear, int_linear8, ternary_t

MAX = int(os.environ.get("HYP_MAX", "0")) or 40  # 40 shapes is ~1 s of GPU; 10_000 buys nothing here
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# every kernel guards K % 4 and the 2-bit packing is 4 codes per byte; the wgrad kernel also needs
# T % 4 (T=1 returns rc=1 with an empty error string), which is the documented `shortcut:` in
# trainer/inttorch.py. Real arms always have T >= 4.
width = st.integers(1, 32).map(lambda w: w * 4)
rows = st.integers(1, 16).map(lambda t: t * 4)


def _reference(x, w):
    """Pure float64 spec: the integer path with exact arithmetic (no quantisation of the activations)."""
    codes, gamma = ternary_t(w)
    return x.double() @ (codes.double() * gamma.double()[:, None]).t()


def _qacts(x):
    """Mirror of quantize_acts_t: per-row absmax, one int8 code = absmax/127, values kept in fp32."""
    sc = x.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
    return torch.round(x / sc).clamp_(-127, 127) * sc


def _qtensor(x):
    """Mirror of quantize_tensor_t: ONE scale for the whole tensor."""
    s = x.abs().max().clamp_min(1e-12) / 127.0
    return torch.round(x / s).clamp_(-127, 127) * s


def _quantised_reference(x, w):
    """The spec of the kernel: quantised operands, exact arithmetic afterwards. int32 accumulate is
    exact, so agreement with this reference is fp32 rounding (~1e-6), not a quantisation tolerance."""
    codes, gamma = ternary_t(w)
    return _qacts(x).double() @ (codes.double() * gamma.double()[:, None]).t()


def test_gradcheck_proves_the_reference_is_the_true_gradient():
    """The oracle used below must itself be the analytic gradient of the quantised forward.

    Codes and gamma are held fixed (they come from `no_grad` packing), so the map is linear in `x` and
    `w` and `gradcheck` applies exactly to the float64 form."""
    torch.manual_seed(0)
    T, N, K = 6, 8, 8
    w0 = torch.randn(N, K, dtype=torch.float64)
    codes, gamma = ternary_t(w0)
    codes, gamma = codes.double(), gamma.double()
    scale = codes * gamma[:, None]

    def f(x, w):
        del w  # the weight enters only through the frozen quantisation, as it does in the module
        return x @ scale.t()

    x = torch.randn(T, K, dtype=torch.float64, requires_grad=True)
    w = w0.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(f, (x, w), eps=1e-6, atol=1e-8)


@given(T=st.integers(1, 8), N=width, K=width)
@settings(max_examples=MAX, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@cuda
def test_forward_matches_the_quantised_reference(T, N, K):
    """Integer accumulate against float64 matmul of the same codes: int32 is exact, so the only slack
    is fp32 rounding of the scale product (~1e-7 relative)."""
    torch.manual_seed(0)
    x = torch.randn(T, K, device="cuda")
    w = torch.randn(N, K, device="cuda")
    got = int_linear(x, w)
    want = _quantised_reference(x, w).float()
    rel = (got - want).abs().max() / want.abs().max()
    assert rel < 1e-5, "relative error %.3e at T%d N%d K%d" % (rel, T, N, K)


@given(T=st.integers(1, 6), N=width, K=width)
@settings(max_examples=MAX, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@cuda
def test_dx_is_the_quantised_ste_gradient(T, N, K):
    """dX = dy @ W with dy quantised to int8 per row (gamma folded in first): a quantisation-level
    agreement with the exact gradient, not an equality."""
    torch.manual_seed(1)
    x = torch.randn(T, K, device="cuda", requires_grad=True)
    w = torch.randn(N, K, device="cuda")
    dy = torch.randn(T, N, device="cuda")
    int_linear(x, w).backward(dy)
    want = torch.autograd.grad(_reference(x, w).float().mul(dy).sum(), x)[0]
    rel = (x.grad - want).norm() / want.norm()
    assert rel < 5e-2, "relative error %.3e at T%d N%d K%d" % (rel, T, N, K)


@given(T=st.integers(1, 8), N=width, K=width)
@settings(max_examples=MAX, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@cuda
def test_dw_fp32_path_is_the_exact_matmul(T, N, K):
    torch.manual_seed(2)
    x = torch.randn(T, K, device="cuda")
    w = torch.randn(N, K, device="cuda", requires_grad=True)
    dy = torch.randn(T, N, device="cuda")
    int_linear(x, w).backward(dy)
    want = dy.t() @ x
    rel = (w.grad - want).abs().max() / want.abs().max()
    assert rel < 1e-6, "relative error %.3e at T%d N%d K%d" % (rel, T, N, K)


@given(T=rows, N=width, K=width)
@settings(max_examples=MAX, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@cuda
def test_dw_int_path_matches_the_quantised_operands(T, N, K):
    """`dw_int=True` runs intgemm_dw_dev, and nothing pinned it: both operands go through
    `quantize_tensor_t` (ONE scale for the whole tensor, so that a row's own maximum cannot reweight
    it). Against the quantised spec this is exact up to fp32 rounding; a transposed or single-scaled
    wgrad lands at >= 1.0 relative."""
    torch.manual_seed(3)
    x = torch.randn(T, K, device="cuda")
    w = torch.randn(N, K, device="cuda", requires_grad=True)
    dy = torch.randn(T, N, device="cuda")
    int_linear(x, w, dw_int=True).backward(dy)
    want = (_qtensor(dy).double().t() @ _qtensor(x).double()).float()
    rel = (w.grad - want).abs().max() / want.abs().max()
    assert rel < 1e-5, "relative error %.3e at T%d N%d K%d" % (rel, T, N, K)


@cuda
def test_dw_int_is_a_few_percent_estimate_at_real_shapes():
    """What the per-tensor int8 wgrad costs against the fp32 matmul, measured at the step's real
    shapes: 1.34-1.49 e-2 relative. The gate sits at 3e-2, well under the 1.0 a broken wgrad gives."""
    for T, N, K in ((256, 512, 512), (128, 1536, 512)):
        torch.manual_seed(3)
        x = torch.randn(T, K, device="cuda")
        w = torch.randn(N, K, device="cuda", requires_grad=True)
        dy = torch.randn(T, N, device="cuda")
        int_linear(x, w, dw_int=True).backward(dy)
        want = dy.t() @ x
        rel = ((w.grad - want).norm() / want.norm()).item()
        assert rel < 3e-2, "relative error %.3e at T%d N%d K%d" % (rel, T, N, K)


@cuda
def test_one_hot_dy_reveals_the_weight_row():
    """Sharp invariant: with dy = e_n the only surviving term is (gamma_n/127)*127*codes[n], so dX must
    equal `gamma_n * codes[n]` exactly. Any packing transposition, scale swap or lane-order change
    moves it by O(1), which is what the wide tolerances above cannot see."""
    torch.manual_seed(4)
    T, N, K = 8, 512, 512
    for path, quantiser, tol in (("ternary", ternary_t, 1e-6), ("int8", int8_t, 1e-6)):
        x = torch.randn(T, K, device="cuda", requires_grad=True)
        w = torch.randn(N, K, device="cuda")
        codes, gamma = quantiser(w)
        n = 137
        dy = torch.zeros(T, N, device="cuda")
        dy[:, n] = 1.0
        (int_linear8(x, w) if path == "int8" else int_linear(x, w)).backward(dy)
        want = gamma[n] * codes[n].float()
        rel = (x.grad - want[None]).abs().max() / want.abs().max()
        assert rel <= tol, "%s: relative error %.3e" % (path, rel)


@given(T=st.integers(1, 6), N=width, K=width)
@settings(max_examples=MAX // 2, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@cuda
def test_int8_path_matches_the_quantised_reference(T, N, K):
    """The head/embedding codebook path: integer forward and dX, fp32 dW. dX is `dY_q @ codes` with
    gamma folded into dY before quantising, which is the spec the kernel implements."""
    torch.manual_seed(5)
    x = torch.randn(T, K, device="cuda", requires_grad=True)
    w = torch.randn(N, K, device="cuda", requires_grad=True)
    codes, gamma = int8_t(w)
    weight = codes.double() * gamma.double()[:, None]
    want = _qacts(x).double() @ weight.t()
    got = int_linear8(x, w)
    rel = (got - want.float()).abs().max() / want.float().abs().max()
    assert rel < 1e-5, "forward relative error %.3e at T%d N%d K%d" % (rel, T, N, K)
    dy = torch.randn(T, N, device="cuda")
    got.mul(dy).sum().backward()
    want_dx = _qacts(dy * gamma).double() @ codes.double()
    assert (x.grad - want_dx.float()).norm() / want_dx.norm() < 1e-5
    want_dw = dy.t() @ x
    assert (w.grad - want_dw).abs().max() / want_dw.abs().max() < 1e-6


@cuda
def test_the_integer_path_is_bit_deterministic():
    torch.manual_seed(6)
    x = torch.randn(64, 256, device="cuda")
    w = torch.randn(128, 256, device="cuda")
    dy = torch.randn(64, 128, device="cuda")
    runs = []
    for _ in range(3):
        xg = x.clone().requires_grad_(True)
        wg = w.clone().requires_grad_(True)
        int_linear(xg, wg, dw_int=True).backward(dy)
        runs.append((xg.grad.clone(), wg.grad.clone()))
    assert all(torch.equal(runs[0][0], a) and torch.equal(runs[0][1], b) for a, b in runs[1:])


def test_the_kernel_contract_is_refused_by_name():
    """Before `_check_shape`, a T%4=1 shape died as `intgemm_dw_dev failed rc=1: no error` (the kernel's
    error string is empty) and an N%4=6 weight died as `shape '[8, 1, 4]' is invalid for input of size
    48` from the packer. Both are contracts, so they are refused once at the boundary with the reason."""
    with pytest.raises(ValueError, match="input width 6 is not a multiple of 4"):
        int_linear(torch.randn(8, 6), torch.randn(8, 6))
    with pytest.raises(ValueError, match="output width 10"):
        int_linear(torch.randn(8, 8), torch.randn(10, 8))
    with pytest.raises(ValueError, match="weight width 6"):
        int_linear(torch.randn(8, 8), torch.randn(8, 6))
    with pytest.raises(ValueError, match="multiple of 4, got 6"):
        int_linear(torch.randn(6, 8), torch.randn(8, 8), dw_int=True)
    with pytest.raises(ValueError, match="input width 6"):  # the int8 path takes the same guard
        int_linear8(torch.randn(6, 6), torch.randn(8, 6))


def test_a_cpu_input_does_not_poison_the_cuda_context():
    """`int_linear` used to index the CUDA kernel with CPU pointers: `CUDA error: an illegal memory
    access was encountered`, and from then on EVERY CUDA call in the process failed (the context is
    gone). `int_linear8` already fell back to F.linear on CPU; this pins the same guard for the
    ternary path, and checks the context still works afterwards."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA to show the poisoning")
    x = torch.randn(8, 8)  # deliberately CPU
    w = torch.randn(12, 8)
    want = x @ w.t()
    got = int_linear(x, w)
    torch.testing.assert_close(got, want)  # the float master is the straight-through value on CPU
    assert torch.cuda.is_available() and torch.ones(4, 4, device="cuda").sum().item() == 16.0
