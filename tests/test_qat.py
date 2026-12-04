"""Tests for ternary QAT (trainer/qat.py).

The point of these is that the screen must quantise exactly as the exported format does - one
implementation, not two that drift.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from trainer.q158 import quantize_ternary
from trainer.qat import QATLinear, apply_qat, quantize_ste, ternary_ste


def test_forward_is_the_packed_formats_quantisation():
    """Same codes, same scales to fp32 rounding, same weights.

    Not bit-identical: torch accumulates the row mean in float32 while numpy/quantize_ternary
    accumulates it in float64, so gamma can differ in its last bits and the product with it. What
    must hold is that every CODE matches - that is what the packed format stores - and that the
    dequantised weights agree to fp32 precision.
    """
    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(32, 48) * 0.05)
    got = ternary_ste(w).detach().numpy()
    q, gamma = quantize_ternary(w.detach().numpy())
    want = q.astype(np.float32) * gamma[:, None]
    g_torch = np.abs(w.detach().numpy()).mean(axis=1)
    codes_torch = np.clip(np.rint(w.detach().numpy() / g_torch[:, None]), -1, 1)
    assert np.array_equal(codes_torch, q.astype(np.float32)), "QAT and the export disagree on codes"
    assert np.allclose(g_torch, gamma, rtol=1e-6), "scales disagree beyond fp32 rounding"
    assert np.allclose(got, want, rtol=1e-6, atol=1e-8)


def test_backward_is_the_identity():
    """Straight-through: d(sum(w_used))/dw must be 1 everywhere, not the quantiser's derivative."""
    w = nn.Parameter(torch.randn(8, 16) * 0.1)
    ternary_ste(w).sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))


def test_ste_returns_a_finite_ternary_valued_tensor():
    torch.manual_seed(1)
    w = nn.Parameter(torch.randn(16, 16))
    out = ternary_ste(w).detach()
    _, gamma = quantize_ternary(w.detach().numpy())
    allowed = np.array([-1.0, 0.0, 1.0])
    ratios = (out.numpy() / gamma[:, None]).round(6)
    assert np.isin(ratios, allowed).all()
    assert torch.isfinite(out).all()


def test_apply_qat_replaces_linears_and_keeps_parameter_identity():
    """An optimiser built before the swap must still see the same master weights."""
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.ReLU(), nn.Linear(4, 2))
    before = [p for p in model.parameters()]
    n = apply_qat(model)
    after = [p for p in model.parameters()]
    assert n == 2
    assert len(before) == len(after)
    assert all(a is b for a, b in zip(before, after, strict=True))
    out = model(torch.randn(3, 4))
    assert out.shape == (3, 2) and torch.isfinite(out).all()


def test_qat_linear_matches_manual_linear_with_quantised_weight():
    torch.manual_seed(3)
    ref = nn.Linear(6, 5, bias=False)
    qat = QATLinear(ref)
    x = torch.randn(2, 6)
    want = torch.nn.functional.linear(x, ternary_ste(ref.weight))
    assert torch.allclose(qat(x), want, atol=1e-6)


def test_activation_quantiser_matches_the_kernels_rule():
    """trainer.quant.quantize_acts is what the device path runs, so the screen must not invent a
    second activation rule."""
    from trainer.qat import ActQuant
    from trainer.quant import dequant_acts, quantize_acts

    torch.manual_seed(4)
    x = torch.randn(6, 9) * 0.3
    got = ActQuant("token")(x).detach().numpy()
    q, scale = quantize_acts(x.numpy())
    want = dequant_acts(q, scale)
    assert np.allclose(got, want, atol=1e-7), "screen and kernels disagree on activations"


def test_activation_quantiser_has_the_right_error_size():
    """int8 absmax leaves at most half a step of error per element: scale/2, which for a tensor whose
    absmax maps to 127 is absmax/254."""
    from trainer.qat import ActQuant

    torch.manual_seed(5)
    x = torch.randn(64, 32)
    got = ActQuant("token")(x)
    step = x.abs().amax(dim=-1, keepdim=True) / 127.0
    assert (got - x).abs().max() <= float(step.max()) / 2 + 1e-6


def test_embed_arm_quantises_the_tied_head_exactly():
    """With embed=True the head must use the quantised table, not the fp32 master, or the screen
    would train a different model than it reports."""
    import numpy as np
    import torch

    from trainer.configs import get
    from trainer.model import TinyLM
    from trainer.q158 import quantize_ternary

    model = TinyLM(get("micro").model)
    apply_qat(model, "token", embed=True)
    master = model.emb.weight.detach().cpu().numpy()
    head = model.head_weights().detach().cpu().numpy()
    q, gamma = quantize_ternary(master)
    assert np.abs(head - q * gamma[:, None]).max() < 1e-6
    assert not torch.equal(model.head_weights(), model.emb.weight), "head is still the fp32 master"


def test_quantize_ste_error_falls_monotonically_with_levels():
    """Every extra level must buy accuracy, or the bit-width screen compares broken grids.

    This pins the bug that made an int8 embedding score worse than ternary (5.4514 against 5.0040):
    the grid was anchored at the row mean for every level count, so a fine grid clipped at one
    mean-absolute-value, and then anchored at the row max, which let one outlier stretch the step.
    """
    torch.manual_seed(0)
    w = torch.randn(32, 64)
    errs = [100 * (quantize_ste(w, levels) - w).abs().mean() / w.abs().mean()
            for levels in (2, 3, 4, 8, 16, 64, 255)]
    assert all(a > b for a, b in zip(errs, errs[1:], strict=False)), errs
    assert errs[-1] < 2.0, errs[-1]


def test_quantize_ste_at_three_levels_is_the_shipped_ternary_rule():
    torch.manual_seed(1)
    w = torch.randn(16, 32)
    q, gamma = quantize_ternary(w.numpy())
    assert torch.allclose(quantize_ste(w, 3), torch.tensor(q * gamma[:, None], dtype=torch.float32),
                          atol=1e-6)


def test_error_feedback_makes_the_grid_track_the_master_over_time():
    """The mechanism, not the loss: a master between two grid points must be reached on average.

    Plain ternary returns the same grid value every step, so its error is fixed. Error feedback moves
    the codes on the steps where the accumulated residual crosses a threshold, so the time-average of
    the used weights approaches the master.
    """
    from trainer.qat import ternary_ef

    torch.manual_seed(0)
    w = nn.Parameter(torch.tensor([[0.9, 0.3, 0.3, 0.3]]).repeat(8, 1))
    plain = quantize_ste(w, 3).detach()
    plain_err = (plain - w.detach()).abs().sum()

    err = torch.zeros_like(w.detach())
    acc = torch.zeros_like(w.detach())
    for _ in range(200):
        qd, err = ternary_ef(w, err)
        acc += qd
    ef_err = (acc / 200 - w.detach()).abs().sum()
    assert err.abs().max() <= 1e-6 + w.detach().abs().mean().item()
    assert ef_err < 0.5 * plain_err, "error feedback did not move the time-average (%.4f vs %.4f)" % (
        ef_err, plain_err)


def test_error_feedback_advances_once_per_weight_version():
    """A gradient-checkpoint recompute runs the forward twice on the same master.

    Advancing the residual on each forward would double-count the quantisation error and make a
    checkpointed run a different model from an unchecked one.
    """
    from trainer.qat import QATLinear

    torch.manual_seed(0)
    lin = QATLinear(nn.Linear(16, 8, bias=False), ef=True)
    x = torch.randn(4, 16)
    lin(x)
    first = lin.err.clone()
    lin(x)
    assert torch.equal(lin.err, first), "the residual advanced on a repeated forward"
    with torch.no_grad():
        lin.weight.add_(1e-3)  # what an optimiser step does
    lin(x)
    assert not torch.equal(lin.err, first), "the residual froze across a weight update"


def test_absmax_ste_reproduces_the_exported_four_bit_codes():
    """Training at the shipped width is only meaningful if the training grid IS the export grid."""
    import numpy as np
    import torch

    from trainer.export import _int_table
    from trainer.qat import absmax_ste
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    q = absmax_ste(w, 4)
    step = (w.abs().amax(dim=1, keepdim=True) / 7)
    assert torch.equal(q, torch.clamp(torch.round(w / step), -7, 7) * step)
    arrays, names = {}, []
    _int_table("w", w.numpy(), 4, arrays, names)
    raw = arrays["w"].reshape(-1).astype(np.int32)
    low = (raw & 0x0F) - 7
    high = ((raw >> 4) & 0x0F) - 7
    codes = np.empty(low.size + high.size, np.float32)
    codes[0::2], codes[1::2] = low, high
    assert np.allclose(codes * arrays["w|scale"].repeat(128), q.numpy().reshape(-1), atol=1e-6)


def test_absmax_ste_passes_a_gradient_through_the_rounding():
    import torch

    from trainer.qat import absmax_ste
    w = torch.randn(8, 16, requires_grad=True)
    absmax_ste(w, 4).sum().backward()
    assert w.grad is not None and float(w.grad.abs().sum()) > 0.0

def test_boundary_surrogate_changes_only_the_gradient():
    from trainer.qat import ternary_boundary, ternary_ste

    torch.manual_seed(0)
    w = torch.randn(32, 32, requires_grad=True)
    flat = ternary_ste(w)
    bnd = ternary_boundary(w, 0.5, 0.25)
    assert torch.equal(flat.detach(), bnd.detach()), "the forward value must be exactly the ternary grid"
    g_flat = torch.autograd.grad(flat.sum(), w, retain_graph=True)[0]
    g_bnd = torch.autograd.grad(bnd.sum(), w, retain_graph=True)[0]
    ratio = g_bnd / g_flat
    assert abs(ratio.mean().item() - 1.0) < 1e-5, "row normalisation must keep the mean gradient scale at 1"
    assert ratio.max().item() > 1.0 and ratio.min().item() < 1.0, "energy must move, not just scale"


def test_boundary_amplitude_above_one_is_rejected():
    from trainer.qat import ternary_boundary

    w = torch.randn(8, 8)
    with pytest.raises(ValueError, match="boundary amplitude"):
        ternary_boundary(w, 1.5)


def test_a_wider_dead_zone_zeroes_more_of_the_row():
    """T21.1: `t` is the dead zone in units of gamma, so a larger `t` must zero strictly more."""
    # row mean |w| = 1, so |w| IS r: 0.4 and 0.7 sit between the two dead zones and 1.9, 1.0 above both
    w = torch.tensor([[1.9, -1.0, 0.7, -0.4]])
    tight = ternary_ste(w, 0.5)
    wide = ternary_ste(w, 0.9)
    assert int((wide == 0).sum()) > int((tight == 0).sum())
    # t = 0.5 must still be the exporter's rule, bit for bit
    codes, gamma = quantize_ternary(w.numpy())
    assert torch.equal(tight, torch.from_numpy(codes * gamma))


def test_inference_caches_the_grid_and_invalidates_on_a_weight_change():
    """Decoding recomputed every matrix's ternary grid once per byte: 81% of 69 ms/byte (2026-12-02
    profile). Under no_grad the grid is cached per weight version, so the values must stay identical
    and a weight change must invalidate the cache."""
    torch.manual_seed(11)
    ref = nn.Linear(8, 6, bias=True)
    qat = QATLinear(ref)
    x = torch.randn(2, 8)
    with torch.no_grad():
        first = qat(x)
        second = qat(x)
        assert torch.equal(first, second)
        want = torch.nn.functional.linear(x, ternary_ste(ref.weight), ref.bias)
        assert torch.equal(first, want), "the cached grid must be the same grid"
        before = qat.quantised().clone()
        # copy_ is what load_state_dict and every optimiser step do, and it bumps _version;
        # `.data.add_` does not, which is why the cache is keyed on the version and not on identity.
        ref.weight.copy_(ref.weight + 0.75)
        after = qat.quantised().clone()
        assert not torch.equal(before, after), "a weight change must rebuild the grid"
        assert torch.equal(after, ternary_ste(ref.weight))
    # training still sees a live graph through the straight-through path
    with torch.enable_grad():
        out = qat(x).sum()
        out.backward()
        assert ref.weight.grad is not None and torch.isfinite(ref.weight.grad).all()


def test_activation_quantiser_passes_the_gradient_straight_through():
    """The quantiser is an autograd Function with an identity backward, which is cheaper than
    `q.detach() + (x - x.detach())`. Pinned on both granularities, on the degenerate all-zero row, and
    on a row whose absmax sits below the 1e-8 scale floor: that floor is the only case where the
    removed clamp could have bitten, so it is the case worth testing."""
    from trainer.qat import ActQuant

    torch.manual_seed(11)
    for gran in ("token", "tensor"):
        for tag, x in (
            ("randn", torch.randn(8, 16)),
            ("zeros", torch.zeros(8, 16)),
            ("below the floor", torch.full((8, 16), 1e-9)),
            ("one spike", torch.cat([torch.zeros(8, 15), torch.full((8, 1), 1e-6)], dim=1)),
        ):
            xin = x.clone().requires_grad_(True)
            got = ActQuant(gran)(xin)
            assert torch.isfinite(got).all(), "%s/%s produced a non-finite value" % (gran, tag)
            got.sum().backward()
            assert torch.equal(xin.grad, torch.ones_like(xin)), "STE must pass the gradient unchanged"
            step = got.detach().abs().amax(dim=-1, keepdim=True) / 127.0
            assert (got.detach() - xin.detach()).abs().max() <= float(step.max()) / 2 + 1e-9
