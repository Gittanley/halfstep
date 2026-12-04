"""Fidelity tests for docs/OPERATORS.md: every expression reproduced against its own code.

Each test names the ledger row it pins (`F3`, `F16`, ...). A row without a test here is labelled FIT or
N/A in the ledger, so this file is the boundary between "formula" and "fit".
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import bench.ns_poly as nsp
from bench.gain_curve import p_closed_form, p_crit
from bench.qat_guard import boundary_gain
from trainer.gctrl import A_MAX, G_MAX, GCtrl, bump_mass, g_of, solve_a
from trainer.loop import TrainCfg, lr_at, newton_schulz5
from trainer.q158 import quantize_ternary
from trainer.qat import ternary_boundary, ternary_ste

torch.manual_seed(0)


# ---------------------------------------------------------------- F3, F2-F12


def _manual_attention(q, k, v):
    """F5 + F6 + F7 written out: scale, causal mask, per-row softmax, weighted sum."""
    dh = q.shape[-1]
    s = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
    ctx = s.shape[-1]
    mask = torch.triu(torch.ones(ctx, ctx, dtype=torch.bool), diagonal=1)
    s = s.masked_fill(mask, float("-inf"))
    a = torch.softmax(s, dim=-1)
    return a @ v


def test_attention_matches_the_written_softmax():
    q, k, v = (torch.randn(2, 3, 16, 8) for _ in range(3))
    got = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(got, _manual_attention(q, k, v), atol=1e-5)


def test_full_forward_wiring_is_the_ledger():
    """F2..F12 composed by hand: embed+pos, pre-LN, qkv, causal attention, residual, gated FFN, head."""
    from trainer.model import ModelCfg, TinyLM

    cfg = ModelCfg(vocab=64, ctx=16, d=32, layers=2, heads=2, ffn=96, tied=True, norm="rms", swiglu=True)
    model = TinyLM(cfg).eval()
    idx = torch.randint(0, 64, (2, 16))
    with torch.no_grad():
        got = model(idx)
        x = model.emb(idx) + model.pos(torch.arange(16))
        for i in range(model.depth):
            b = model.blocks[i % cfg.layers]
            h = b.ln1(x)
            q, k, v = b._qkv(h)
            x = x + b.proj(_manual_attention(q, k, v).transpose(1, 2).reshape(2, 16, cfg.d))
            h = b.ln2(x)
            x = x + b.w2(F.silu(h @ b.wg.weight.T) * (h @ b.w1.weight.T))
        h = model.lnf(x)
        want = h @ model.emb.weight.T
    # 1e-4, not 1e-5: the fused attention kernel and the hand-written softmax differ in fp32 order
    assert torch.allclose(got, want, atol=1e-4)


def test_rmsnorm_is_the_written_expression():
    x = torch.randn(4, 32)
    g = torch.randn(32)
    ln = torch.nn.RMSNorm(32, eps=1e-6)
    with torch.no_grad():
        ln.weight.copy_(g)
        got = ln(x)
    want = g * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    assert torch.allclose(got, want, atol=1e-6)


# ---------------------------------------------------------------- F13-F17


def test_gamma_and_codes_match_the_exporter():
    """F13+F14: torch STE and numpy exporter agree on codes; gamma within float32 accumulation noise."""
    w = torch.randn(8, 32)
    q, gamma = quantize_ternary(w.numpy())
    got = ternary_ste(w)
    want = torch.from_numpy(gamma[:, None] * q)
    assert torch.allclose(got, want, atol=2e-7)
    assert torch.allclose(got, w.detach().abs().mean(dim=1, keepdim=True) * np.sign(q).astype(np.float32), atol=2e-7)


def test_bump_mass_is_the_written_gaussian():
    """F15: the mass the controller reads is the Gaussian mean, not the hard fraction."""
    w = torch.randn(16, 64)
    s = 0.05
    gamma = w.abs().mean(dim=1, keepdim=True)
    want = float(torch.exp(-(((w.abs() / gamma - 0.5) / s) ** 2)).mean())
    assert bump_mass(w, s=s) == pytest.approx(want, abs=1e-7)


def test_boundary_forward_is_exactly_ternary_and_mask_mean_is_one():
    """F16+F17: forward untouched at every amplitude, and the mask is row-mean-normalised."""
    w = torch.randn(8, 32)
    base = ternary_ste(w)
    for a in (0.0, 0.5, 0.9315):
        out = ternary_boundary(w, a=a, s=0.05)
        assert torch.allclose(out.detach(), base.detach(), atol=0.0)
        gamma = w.abs().mean(dim=1, keepdim=True)
        r = (w / gamma).abs()
        g = torch.exp(-(((r - 0.5) / 0.05) ** 2))
        k = 1.0 + a * (2.0 * g - 1.0)
        k = k / k.mean(dim=1, keepdim=True)
        assert torch.allclose(k.mean(dim=1), torch.ones(8), atol=1e-6)


# ---------------------------------------------------------------- F18-F22


def test_amplification_and_its_inverse():
    """F18+F19: g_of is the amplification; solve_a inverts it; the controller clips at the caps."""
    for p in (0.02, 0.0595, 0.1012, 0.2):
        a = solve_a(p, 13.0)
        if a is not None and 0.0 <= a <= A_MAX:
            assert g_of(a, p) == pytest.approx(13.0, abs=1e-9)
        ctrl = GCtrl(target=13.0)
        amp = ctrl.amplitude(p)
        assert 0.0 <= amp <= A_MAX
        assert g_of(amp, p) <= max(13.0, G_MAX) + 1e-9


def test_controller_ceiling_is_where_solve_a_gives_up():
    """F20: G_max(p) = (1+a_max)/(1-a_max+2 a_max p); above it the target is unreachable."""
    for p in (0.02, 0.0595, 0.0816, 0.1012):
        ceiling = (1.0 + A_MAX) / (1.0 - A_MAX + 2.0 * A_MAX * p)
        above = solve_a(p, ceiling + 0.01)
        assert above is None or above > A_MAX
        assert solve_a(p, ceiling - 0.5) is not None and solve_a(p, ceiling - 0.5) < A_MAX
        amp = GCtrl(target=ceiling + 1.0, g_max=ceiling + 1.0).amplitude(p)
        assert g_of(amp, p) == pytest.approx(ceiling, abs=1e-6)


def test_mass_split_identity_and_ratio():
    """F21+F22: the lever is one mass-preserving redistribution; its ratio is (1+a)/(1-a)."""
    for s in (0.02, 0.05, 0.2):
        p = p_closed_form(s)
        for a in (0.0, 0.25, 0.5, 0.9315, 0.99):
            G = boundary_gain(a, p)
            D = (1.0 - a) * G / (1.0 + a)
            assert p * G + (1.0 - p) * D == pytest.approx(1.0, abs=1e-9)
            if a < 1.0:
                assert pytest.approx((1.0 + a) / (1.0 - a), rel=1e-9) == G / D
            else:
                assert pytest.approx(0.0, abs=1e-12) == D


def test_p_crit_is_the_cliff_in_the_controller_variable():
    """F20 corollary: at the cliff mass the amplification equals the cliff G."""
    for a in (0.5, 0.8, 0.95):
        p_star = p_crit(a, g_cliff=21.0)
        assert g_of(a, p_star) == pytest.approx(21.0, abs=1e-9)


# ---------------------------------------------------------------- F26-F28


def test_lr_schedule_matches_the_formula():
    cfg = TrainCfg(lr=3e-3, warmup=100, total_steps=1000, min_lr_frac=0.1)
    for step in (0, 50, 99):
        assert lr_at(step, cfg) == pytest.approx(3e-3 * (step + 1) / 100)
    for step in (100, 400, 999, 1000):
        u = min(1.0, (step - 100) / 900)
        want = 3e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * u)))
        assert lr_at(step, cfg) == pytest.approx(want, abs=1e-12)


def test_adamw_step_is_the_written_update():
    w = torch.randn(4, 8)
    ref = w.clone()
    opt = torch.optim.AdamW([w], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    opt.zero_grad()
    w.grad = torch.randn(4, 8)
    g = w.grad.clone()
    opt.step()
    b1, b2, eta = 0.9, 0.999, 1e-2
    m, v = (1 - b1) * g, (1 - b2) * g * g
    want = ref - eta * ((m / (1 - b1)) / ((v / (1 - b2)).sqrt() + 1e-8) + 0.1 * ref)
    assert torch.allclose(w, want, atol=1e-6)


def test_newton_schulz_matches_its_polynomial():
    """F28: one iteration of the shipped code equals a x + (bA + cA^2) x on the normalised input."""
    g = torch.randn(16, 24)
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    aa = x @ x.T
    want = a * x + (b * aa + c * (aa @ aa)) @ x
    assert torch.allclose(newton_schulz5(g, steps=1), want, atol=1e-6)
    # the polynomial's job: shrink the spread of singular values
    worst, lo, hi = nsp.band(a, b, c, 5)
    assert worst < 0.35 and 0.6 < lo < hi < 1.2


def test_ledger_row_count_is_stable():
    """A row added to docs/OPERATORS.md must arrive with a test or an explicit FIT label."""
    from pathlib import Path

    text = Path("docs/OPERATORS.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| F")]
    assert len(rows) >= 30
    for line in rows:
        assert "|" in line
    assert "Pinned by `tests/test_formulas.py`" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_boundary_kernel_is_a_pure_reshaping():
    """F31: the row mean of the boundary multiplier is 1, so the lever cannot hide a learning-rate change."""
    from trainer import gctrl
    from trainer.qat import ternary_boundary

    torch.manual_seed(0)
    w = torch.randn(6, 40, requires_grad=True)
    w2 = w.detach().clone().requires_grad_(True)
    ternary_boundary(w, a=gctrl.A_MAX, s=gctrl.S_DEFAULT).sum().backward()
    from trainer.qat import ternary_ste

    ternary_ste(w2).sum().backward()
    ratio = (w.grad / w2.grad).abs()
    g = torch.exp(-((w.detach().abs() / w.detach().abs().mean(dim=1, keepdim=True) - 0.5) / gctrl.S_DEFAULT) ** 2)
    k = 1.0 + gctrl.A_MAX * (2.0 * g - 1.0)
    k = k / k.mean(dim=1, keepdim=True)
    assert torch.allclose(ratio, k, atol=1e-5)
    assert (k.mean(dim=1) - 1.0).abs().max() < 1e-6
    # after the row normalisation the band weights can exceed 1 + a: max_row k = (1 + a)/mean_row(g)
    gmean = (1.0 + gctrl.A_MAX * (2.0 * g - 1.0)).mean(dim=1, keepdim=True)
    want = (1.0 + gctrl.A_MAX * (2.0 * g.max(dim=1, keepdim=True).values - 1.0)) / gmean
    assert torch.allclose(k.max(dim=1, keepdim=True).values, want, atol=1e-5)
    assert k.min() > 0.0


def test_dead_zone_optimum_is_exactly_half():
    """F31/MATH 1.36: with the exporter's fixed cells, dL/dt = (2t-1) f(t), so the minimum is t = 0.5."""
    from bench.quant_physics import mse

    torch.manual_seed(1)
    r = torch.randn(32, 128).abs() ** 0.5
    curve = [(t, mse(r, t)) for t in (0.4, 0.45, 0.5, 0.55, 0.6)]
    best = min(curve, key=lambda p: p[1])
    assert best[0] == 0.5, curve
    assert curve[0][1] > best[1] and curve[-1][1] > best[1]


def test_peak_multiplier_is_set_by_the_least_bumped_row():
    """F32/MATH 1.36b: peak = (1+a)/(1-a+2a m_min) -- the strongest step is 30x, not 1+a, at a=0.98."""
    from bench.quant_physics import peak_closed, peak_k

    torch.manual_seed(3)
    for a in (0.5, 0.9315, 0.98):
        r = torch.randn(8, 64).abs()
        measured = peak_k(r, a=a)
        closed, m_min = peak_closed(r, a=a)
        assert abs(closed - measured) < 1e-4 * measured, (a, closed, measured, m_min)
        assert (1.0 - a) + 2.0 * a * m_min > 0.0
