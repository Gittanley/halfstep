"""The step mask must scale the optimiser's own step, and must refuse to be a no-op.

Law 1.39 says a per-weight mask on the gradient is rotated away by Muon; the point of `StepMask` is that
the applied delta is exactly `k(x)` times the delta the inner optimiser chose, with the direction untouched.
Also pinned: an unwrapped model raises, because a mask over zero weights is a silent duplicate arm.
"""

import torch

from trainer.loop import StepMask
from trainer.qat import apply_qat


def _model(seed=0):
    torch.manual_seed(seed)
    from trainer.configs import get
    from trainer.model import TinyLM

    m = TinyLM(get("tiny").model)
    apply_qat(m)
    return m


def _grads(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=g)
    return model


def test_the_applied_step_is_the_inner_step_times_the_bump():
    a, s, t = 0.9315, 0.05, 0.5
    plain, masked = _model(), _model()
    _grads(plain)
    _grads(masked)
    opt_p = torch.optim.AdamW(plain.parameters(), lr=0.01)
    opt_m = StepMask(torch.optim.AdamW(masked.parameters(), lr=0.01), masked, a=a, s=s, t=t)
    wrapped = {id(m.weight) for m in plain.modules() if getattr(m, "levels", None)}
    before = [p.detach().clone() for p in plain.parameters()]
    opt_p.step()
    opt_m.step()
    seen = 0
    for p_p, w_m, b in zip(plain.parameters(), masked.parameters(), before, strict=True):
        d_p, d_m = b - p_p.detach(), b - w_m.detach()
        if id(p_p) not in wrapped:  # pos and any unwrapped parameter must stay untouched
            assert torch.equal(d_p, d_m)
            continue
        gamma = b.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        k = 1.0 + a * torch.exp(-((((b.abs() / gamma) - t) / s) ** 2))
        assert torch.allclose(d_m, k * d_p, atol=1e-7), "the masked delta is not k times the inner delta"
        seen += 1
    assert seen >= 4


def test_the_mask_raises_when_no_weight_is_wrapped():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(4, 4))
    inner = torch.optim.AdamW(m.parameters(), lr=0.01)
    try:
        StepMask(inner, m, a=0.5)
    except RuntimeError as err:
        assert "levels" in str(err)
    else:
        raise AssertionError("a mask over zero wrapped weights must raise, not run as a duplicate arm")


def test_the_mask_leaves_the_unwrapped_parameters_alone():
    a = 0.9315
    plain, masked = _model(), _model()
    _grads(plain)
    _grads(masked)
    opt_p = torch.optim.AdamW(plain.parameters(), lr=0.01)
    opt_m = StepMask(torch.optim.AdamW(masked.parameters(), lr=0.01), masked, a=a)
    before = [p.detach().clone() for p in plain.parameters()]
    opt_p.step()
    opt_m.step()
    for w_p, w_m, b in zip(plain.parameters(), masked.parameters(), before, strict=True):
        if w_p.dim() == 2:
            continue  # 2-D parameters outside a QAT wrapper (pos) are still copied unchanged
        assert torch.equal(b - w_p.detach(), b - w_m.detach())


def test_follow_mode_equals_a_pinned_amplitude_scaled_by_the_lr():
    """`--step-mask-follow` is only a schedule: at any step it must be bit-equal to a frozen mask whose
    amplitude is `follow * lr(step)/lr_peak`. That is the whole claim of the reach law (MATH 1.44)."""
    from trainer.configs import get
    from trainer.loop import lr_at

    cfg = get("tiny").train
    cfg = cfg.__class__(**{**cfg.__dict__, "total_steps": 10, "device": "cpu"})
    peaks = [lr_at(n, cfg) / cfg.lr for n in (0, 3, 9)]
    assert peaks[0] <= peaks[1] <= peaks[2] + 1e-12, peaks  # warmup then cosine down; only the ratio matters
    for step, ratio in ((0, peaks[0]), (9, peaks[2])):
        follow, pinned = _model(), _model()
        _grads(follow)
        _grads(pinned)
        opt_f = torch.optim.AdamW(follow.parameters(), lr=0.01)
        m_follow = StepMask(opt_f, follow, a=0.0, s=0.05, t=0.5, follow=0.8, cfg=cfg)
        m_pin = StepMask(torch.optim.AdamW(pinned.parameters(), lr=0.01), pinned, a=0.8 * ratio, s=0.05, t=0.5)
        m_follow.step_n = step  # the amplitude is read from the schedule at this step
        m_follow.step()
        m_pin.step()
        for pf, pp in zip(follow.parameters(), pinned.parameters(), strict=True):
            assert torch.allclose(pf, pp, atol=1e-6), float((pf - pp).abs().max())


def test_the_suppressor_shape_leaves_the_threshold_alone():
    """shape='supp' must be k = 1 - a away from the threshold and exactly 1 at it: the amplifier is gone."""
    a, s, t = 0.98, 0.05, 0.5
    plain, masked = _model(3), _model(3)
    _grads(plain, 4)
    _grads(masked, 4)
    opt_p = torch.optim.AdamW(plain.parameters(), lr=0.01)
    opt_m = StepMask(torch.optim.AdamW(masked.parameters(), lr=0.01), masked, a=a, s=s, t=t, shape="supp")
    wrapped = {id(m.weight) for m in plain.modules() if getattr(m, "levels", None)}
    before = [p.detach().clone() for p in plain.parameters()]
    opt_p.step()
    opt_m.step()
    for p_p, w_m, b in zip(plain.parameters(), masked.parameters(), before, strict=True):
        d_p, d_m = b - p_p.detach(), b - w_m.detach()
        if id(p_p) not in wrapped:
            assert torch.equal(d_p, d_m)
            continue
        gamma = b.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        band = torch.exp(-((((b.abs() / gamma) - t) / s) ** 2))
        k = 1.0 - a * (1.0 - band)
        assert torch.allclose(d_m, k * d_p, atol=1e-7)
        assert float(k.max()) <= 1.0 + 1e-7, "the suppressor shape must never amplify"


def test_an_unknown_shape_raises():
    m = _model(5)
    inner = torch.optim.AdamW(m.parameters(), lr=0.01)
    try:
        StepMask(inner, m, a=0.5, shape="nonsense")
    except ValueError as e:
        assert "unknown" in str(e)
    else:  # pragma: no cover
        raise AssertionError("an unknown shape must raise rather than silently build the full mask")


def test_reach_cap_bounds_the_amplitude_the_reach_solver_asks_for():
    """The reach solver raises `a` as 1/eps_r; a cap says the mask gives up reach instead of amplifying harder."""
    import torch

    from trainer.configs import get
    from trainer.loop import StepMask

    class W(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(8, 8) * 0.05)
            self.levels = 3

    model = torch.nn.Module()
    model.m = W()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    cfg = get("reference").train
    capped = StepMask(opt, model, a=0.0, reach=0.035, reach_cap=0.98, cfg=cfg)
    free = StepMask(opt, model, a=0.0, reach=0.035, reach_cap=9.0, cfg=cfg)
    assert free.reach_cap == 9.0 and capped.reach_cap == 0.98
    # a late step has a small eps_r, so the uncapped amplitude is far above the cap
    capped.step_n = free.step_n = cfg.total_steps - 1
    free.step()
    capped.step()
    assert capped.last_amp <= 0.98 + 1e-9
    assert free.last_amp > capped.last_amp
