import torch

from trainer.steopt import _make_aug, _make_aug_p, _make_aug_sched


def _units(seed=0):
    g = torch.Generator().manual_seed(seed)
    mh = torch.randn(256, generator=g).abs() + 0.01
    vh = torch.rand(256, generator=g) + 0.01
    return torch.randn(256, generator=g), mh, vh


def test_aug_p2_reproduces_aug():
    g, mh, vh = _units()
    assert torch.allclose(_make_aug_p(0.1119, 2.0)(g, mh, vh), _make_aug(0.1119)(g, mh, vh))


def test_aug_p4_is_a_different_normaliser():
    g, mh, vh = _units()
    a = _make_aug(0.1119)(g, mh, vh)
    b = _make_aug_p(0.1119, 4.0)(g, mh, vh)
    assert float((a - b).abs().mean()) > 1e-3


def test_aug_sched_starts_at_aug_and_decays_to_plain_adam():
    g, mh, vh = _units()
    sched = _make_aug_sched(0.1119, 0.671, 100)
    assert torch.allclose(sched(g, mh, vh, 0), _make_aug(0.1119)(g, mh, vh))
    assert torch.allclose(sched(g, mh, vh, 100), mh / (torch.sqrt(vh) + 1e-8))
    early = float((sched(g, mh, vh, 10) - mh / (torch.sqrt(vh) + 1e-8)).abs().mean())
    late = float((sched(g, mh, vh, 90) - mh / (torch.sqrt(vh) + 1e-8)).abs().mean())
    assert early > late


def test_fused_rule_step_matches_the_torch_path():
    """The CUDA kernel must reproduce the torch update, else every arm it trains is a new arm."""
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from trainer.steopt import RuleAdamW

    torch.manual_seed(0)
    base = [torch.nn.Parameter(torch.randn(64, 96, device="cuda") * 0.02) for _ in range(3)]
    grads = [torch.randn_like(p) * 0.01 for p in base]
    for rule in ("adam", "grad", "aug"):
        got = []
        for fused in (False, True):
            p = [torch.nn.Parameter(t.clone()) for t in base]
            opt = RuleAdamW(p, rule=rule, lr=1e-3, weight_decay=0.1)
            if not fused:
                opt.mode = None  # force the torch path; the kernel is what is on trial
            for _ in range(5):
                for q, gr in zip(p, grads, strict=True):
                    q.grad = gr.clone()
                opt.step()
            got.append([t.detach().clone() for t in p])
        for a, b in zip(got[0], got[1], strict=True):
            rel = float((a - b).abs().max() / b.abs().max())
            assert rel < 1e-6, "%s: fused step differs from torch at %.2e" % (rule, rel)


def test_int_path_keeps_the_rule_on_the_torch_path():
    """Fused rule updates stall behind int gradients (measured, unexplained), so int runs must not take them."""
    import dataclasses

    from trainer.configs import get
    from trainer.loop import make_optimizer
    from trainer.model import TinyLM

    cfg = dataclasses.replace(get("tiny").train, opt="rule_adam")
    fp32 = make_optimizer(TinyLM(get("tiny").model), cfg)
    int_cfg = dataclasses.replace(cfg, int_gemm=True)
    ints = make_optimizer(TinyLM(dataclasses.replace(get("tiny").model, int_gemm=True)), int_cfg)
    assert fp32.mode == 0
    assert ints.mode is None
