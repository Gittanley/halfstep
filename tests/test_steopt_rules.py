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


def test_a_fused_weight_write_does_not_leave_a_stale_int8_head():
    """The head packs its weight on `_version`, and a kernel write does not bump it (2026-11-26 bug).

    The symptom was a train-mode loss that disagreed with a fresh model holding a bit-identical copy of
    the same weights: the head kept its step-0 int8 scale. Same weights must read the same loss.
    """
    import dataclasses

    import numpy as np
    import torch

    from trainer.configs import get
    from trainer.data import Shards
    from trainer.model import TinyLM
    from trainer.steopt import RuleAdamW

    if not torch.cuda.is_available():
        return
    cfg = dataclasses.replace(get("tiny").model, int_gemm=True, int_dw=True, int_head=True)
    batch = torch.from_numpy(
        Shards("data/shards_valid").batch(4, 64, np.random.default_rng(7))[0][:, : cfg.ctx].astype("int64")
    ).to("cuda")
    torch.manual_seed(0)
    live = TinyLM(cfg).to("cuda")
    opt = RuleAdamW([{"params": list(live.parameters()), "weight_decay": 0.1}], rule="adam", lr=1.5e-3)
    torch.manual_seed(500)
    loss = live.loss(live(batch[:, :-1]), batch[:, 1:])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    assert opt.mode is not None, "this test is about the fused path"

    def read(m):
        torch.manual_seed(501)
        with torch.no_grad():
            return float(m.loss(m(batch[:, :-1]), batch[:, 1:]))

    fresh = TinyLM(cfg).to("cuda")
    with torch.no_grad():
        for name, p in fresh.named_parameters():
            p.copy_(dict(live.named_parameters())[name])
    assert abs(read(live) - read(fresh)) < 1e-5, "a stale packed head makes identical weights read differently"
