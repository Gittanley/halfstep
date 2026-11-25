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
