"""The 8-bit optimizer state has to survive curvature spanning decades, which is what the log2
domain buys. A toy quadratic is enough: fp32 Adam's v spans 14 decades on it, and the sqrt-domain
encoder measured a 1.032x error where the log2 encoder measures 1.0004x."""

import torch

from trainer.opt8 import Adam8


def _run(seed=0, steps=20):
    g = torch.Generator().manual_seed(seed)
    tgt = torch.randn(4096, generator=g)
    curv = torch.exp(torch.empty(4096).uniform_(-12, 2, generator=g))
    w_f32, w_8 = torch.zeros(4096), torch.zeros(4096)
    o32 = torch.optim.Adam([w_f32], lr=1e-2, weight_decay=0.01)
    o8 = Adam8([w_8], lr=1e-2, weight_decay=0.01)
    for _ in range(steps):
        for w, o in ((w_f32, o32), (w_8, o8)):
            w.grad = curv * (w - tgt) * 2
            o.step()
    loss = lambda w: (curv * (w - tgt) ** 2).sum().item()  # noqa: E731
    return loss(w_f32), loss(w_8), o8


def test_eight_bit_moments_track_fp32_adam_on_curvature_spanning_fourteen_decades():
    base, got, o8 = _run()
    assert 0.98 < got / base < 1.02, (got, base)


def test_the_state_is_two_bytes_per_parameter_against_eights():
    _, _, o8 = _run(steps=3)
    n = 4096
    assert o8.state_bytes() <= 2.2 * n
    assert o8.state_bytes() < 0.3 * 8 * n
