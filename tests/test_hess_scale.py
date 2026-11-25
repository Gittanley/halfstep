"""The exact quadratic model is only a probe: it must reproduce a small perturbation's true cost and
it must stop working when the perturbation leaves the region where a second-order expansion holds."""

import torch

from bench.hess_scale import quad_model
from trainer.configs import get
from trainer.model import TinyLM


def _setup(seed=0, amp=0.01):
    torch.manual_seed(seed)
    cfg = get("micro").model
    cfg = type(cfg)(**{**cfg.__dict__, "ctx": 16})
    model = TinyLM(cfg).eval()
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    gen = torch.Generator().manual_seed(seed)
    ratio = {n: 1.0 + amp * torch.rand(p.shape[0] if p.dim() == 2 else 1, generator=gen) for n, p in base.items()}
    batches = [(torch.randint(0, cfg.vocab, (2, cfg.ctx)), torch.randint(0, cfg.vocab, (2, cfg.ctx))) for _ in range(2)]
    return model, base, ratio, batches, cfg


def test_the_quadratic_model_reproduces_a_small_perturbation():
    model, base, ratio, batches, _ = _setup()
    res = quad_model(model, base, ratio, batches, "cpu", lambda r: {n: v - 1.0 for n, v in r.items()})
    assert abs(res["pred"] - res["measured"]) < 0.05 * abs(res["measured"]) + 1e-4, res


def test_the_expansion_breaks_on_a_large_perturbation():
    model, base, ratio, batches, _ = _setup(amp=0.6)
    res = quad_model(model, base, ratio, batches, "cpu", lambda r: {n: v - 1.0 for n, v in r.items()})
    assert abs(res["pred"] - res["measured"]) > 0.05 * abs(res["measured"]) + 1e-4, res
