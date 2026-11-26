"""CG on HVPs must produce a step that actually lowers the loss, and its quadratic prediction must
agree with the measured drop on the same batches."""

import torch

from bench.hess_scale import quad_model
from bench.newton_scales import cg, eval_loss_weights, rows_weights
from trainer.configs import get
from trainer.model import TinyLM


def _setup(seed=0):
    torch.manual_seed(seed)
    cfg = get("micro").model
    cfg = type(cfg)(**{**cfg.__dict__, "ctx": 16})
    model = TinyLM(cfg).eval()
    base = {n: p.detach().clone() for n, p in model.named_parameters()}
    names = [n for n, p in base.items() if p.dim() == 2]
    batches = [(torch.randint(0, cfg.vocab, (2, cfg.ctx)), torch.randint(0, cfg.vocab, (2, cfg.ctx))) for _ in range(2)]
    return model, base, names, batches


def test_cg_lowers_the_loss_and_its_prediction_is_in_the_right_ballpark():
    model, base, names, batches = _setup()
    g, x = cg(model, base, names, batches, "cpu", damp=1e-3, iters=3)
    delta = {n: x[n].clamp(-0.05, 0.05) for n in names}
    before = eval_loss_weights(model, base, batches, "cpu")
    after = eval_loss_weights(model, rows_weights(base, names, delta), batches, "cpu")
    assert after < before, (before, after)
    ratio = {n: 1.0 + delta[n] for n in names}
    res = quad_model(model, base, ratio, batches, "cpu", lambda r: {n: v - 1.0 for n, v in r.items()})
    assert abs(res["pred"] - res["measured"]) < 0.25 * abs(res["measured"]) + 1e-4, res
