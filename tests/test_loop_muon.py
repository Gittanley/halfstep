"""The shipped Muon's two arithmetic changes must not change the iterate: only the launch count."""

from __future__ import annotations

import torch

from trainer.loop import Muon


def _tensors():
    g = torch.Generator().manual_seed(0)
    return [torch.randn(8, 8, generator=g), torch.randn(8, 8, generator=g), torch.randn(4, 8, generator=g)]


def _two_steps(opt, params):
    for step in range(2):
        for p in params:
            p.grad = torch.full_like(p, 0.1 * (step + 1))
            p.grad[0, 0] = 1.0  # a heavy tail, so the two paths see a non-trivial spectrum
        opt.step()


def test_batched_matches_per_matrix_over_two_steps():
    plain = [t.clone().requires_grad_(True) for t in _tensors()]
    batched = [t.clone().requires_grad_(True) for t in _tensors()]
    _two_steps(Muon(plain, lr=0.02), plain)
    _two_steps(Muon(batched, lr=0.02, batch_ns=True), batched)
    worst = max(float((a - b).detach().abs().max()) for a, b in zip(plain, batched, strict=True))
    assert worst < 1e-5, worst


def test_an_excluded_matrix_takes_the_adam_path():
    """The tied embedding is 36% of NS flops: excluded, its first step must be Adam's uniform
    `lr * m/sqrt(v)` scale, where an orthogonalised step would not be uniform across coordinates."""
    params = _tensors()
    skip = params[1]
    before = skip.detach().clone()
    opt = Muon([params[0], skip], lr=0.02, exclude=[skip])
    for p in (params[0], skip):
        p.grad = torch.full_like(p, 0.5)
    opt.step()
    assert "v" in opt.state[skip], "an excluded matrix must carry AdamW's second moment"
    ratio = (before - skip.detach()) / 0.02  # identical in every coordinate on the Adam path
    assert float(ratio.std()) < 1e-6, float(ratio.std())


def test_ns4_refit_band_beats_stock_five_INSIDE_the_fitted_grid():
    """The band claim is scoped to the grid the coefficients were refit on (`bench/ns_poly.py`).

    Outside it the refit is WORSE, not better: a spectrum reaching below s = 0.01 leaves the minimax
    interval and the 4-iteration map diverges there (measured 0.746 against stock-5's 0.316 on a
    logspace(0, -2) spectrum). Whether real gradients stay inside the grid is the training arm's question.
    """
    from bench.ns_poly import band
    from trainer.loop import NS_REFIT4, NS_STOCK

    stock = band(*NS_STOCK, 5)[0]
    refit = band(*NS_REFIT4, 4)[0]
    assert refit < stock / 2, (refit, stock)  # measured 0.1206 vs 0.3182


def test_opt_flag_reaches_the_optimizer():
    from trainer.configs import get
    from trainer.loop import make_optimizer
    from trainer.model import TinyLM

    rung = get("micro")
    for name, want in (("muon_batch_noemb", (5, True)), ("muon_batch_noemb_ns4", (4, True)), ("muon", (5, False))):
        opt_cfg = type(rung.train)(**{**rung.train.__dict__, "opt": name})
        opt = make_optimizer(TinyLM(rung.model), opt_cfg)
        assert (opt.ns_steps, opt.batch_ns) == want, (name, opt.ns_steps, opt.batch_ns)
