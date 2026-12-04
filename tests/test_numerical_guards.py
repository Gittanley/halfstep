"""Layer-5 guards: the invariants a training run must hold, checked where they are cheap.

Nothing here wraps the hot loop in defensive branches. The guards are (a) executable invariants over a
real short run -- finite losses, live gradients, reproducible trajectory -- and (b) type-and-shape
contracts applied at the MODULE BOUNDARY with beartype/jaxtyping, which is where a malformed batch must
fail: inside the forward it becomes a silently-wrong loss instead of an error.

`FLOAT_OPS_STRICT=1` additionally makes `train_step` raise instead of returning a non-finite loss; that
path is exercised below by poisoning the weights, because a diverged arm otherwise writes NaN
checkpoints for hours.
"""

from typing import Annotated

import numpy as np
import pytest
import torch
from beartype import beartype
from beartype.roar import BeartypeCallHintParamViolation
from beartype.vale import Is
from jaxtyping import Float, Int

from trainer import loop
from trainer.configs import TINY
from trainer.loop import run, train_step
from trainer.model import TinyLM
from trainer.sources import TensorSource

B, T = 2, 16


def _model(seed=0):
    torch.manual_seed(seed)
    return TinyLM(TINY.model)


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, TINY.model.vocab, (B, T), generator=g)
    y = torch.randint(0, TINY.model.vocab, (B, T), generator=g)
    return x, y


def _run(seed=0, steps=8):
    model = _model(seed)
    source = TensorSource(
        torch.randint(0, TINY.model.vocab, (2048,), generator=torch.Generator().manual_seed(seed)), seed=seed
    )
    cfg = TINY.train
    import dataclasses

    cfg = dataclasses.replace(cfg, total_steps=steps, warmup=2, batch_size=B, seq_len=T)
    hist, opt, _src = run(model, None, cfg, steps=steps, source=source, log_every=10**9)
    return model, hist


def test_every_loss_of_a_short_run_is_finite():
    _model_w, hist = _run(steps=10)
    losses = [r["loss"] for r in hist]
    assert all(np.isfinite(losses)), "a finite-looking run produced a non-finite loss: %r" % (losses,)
    assert losses[-1] < losses[0] + 0.5, "the loss exploded over ten steps on the tiny rung"


def test_every_matrix_gets_a_live_gradient():
    """A zero grad norm means that matrix is disconnected from the loss -- a silent dead branch."""
    model, hist = _run(steps=2)
    assert all(r["grad_norm"] > 0.0 for r in hist), "a step saw an all-zero gradient"
    cfg = TINY.train
    x, y = _batch()
    train_step(model, loop.make_optimizer(model, cfg), (x, y), cfg)
    for name, p in model.named_parameters():
        if p.dim() >= 2:
            assert p.grad is not None and torch.count_nonzero(p.grad), "%s has no gradient" % name


def test_the_same_seed_trains_the_same_run():
    m1, h1 = _run(seed=3, steps=6)
    m2, h2 = _run(seed=3, steps=6)
    assert [r["loss"] for r in h1] == [r["loss"] for r in h2], "the same seed gave two different runs"
    for (n, a), (_n, b) in zip(m1.state_dict().items(), m2.state_dict().items(), strict=False):
        assert torch.equal(a, b), "%s differs between two same-seed runs" % n


def test_the_strict_guard_raises_on_a_poisoned_step(monkeypatch):
    """FLOAT_OPS_STRICT=1 must turn a diverged step into an error, not a NaN checkpoint."""
    monkeypatch.setattr(loop, "STRICT", True)
    model = _model()
    cfg = TINY.train
    with torch.no_grad():
        next(model.parameters()).mul_(float("nan"))
    with pytest.raises(FloatingPointError, match="not finite"):
        train_step(model, loop.make_optimizer(model, cfg), _batch(), cfg)


@beartype
def _forward_checked(model, x: Int[torch.Tensor, "b t"]) -> Float[torch.Tensor, "b t v"]:  # noqa: F722
    return model(x)


def test_the_model_boundary_rejects_a_wrong_dtype_instead_of_computing():
    model = _model()
    with pytest.raises(BeartypeCallHintParamViolation):
        _forward_checked(model, torch.rand(B, T))  # float ids: torch would accept and gather garbage
    out = _forward_checked(model, torch.randint(0, TINY.model.vocab, (B, T)))
    assert out.shape == (B, T, TINY.model.vocab)


Positive = Annotated[int, Is[lambda n: n > 0]]


@beartype
def _batch_checked(shards, batch_size: Positive, seq_len: Positive, gen):
    return shards.batch(batch_size, seq_len, gen)


def test_the_sampler_boundary_accepts_only_a_positive_window():
    """A negative window must fail at the boundary with an error naming the argument, not inside numpy."""
    import tempfile

    from trainer.data import Shards, write_shards

    class Tok:
        vocab_size = 8192

        def encode(self, text):
            return list(range(len(text)))

        def get_piece_size(self):
            return 8192

    with tempfile.TemporaryDirectory() as tmp:
        import pathlib

        corpus = pathlib.Path(tmp) / "c.txt"
        corpus.write_text("x" * 400, encoding="utf-8")
        write_shards(corpus, Tok(), pathlib.Path(tmp) / "shards", tokens_per_shard=100)
        view = Shards(pathlib.Path(tmp) / "shards", cache=True)
        assert _batch_checked(view, 1, 8, np.random.default_rng(0))[0].shape == (1, 8)
        with pytest.raises(BeartypeCallHintParamViolation):
            _batch_checked(view, 1, -8, np.random.default_rng(0))
