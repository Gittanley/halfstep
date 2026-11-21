import os

import pytest
import torch

from trainer import determinism
from trainer.configs import MICRO
from trainer.data import Shards, write_shards
from trainer.loop import make_optimizer, run
from trainer.model import TinyLM
from trainer.sources import ShardSource

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class _FakeTok:
    """Byte tokens; the vocab must match MICRO's 8192, so map bytes into 0..255 and pad."""

    vocab_size = 8192

    def get_piece_size(self):
        return 8192

    def encode(self, text):
        return list(text.encode("utf-8"))


def test_enable_sets_both_switches(monkeypatch):
    monkeypatch.delenv(determinism.ENV, raising=False)
    status = determinism.enable()
    assert determinism.enabled()
    assert determinism.ENV in os.environ
    assert "deterministic algorithms on" in status


def test_enable_is_idempotent():
    determinism.enable()
    determinism.enable()
    assert determinism.enabled()


@needs_cuda
def test_repeated_gpu_runs_are_bit_identical(tmp_path):
    """The verification line for the determinism claim.

    Measured on this machine with enable() NOT called, on the shard path: four 60-step runs
    ended at 5.0717 / 5.0448 / 5.0288 / 5.0947 and three 200-step runs at 3.9926 / 3.9546 /
    3.9608. With enable() every repeat is bit-identical.

    The flat-tensor path happens to be reproducible even with determinism off, which is why
    this test uses shards: a tensor-only version would pass while the real training path
    stayed unreproducible, and would have no power.
    """
    corpus = tmp_path / "c.txt"
    corpus.write_bytes((b"the quick brown fox jumps over the lazy dog. " * 4000)[:120000])
    out = tmp_path / "shards"
    write_shards(corpus, _FakeTok(), out, tokens_per_shard=16384)

    determinism.enable()
    a = _one_run(20, out)
    b = _one_run(20, out)
    assert a == b, "GPU runs differ by %g" % max(abs(x - y) for x, y in zip(a, b, strict=True))


@needs_cuda
def test_warns_when_training_on_gpu_without_determinism(tmp_path):
    """Silently nondeterministic is the failure mode that produces confident wrong answers."""
    corpus = tmp_path / "c.txt"
    corpus.write_bytes(b"a b c d e f g h " * 2000)
    out = tmp_path / "shards"
    write_shards(corpus, _FakeTok(), out, tokens_per_shard=8192)

    torch.use_deterministic_algorithms(False)
    torch.manual_seed(0)
    m = TinyLM(MICRO.model).cuda()
    sh = Shards(out)
    cfg = MICRO.train.__class__(**{**MICRO.train.__dict__, "total_steps": 1})
    opt = make_optimizer(m, cfg)
    with pytest.warns(UserWarning, match="deterministic algorithms"):
        run(m, sh, cfg, source=ShardSource(sh, seed=0), opt=opt)
    determinism.enable()          # leave global state deterministic for later tests


def _one_run(steps, shard_dir):
    torch.manual_seed(0)
    m = TinyLM(MICRO.model).cuda()
    cfg = MICRO.train.__class__(**{**MICRO.train.__dict__, "total_steps": steps})
    sh = Shards(shard_dir)
    opt = make_optimizer(m, cfg)
    hist, _, _ = run(m, sh, cfg, log_every=steps, source=ShardSource(sh, seed=0), opt=opt)
    return [r["loss"] for r in hist]
