import numpy as np
import pytest
import torch

from trainer.configs import MICRO
from trainer.data import Shards, write_shards
from trainer.loop import TrainCfg, load_ckpt, make_optimizer, run, save_ckpt, train_step
from trainer.model import ModelCfg, TinyLM, head_nll
from trainer.sources import EpochShardSource, ShardSource, TensorSource, as_source

CFG = ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=4, ffn=64)
# byte-tokenized shards produce ids up to 255, so shard tests need a matching vocabulary
BYTE_CFG = ModelCfg(vocab=256, ctx=16, d=32, layers=1, heads=4, ffn=64)
TCFG = TrainCfg(batch_size=4, seq_len=16, lr=1e-2, warmup=2, total_steps=8, seed=3)


class FakeTok:
    vocab_size = 256

    def get_piece_size(self):
        return self.vocab_size

    def encode(self, text):
        return list(text.encode("utf-8"))


def tokens(n=3000, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 64, (n,), generator=g)


def model(seed=0):
    torch.manual_seed(seed)
    return TinyLM(CFG)


@pytest.fixture
def shard_set(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_bytes((b"the quick brown fox jumps over the lazy dog. " * 400)[:16000])
    out = tmp_path / "shards"
    write_shards(corpus, FakeTok(), out, tokens_per_shard=4096)
    return Shards(out)


def test_as_source_accepts_all_three_representations(shard_set):
    assert isinstance(as_source(tokens()), TensorSource)
    assert isinstance(as_source(shard_set), ShardSource)
    src = TensorSource(tokens())
    assert as_source(src) is src
    with pytest.raises(TypeError):
        as_source("not tokens")


def test_tensor_source_state_roundtrip_reproduces_the_next_batch():
    a = TensorSource(tokens(), seed=1)
    a.next_batch(4, 16)
    st = a.state()
    b = TensorSource(tokens(), seed=99)     # deliberately different seed
    b.set_state(st)
    xa, ya = a.next_batch(4, 16)
    xb, yb = b.next_batch(4, 16)
    assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_shard_source_state_roundtrip_reproduces_the_next_batch(shard_set):
    a = ShardSource(shard_set, seed=1)
    a.next_batch(4, 16)
    st = a.state()
    b = ShardSource(shard_set, seed=99)
    b.set_state(st)
    xa, _ = a.next_batch(4, 16)
    xb, _ = b.next_batch(4, 16)
    assert torch.equal(xa, xb)


def test_shard_source_produces_long_tensors_with_shifted_targets(shard_set):
    src = ShardSource(shard_set, seed=0)
    x, y = src.next_batch(4, 16)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert x.shape == (4, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_run_trains_from_shards(shard_set):
    torch.manual_seed(0)
    m = TinyLM(BYTE_CFG)
    hist, opt, src = run(m, shard_set, TCFG)
    assert isinstance(src, ShardSource)
    assert len(hist) == TCFG.total_steps
    assert all(np.isfinite(r["loss"]) for r in hist)
    assert torch.isfinite(torch.tensor(hist[-1]["loss"]))


def test_resume_reproduces_the_remaining_steps_exactly(tmp_path):
    """The property that makes a multi-hour run restartable: model, optimizer AND data
    position all restore, so the second half of a split run equals the second half of an
    uninterrupted one."""
    toks = tokens()

    def hf(out, y):
        return head_nll(out, y, CFG)

    full, _, _ = run(model(), toks, TrainCfg(**{**TCFG.__dict__, "total_steps": 8}), hf)

    first_cfg = TrainCfg(**{**TCFG.__dict__, "total_steps": 8})   # same horizon as the full run
    m = model()
    head, opt, src = run(m, toks, first_cfg, hf, steps=3)
    p = tmp_path / "ck.pt"
    save_ckpt(p, m, opt, 3, first_cfg, source=src)

    m2 = model(seed=123)
    opt2 = make_optimizer(m2, first_cfg)
    src2 = TensorSource(toks, seed=123)
    step, _ = load_ckpt(p, m2, opt2, source=src2)
    assert step == 3

    rest, _, _ = run(m2, toks, first_cfg, hf, source=src2, start_step=step, opt=opt2)
    assert len(head) == 3 and len(rest) == 5
    assert [r["loss"] for r in head + rest] == pytest.approx([r["loss"] for r in full], rel=1e-6)


def test_model_loss_is_used_when_no_loss_fn_is_passed():
    m = model()
    opt = make_optimizer(m, TCFG)
    src = TensorSource(tokens(), seed=0)
    batch = src.next_batch(4, 16)
    expected = m.loss(m(batch[0]), batch[1]).item()   # before the step, same weights
    rec = train_step(m, opt, batch, TCFG)            # no loss_fn: must fall back to model.loss
    assert rec["loss"] == pytest.approx(expected, rel=1e-5)


def test_factorized_head_uses_the_same_loss_path():
    cfg = ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=4, ffn=64, n_pages=4)
    torch.manual_seed(0)
    m = TinyLM(cfg)
    x = torch.randint(0, 64, (2, 8))
    assert m.loss(m(x), x).item() == pytest.approx(head_nll(m(x), x, cfg).item(), rel=1e-6)


def test_micro_rung_builds_and_steps():
    """The ladder is not just arithmetic: the smallest rung must actually train."""
    torch.manual_seed(0)
    m = TinyLM(MICRO.model)
    tcfg = TrainCfg(**{**MICRO.train.__dict__, "total_steps": 2, "warmup": 1})
    hist, _, _ = run(m, torch.randint(0, 8192, (4000,)), tcfg)
    assert len(hist) == 2 and np.isfinite(hist[-1]["loss"])


def test_epoch_source_sees_every_window_exactly_once_per_epoch(shard_set):
    src = EpochShardSource(shard_set, seed=5)
    src.next_batch(4, 16)                                  # builds epoch 0's plan
    ids, offs = src.plan
    want = {(i, off) for i, s in enumerate(shard_set.shards)
            for off in range(0, (len(s) - 1) // 16 * 16, 16)}
    assert {(int(i), int(o)) for i, o in zip(ids, offs, strict=True)} == want   # full cover, no repeat
    assert len(ids) == len(want)


def test_epoch_source_order_depends_on_epoch_and_seed(shard_set):
    a = EpochShardSource(shard_set, seed=1)
    b = EpochShardSource(shard_set, seed=2)
    xa, _ = a.next_batch(2, 16)
    xb, _ = b.next_batch(2, 16)
    assert not torch.equal(xa, xb)
    st = a.state()
    a.epoch = 0                                   # replay epoch 0 from the start
    a.cursor, a.plan = 0, None
    xa2, _ = a.next_batch(2, 16)
    assert torch.equal(xa, xa2)                   # same seed and epoch, same order
    assert st["epoch"] == 0


def test_epoch_source_state_roundtrip_continues_the_same_epoch(shard_set):
    a = EpochShardSource(shard_set, seed=3)
    for _ in range(5):
        a.next_batch(4, 16)
    b = EpochShardSource(shard_set, seed=99)
    b.set_state(a.state())
    xa, ya = a.next_batch(4, 16)
    xb, yb = b.next_batch(4, 16)
    assert torch.equal(xa, xb) and torch.equal(ya, yb)
