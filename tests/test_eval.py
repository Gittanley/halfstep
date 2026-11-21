import torch

from trainer.eval import eval_loss, heldout_batches
from trainer.model import ModelCfg, TinyLM

CFG = ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=4, ffn=64)


class _Tok:
    vocab_size = 64

    def get_piece_size(self):
        return 64

    def encode(self, text):
        return [b % 64 for b in text.encode("utf-8")]


def _make_shards(tmp_path):
    from trainer.data import write_shards

    corpus = tmp_path / "c.txt"
    corpus.write_bytes(b"abcdefgh ijklmnop qrstuvwxyz " * 500)
    out = tmp_path / "sh"
    write_shards(corpus, _Tok(), out, tokens_per_shard=4096)
    return out


def test_heldout_batches_are_deterministic(tmp_path):
    out = _make_shards(tmp_path)
    a = heldout_batches(out, 3, 4, 16, seed=7)
    b = heldout_batches(out, 3, 4, 16, seed=7)
    for (xa, ya), (xb, yb) in zip(a, b, strict=True):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)


def test_eval_loss_is_token_weighted_not_batch_weighted(tmp_path):
    out = _make_shards(tmp_path)
    batches = heldout_batches(out, 3, 4, 16, seed=1)
    torch.manual_seed(0)
    m = TinyLM(CFG)
    got = eval_loss(m, batches)

    with torch.no_grad():
        total, ntok = 0.0, 0
        for x, y in batches:
            total += float(m.loss(m(x), y).item()) * y.numel()
            ntok += y.numel()
    assert got == torch.tensor(total / ntok).item() or abs(got - total / ntok) < 1e-9


def test_eval_loss_restores_training_mode():
    torch.manual_seed(0)
    m = TinyLM(CFG)
    m.train()
    x = torch.randint(0, 64, (2, 8))
    eval_loss(m, [(x, x)])
    assert m.training


def test_eval_loss_is_lower_for_a_better_model():
    """The instrument must move in the right direction, not just return a number."""
    torch.manual_seed(0)
    m = TinyLM(CFG)
    x = torch.randint(0, 64, (2, 8))
    before = eval_loss(m, [(x, x)])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    for _ in range(30):
        opt.zero_grad()
        m.loss(m(x), x).backward()
        opt.step()
    after = eval_loss(m, [(x, x)])
    assert after < before
