
import pytest
import torch
import torch.nn.functional as F

from trainer.loop import (
    TrainCfg,
    load_ckpt,
    lr_at,
    make_optimizer,
    run,
    save_ckpt,
    train_step,
)
from trainer.model import ModelCfg, TinyLM, head_nll, n_params
from trainer.sources import sample_batch

CFG = ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=4, ffn=64)
TCFG = TrainCfg(batch_size=4, seq_len=16, lr=3e-2, warmup=5, total_steps=40, device="cpu")


def tiny_model(cfg=CFG, seed=0):
    torch.manual_seed(seed)
    return TinyLM(cfg)


def toy_tokens(n=2000, vocab=64, seed=0):
    # a learnable pattern: repeating short cycle, so a tiny model can fit it
    base = torch.arange(vocab) % 7
    return base.repeat(n // vocab + 1)[:n].to(torch.long)


def test_lr_schedule_warmup_then_cosine():
    cfg = TrainCfg(lr=1.0, warmup=10, total_steps=110, min_lr_frac=0.1)
    assert lr_at(0, cfg) == pytest.approx(0.1)
    assert lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(10, cfg) == pytest.approx(1.0)
    assert lr_at(110, cfg) == pytest.approx(0.1, abs=1e-6)
    # monotone decay after warmup
    vals = [lr_at(s, cfg) for s in range(10, 111)]
    assert all(a >= b - 1e-9 for a, b in zip(vals, vals[1:], strict=False))


def test_sample_batch_targets_are_shifted_by_one():
    toks = torch.arange(500)          # consecutive, so the offset is readable back
    g = torch.Generator().manual_seed(0)
    x, y = sample_batch(toks, 4, 16, g)
    assert x.shape == (4, 16) and y.shape == (4, 16)
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)


def test_one_optimizer_step_reduces_loss_on_a_fixed_batch():
    m = tiny_model()
    opt = make_optimizer(m, TCFG)
    toks = toy_tokens()
    g = torch.Generator().manual_seed(1)
    batch = sample_batch(toks, 4, 16, g)
    def hf(out, y):
        return head_nll(out, y, CFG)

    first = train_step(m, opt, batch, TCFG, hf)["loss"]
    loss = first
    for _ in range(60):
        loss = train_step(m, opt, batch, TCFG, hf)["loss"]
    assert loss < 0.5 * first, "loss %.4f did not fall below half of %.4f" % (loss, first)


def test_run_is_deterministic_given_the_seed():
    toks = toy_tokens()
    def hf(out, y):
        return head_nll(out, y, CFG)

    cfg = TrainCfg(batch_size=4, seq_len=16, lr=1e-2, warmup=2, total_steps=6, seed=7)
    h1, _, _ = run(tiny_model(), toks, cfg, hf)
    h2, _, _ = run(tiny_model(), toks, cfg, hf)
    assert [r["loss"] for r in h1] == [r["loss"] for r in h2]


def test_gradient_accumulation_matches_one_full_batch():
    toks = toy_tokens()
    g = torch.Generator().manual_seed(3)
    batch = sample_batch(toks, 4, 16, g)
    def hf(out, y):
        return head_nll(out, y, CFG)

    a, b = tiny_model(seed=11), tiny_model(seed=11)
    oa, ob = make_optimizer(a, TCFG), make_optimizer(b, TCFG)
    la = train_step(a, oa, batch, TCFG, hf)["loss"]
    cfg2 = TrainCfg(**{**TCFG.__dict__, "accum": 2})
    lb = train_step(b, ob, batch, cfg2, hf)["loss"]
    assert la == pytest.approx(lb, rel=1e-4)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(pa, pb, atol=1e-6)


def test_gradient_accumulation_that_does_not_divide_the_batch_still_matches():
    """Regression: the loss was divided by cfg.accum while the loop took max(1, batch // accum)
    chunks, so an accum that does not divide the batch scaled the loss and gradient by
    chunks/accum (batch 4 with accum 3 reported 1.333x the true mean)."""
    toks = toy_tokens()
    g = torch.Generator().manual_seed(5)
    batch = sample_batch(toks, 4, 16, g)
    def hf(out, y):
        return head_nll(out, y, CFG)

    a, b = tiny_model(seed=13), tiny_model(seed=13)
    la = train_step(a, make_optimizer(a, TCFG), batch, TCFG, hf)["loss"]
    cfg3 = TrainCfg(**{**TCFG.__dict__, "accum": 3})
    lb = train_step(b, make_optimizer(b, cfg3), batch, cfg3, hf)["loss"]
    assert lb == pytest.approx(la, rel=1e-4)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(pa, pb, atol=1e-6)


def test_checkpoint_roundtrip_preserves_logits(tmp_path):
    m = tiny_model()
    opt = make_optimizer(m, TCFG)
    idx = torch.randint(0, 64, (2, 8))
    before = m(idx).detach().clone()
    p = tmp_path / "ck.pt"
    save_ckpt(p, m, opt, 17, TCFG)
    m2 = tiny_model(seed=99)
    step, cfg = load_ckpt(p, m2, make_optimizer(m2, TCFG))
    assert step == 17 and cfg["batch_size"] == TCFG.batch_size
    assert torch.equal(m2(idx), before)


def test_tied_head_shares_embedding_storage():
    m = tiny_model()
    assert m.head_weights().data_ptr() == m.emb.weight.data_ptr()
    assert n_params(m) == sum(p.numel() for p in m.parameters())


def test_factorized_head_parameter_count_matches_the_arithmetic():
    cfg = ModelCfg(vocab=256, ctx=16, d=32, layers=1, heads=4, ffn=64, n_pages=4,
                   tied=False)
    m = tiny_model(cfg)
    flat = n_params(tiny_model(ModelCfg(vocab=256, ctx=16, d=32, layers=1, heads=4,
                                     ffn=64, n_pages=0)))
    off = cfg.vocab // cfg.n_pages
    # In TIED mode the flat head costs nothing extra (it is the embedding), so a fresh
    # page+offset table is a pure ADDITION of pages*d + pages*off*d parameters. The 42.7x
    # MAC saving is real; the parameter saving is not, unless the offsets are tied to the
    # embedding rows for their own page.
    assert n_params(m) - flat == cfg.n_pages * cfg.d + cfg.n_pages * off * cfg.d


def test_two_level_loss_is_not_the_softmax_of_summed_logits():
    """The distinction that matters: the product of two conditionals is a different
    distribution from softmax(page_logit + offset_logit), because the offset normaliser
    is page-conditional. Treating them as equal is a silent modelling error."""
    cfg = ModelCfg(vocab=64, ctx=8, d=32, layers=1, heads=4, ffn=64, n_pages=4)
    m = tiny_model(cfg)
    idx = torch.randint(0, 64, (2, 8))
    page, off = m(idx)
    y = torch.randint(0, 64, (2, 8))
    hierarchical = head_nll((page, off), y, cfg)
    summed = (page[:, :, :, None] + off).reshape(2, 8, 64)
    flat = F.cross_entropy(summed.reshape(-1, 64), y.reshape(-1))
    assert abs(hierarchical.item() - flat.item()) > 1e-3


def test_factorized_head_trains():
    cfg = ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=4, ffn=64, n_pages=4)
    m = tiny_model(cfg)
    opt = make_optimizer(m, TCFG)
    toks = toy_tokens()
    g = torch.Generator().manual_seed(1)
    batch = sample_batch(toks, 4, 16, g)
    def hf(out, y):
        return head_nll(out, y, cfg)

    first = loss = train_step(m, opt, batch, TCFG, hf)["loss"]
    for _ in range(60):
        loss = train_step(m, opt, batch, TCFG, hf)["loss"]
    assert loss < 0.7 * first


def test_tied_factorized_head_adds_only_the_page_table():
    """The design the integer kernel should build: offsets tied to the embedding rows of
    their own page, so the head costs n_pages*d parameters instead of pages*off*d."""
    base = ModelCfg(vocab=256, ctx=16, d=32, layers=1, heads=4, ffn=64)
    paged = ModelCfg(vocab=256, ctx=16, d=32, layers=1, heads=4, ffn=64, n_pages=4)
    flat = n_params(tiny_model(base))
    m = tiny_model(paged)
    assert n_params(m) - flat == paged.n_pages * paged.d      # 128, not 8320
    assert not hasattr(m, "off_w"), "tied mode must not allocate fresh offset tables"
    idx = torch.randint(0, 256, (2, 8))
    page, off = m(idx)
    assert page.shape == (2, 8, 4) and off.shape == (2, 8, 4, 64)


def test_train_step_moves_batches_to_the_model_device():
    """Regression: on GPU the batch stayed on CPU and embedding lookup raised. The device
    must come from the parameters, not from TrainCfg.device."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = tiny_model().to(dev)
    seen = {}
    inner = m.forward

    def spy(x):
        seen["ok"] = x.device == next(m.parameters()).device
        return inner(x)

    m.forward = spy
    opt = make_optimizer(m, TCFG)
    toks = toy_tokens().to(dev)
    g = torch.Generator().manual_seed(0)
    batch = sample_batch(toks, 4, 16, g)
    def hf(out, y):
        return head_nll(out, y, CFG)

    train_step(m, opt, batch, TCFG, hf)     # would raise if the device were wrong
    assert seen["ok"] is True


def test_fp16_amp_is_refused_on_cpu():
    """fp16 autocast is a CUDA-only path here; a silent fp32 fallback would make an 'fp16' arm
    indistinguishable from the baseline and its numbers meaningless."""
    from trainer.loop import train_step
    from trainer.model import ModelCfg, TinyLM

    model = TinyLM(ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=2, ffn=64))
    cfg = TrainCfg(batch_size=2, seq_len=16, total_steps=1, amp="fp16")
    x = torch.zeros(2, 16, dtype=torch.long)
    with pytest.raises(ValueError, match="needs CUDA"):
        train_step(model, make_optimizer(model, cfg), (x, x), cfg)


def test_resuming_with_a_different_optimizer_rule_starts_its_own_moments(tmp_path):
    """A checkpoint carries the AdamW state dict under exp_avg keys, so resuming with --opt
    rule_grad used to raise KeyError: 'm' on the first step. A fine-tune must instead start the
    new rule's moments from zero."""
    from trainer.model import ModelCfg, TinyLM

    torch.manual_seed(0)
    model = TinyLM(ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=2, ffn=64))
    base = TrainCfg(batch_size=2, seq_len=16, total_steps=4, opt="adamw")
    opt = make_optimizer(model, base)
    x = torch.randint(0, 64, (2, 16))
    train_step(model, opt, (x, x), base)
    path = tmp_path / "ck.pt"
    save_ckpt(str(path), model, opt, 1, base)

    cfg = TrainCfg(batch_size=2, seq_len=16, total_steps=8, opt="rule_grad")
    fresh = TinyLM(ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=2, ffn=64))
    rod = make_optimizer(fresh, cfg)
    start, _ = load_ckpt(str(path), fresh, rod)
    assert start == 1
    rec = train_step(fresh, rod, (x, x), cfg)
    assert torch.isfinite(torch.tensor(rec["loss"]))
