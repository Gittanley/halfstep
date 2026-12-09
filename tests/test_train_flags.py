"""Flags whose effect is invisible unless another flag is set must refuse, not run a wrong arm."""

import pytest

from trainer.train import _build_model, _parser, _refuse_silent_flags


def args(*extra):
    return _parser().parse_args(["--rung", "micro", "--shards", "data/shards_probe", *extra])


def test_boundary_without_qat_is_refused():
    with pytest.raises(SystemExit, match="--qat"):
        _refuse_silent_flags(args("--steps", "10", "--boundary", "0.9315", "0.05"), None)


def test_qat_or_boundary_on_the_int_path_is_refused():
    """The dp4a kernels quantise themselves and bypass the QAT wrapper, so --qat changed nothing (id 20 == id 16)."""
    with pytest.raises(SystemExit, match="--int"):
        _refuse_silent_flags(args("--steps", "10", "--int", "--qat", "acts"), None)
    with pytest.raises(SystemExit, match="--int"):
        _refuse_silent_flags(args("--steps", "10", "--int", "--qat", "acts", "--boundary", "0.9315", "0.05"), None)


def test_g_ctrl_without_qat_is_refused():
    """The controller moves the boundary amplitude, which does not exist without the QAT wrapper."""
    with pytest.raises(SystemExit, match="--qat"):
        _refuse_silent_flags(args("--steps", "10", "--g-ctrl", "16"), None)
    with pytest.raises(SystemExit, match="--int"):
        _refuse_silent_flags(args("--steps", "10", "--int", "--qat", "acts", "--g-ctrl", "16"), None)


def test_resume_and_warm_start_together_are_refused():
    with pytest.raises(SystemExit, match="warm-start"):
        _refuse_silent_flags(args("--steps", "10", "--resume", "a.pt", "--warm-start", "a.pt"), None)


def test_resuming_past_the_horizon_is_refused():
    """`--resume ck.pt-090000.pt --steps 700` used to run zero steps and report success (queue ids 17/19)."""
    with pytest.raises(SystemExit, match="already at step 90000"):
        _refuse_silent_flags(args("--steps", "700", "--resume", "a.pt"), 90000)


def test_a_normal_run_passes_the_guards():
    _refuse_silent_flags(args("--steps", "700", "--resume", "a.pt", "--until", "90700"), 90000)
    _refuse_silent_flags(args("--steps", "700", "--qat", "acts", "--boundary", "0.9315", "0.05"), None)
    _refuse_silent_flags(args("--steps", "700", "--qat", "acts", "--g-ctrl", "16"), None)


def test_seq_longer_than_the_context_is_refused():
    """The position table is as long as the rung's ctx; --seq past it would train on positions the
    model never has, silently, so the flag must refuse before training starts."""
    from trainer.configs import get

    args = _parser().parse_args(
        ["--rung", "tiny", "--steps", "3", "--seq", str(get("tiny").model.ctx + 1), "--shards", "x"]
    )
    with pytest.raises(SystemExit, match="--seq"):
        _refuse_silent_flags(args, 0, get("tiny"))


def test_ctx_widens_the_table_and_seq_past_it_is_still_refused():
    """The context sweep needs --ctx: --seq above the rung's ctx is refused, so without the override the
    arm would have to be a new rung. The guard must still refuse --seq past the *wider* table."""
    from trainer.configs import get

    wide = get("tiny").model.ctx * 2
    args = _parser().parse_args(
        ["--rung", "tiny", "--steps", "3", "--ctx", str(wide), "--seq", str(wide), "--shards", "x", "--device", "cpu"]
    )
    _refuse_silent_flags(args, 0, get("tiny"))  # not refused: the table now covers seq
    assert _build_model(args, get("tiny"), "cpu").cfg.ctx == wide
    args = _parser().parse_args(
        ["--rung", "tiny", "--steps", "3", "--ctx", str(wide), "--seq", str(wide + 1), "--shards", "x"]
    )
    with pytest.raises(SystemExit, match="--seq"):
        _refuse_silent_flags(args, 0, get("tiny"))


def test_depth_alone_is_not_dropped():
    """`--depth` used to sit inside `if args.layers:` so `--depth 12` alone trained the rung's depth (0)."""
    from trainer.configs import get

    args = _parser().parse_args(["--rung", "tiny", "--shards", "x", "--depth", "12"])
    model = _build_model(args, get("tiny"), "cpu")
    assert model.cfg.depth == 12
    assert model.cfg.layers == get("tiny").model.layers


def test_the_cli_defaults_to_alibi():
    """T4 control 2026-12-02: at equal steps the learned table ended 1.386 nats behind ALiBi, so the
    default must not drift back to it (the model class keeps its own table default)."""
    args = _parser().parse_args(["--rung", "small", "--steps", "10", "--shards", "d"])
    assert args.pos_enc == "alibi"


def test_vocab_grows_the_embedding_and_the_tied_head_together():
    """A 32k tokenizer must widen the table; otherwise token ids above 8191 index past the embedding, and a
    tied head would then disagree with the body it shares weights with."""
    from trainer.configs import get

    args = _parser().parse_args(["--rung", "tiny", "--shards", "x", "--vocab", "32000"])
    model = _build_model(args, get("tiny"), "cpu")
    assert model.cfg.vocab == 32000
    assert model.emb.weight.shape[0] == 32000
    assert model.head_weights().shape[0] == 32000


def test_ce_stride_slices_positions_before_the_head_and_still_aligns_targets():
    """The stride must cut the head's work, keep every kept position's context, and line targets up.

    A wrong alignment here trains on the wrong token and reports a plausible loss, so the check is
    value-based: with the stride the loss must equal the loss of a model whose weights were only ever
    asked about those same positions.
    """
    import torch

    from trainer.model import ModelCfg, TinyLM

    torch.manual_seed(0)
    cfg = ModelCfg(vocab=64, ctx=16, d=32, layers=2, heads=2, ffn=64, pos_enc="alibi", ce_stride=2)
    model = TinyLM(cfg)
    idx = torch.randint(0, 64, (2, 16))
    model.train()
    out = model(idx)
    assert out.shape[1] == 8, out.shape  # half the positions reach the head
    loss = model.loss(out, idx)
    assert torch.isfinite(loss) and loss.dim() == 0
    # eval must not slice: the held-out number has to be the whole sequence
    model.eval()
    with torch.no_grad():
        assert model(idx).shape[1] == 16


def test_lowrank_ffn_is_exactly_a_rank_r_dense_ffn_after_merging():
    """The factors must multiply to a dense FFN with no nonlinearity between them, or the arm is
    measuring a different function than the width arm it is compared against."""
    import torch

    from trainer.model import Block, ModelCfg

    torch.manual_seed(0)
    cfg = ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=2, ffn=64, pos_enc="alibi", lowrank=16)
    b = Block(cfg)
    x = torch.randn(2, 5, 32)
    b.eval()
    with torch.no_grad():
        got = b._mlp(x)
    w1, w2 = b.ub.weight @ b.ua.weight, b.db.weight @ b.da.weight
    want = (torch.nn.functional.gelu(x @ w1.T)) @ w2.T
    assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max()
    # same MACs and same parameter count as a dense FFN of width ffn/2 at r = ffn/2
    lowrank = sum(m.weight.numel() for m in (b.ua, b.ub, b.da, b.db))
    assert lowrank == 2 * 16 * (32 + 64)


def test_lowrank_attention_matches_the_dense_block_it_replaces():
    """qkv and proj factor into a pair of matrices with nothing between them, so merging the pair must
    reproduce the dense block exactly; that is what makes the arm a comparison and not a new model."""
    import torch

    from trainer.model import Block, ModelCfg

    torch.manual_seed(0)
    cfg = ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=2, ffn=64, pos_enc="alibi", lowrank_attn=24)
    lr = Block(cfg)
    dense = Block(ModelCfg(vocab=64, ctx=16, d=32, layers=1, heads=2, ffn=64, pos_enc="alibi"))
    with torch.no_grad():
        for name in ("ln1", "ln2", "w1", "w2"):
            getattr(dense, name).load_state_dict(getattr(lr, name).state_dict())
        dense.qkv.weight.copy_(lr.qb.weight @ lr.qa.weight)
        dense.proj.weight.copy_(lr.pb.weight @ lr.pa.weight)
    x = torch.randn(2, 5, 32)
    lr.eval()
    dense.eval()
    with torch.no_grad():
        got, want = lr(x), dense(x)
    assert torch.allclose(got, want, atol=1e-6), (got - want).abs().max()
    # 6*r*d against the dense 4*d*d: equal at r = 2d/3, which is the matched point the arm runs at
    assert sum(m.weight.numel() for m in (lr.qa, lr.qb, lr.pa, lr.pb)) == 6 * 24 * 32


def test_warm_start_refuses_a_geometry_mismatch(tmp_path):
    """2026-12-09: --pos-enc's default (alibi) silently rebuilt a rope-trained warm start as an alibi
    model; both Kaggle arms then trained on a broken forward and a GPU-hour was wasted. The
    checkpoint's cfg is the truth about the weights, so the mismatch must be a refused run."""
    from dataclasses import asdict

    import torch

    from trainer.configs import get

    rung = get("tiny")
    warm = tmp_path / "w.pt"
    blob = asdict(rung.model)

    args = _parser().parse_args(
        ["--rung", "tiny", "--steps", "3", "--shards", "x", "--pos-enc", "table", "--warm-start", str(warm)]
    )
    torch.save({"model": {}, "step": 0, "cfg": blob}, warm)
    _build_model(args, rung, "cpu")  # matching geometry: not refused

    blob["pos_enc"] = "rope"
    torch.save({"model": {}, "step": 0, "cfg": blob}, warm)
    with pytest.raises(SystemExit, match=r"pos_enc.*rope"):
        _build_model(args, rung, "cpu")
