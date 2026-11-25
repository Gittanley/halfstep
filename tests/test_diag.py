import torch

from trainer.configs import LADDER
from trainer.diag import codes_stats, feature_names, pred_stats, sample
from trainer.model import TinyLM
from trainer.qat import apply_qat, code_snapshot


def _model():
    cfg = {r.name: r for r in LADDER}["micro"].model
    cfg = type(cfg)(**{**cfg.__dict__, "layers": 1, "vocab": 256, "ctx": 16, "d": 32, "heads": 2, "ffn": 64})
    m = TinyLM(cfg)
    apply_qat(m, acts="token")
    return m


def test_stats_are_fractions_and_positive():
    codes, st = codes_stats(_model())
    assert 0.0 <= st["near"] <= 1.0
    assert 0.0 <= st["zero"] <= 1.0
    assert st["w_rms"] > 0 and st["gamma"] > 0 and st["n"] > 0
    assert len(codes) > 0


def test_first_sample_has_no_history_then_a_step_shows_movement():
    m = _model()
    row0, prev = sample(m)
    assert row0["flip"] == 0.0 and row0["upd"] == 0.0
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 1e-3)
    row1, _ = sample(m, prev)
    assert row1["flip"] > 0.0
    assert row1["upd"] > 0.0


def test_flip_is_the_same_quantity_code_snapshot_reports():
    m = _model()
    before = code_snapshot(m)
    with torch.no_grad():
        for p in m.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 1e-3)
    after = code_snapshot(m)
    changed = sum(int((a != b).sum()) for a, b in zip(before, after, strict=True))
    total = sum(int(a.size) for a in before)
    row, _ = sample(m, (before, [p.detach().numpy().ravel() for p in m.parameters()]))
    assert abs(row["flip"] - changed / total) < 1e-9


def _tok():
    return torch.rand(4, 8) * 4


def test_enriched_row_carries_optimizer_and_loss_features():
    m = _model()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    x = torch.randint(0, 256, (2, 16))
    out = m(x)
    torch.nn.functional.cross_entropy(
        out.reshape(-1, out.shape[-1]), x.reshape(-1)
    ).backward()
    opt.step()
    tok = _tok()
    row, _ = sample(m, opt=opt, tok_loss=tok)
    names = feature_names(m)
    assert set(names) == set(row)
    assert row["g0"] > 0 and row["m0"] > 0 and row["v0"] > 0
    assert -1.0 <= row["c0"] <= 1.0
    assert "gcore" in row and "mcore" in row
    assert row["t_p90"] > 0 and 0 <= row["t_frac2"] <= 1
    q = tok[:, :2]
    assert abs(row["t_posq1"] - q.mean().item()) < 1e-6


def test_feature_names_legacy_form_is_the_six_scalars():
    assert feature_names() == ["near", "zero", "w_rms", "gamma", "flip", "upd"]


def test_advisor_diag_feats_adapts_to_the_row():
    from bench.advisor import diag_feats, diag_names

    legacy = {"diag": [{"step": 0, "near": 0.3, "zero": 0.4, "w_rms": 1.0, "gamma": 0.1, "flip": 0.0, "upd": 0.0}]}
    assert diag_names(legacy) == ["near", "zero", "w_rms", "gamma", "flip", "upd"]
    assert len(diag_feats(legacy, 200)) == 12
    rich = {"diag": [{"step": 0, "near": 0.3, "g0": 1.0, "m0": 0.5, "t_p90": 2.0}]}
    assert diag_names(rich) == ["near", "g0", "m0", "t_p90"]
    f = diag_feats(rich, 200)
    assert f[:4] == [0.3, 1.0, 0.5, 2.0] and f[4:] == [0.0, 0.0, 0.0, 0.0]


def test_resid_stats_reports_one_pair_per_depth_step_and_restores_mode():
    import torch

    from trainer.configs import TINY
    from trainer.diag import resid_stats
    from trainer.model import TinyLM

    cfg = TINY.model
    model = TinyLM(cfg)
    model.train()
    idx = torch.randint(0, cfg.vocab, (2, 8))
    row = resid_stats(model, idx)
    depth = cfg.depth or cfg.layers
    assert len(row) == 2 * depth
    assert all(row[f"h_std{i}"] > 0 for i in range(depth))
    assert all(row[f"h_spike{i}"] >= 1.0 for i in range(depth))
    assert model.training, "resid_stats must leave the model in the mode it found"


def test_pred_stats_separate_a_one_hot_head_from_a_flat_one():
    peak = torch.zeros(4, 256)
    peak[:, 7] = 30.0
    flat = torch.zeros(4, 256)
    hi, lo = pred_stats(peak), pred_stats(flat)
    assert hi["p_max"] > 0.99 and hi["p_ent"] < 0.01
    assert abs(lo["p_max"] - 1 / 256) < 1e-4
    assert abs(lo["p_ent"] - float(torch.log(torch.tensor(256.0)))) < 1e-3


def test_trust_census_is_a_fraction_and_the_heavy_tail_is_wide():
    m = _model()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    x = torch.randint(0, 256, (2, 16))
    out = m(x)
    torch.nn.functional.cross_entropy(out.reshape(-1, out.shape[-1]), x.reshape(-1)).backward()
    opt.step()
    row, _ = sample(m, opt=opt)
    assert 0.0 <= row["x_hi"] <= 1.0 and 0.0 <= row["x_lo"] <= 1.0
    assert row["x_mean"] > 0 and row["sr"] > 0
    # a Gaussian gradient has a max about 4-5 rms wide; the tail ratio must exceed 1 and be finite
    assert 1.0 < row["gtail"] < 100.0
    for key in ("s0", "t0", "score", "tcore"):
        assert key in row


def test_directed_step_shows_up_as_a_signed_flip_balance_and_per_group_dw():
    m = _model()
    with torch.no_grad():  # all codes +1: every row is at its own gamma, so w/gamma is exactly 1
        for p in m.parameters():
            if p.requires_grad:
                p.fill_(1.0)
    _, prev = sample(m)
    with torch.no_grad():  # zeroing half of each row leaves w/gamma = 2 (code stays 1) on the rest,
        for p in m.parameters():  # so the only moves are the zeroed entries going 1 -> 0
            if p.requires_grad and p.dim() == 2:
                p[:, ::2] = 0.0
    row, _ = sample(m, prev)
    assert row["fb"] < -0.99
    assert row["dw_mean"] > 0 and row["dw_max"] >= row["dw_mean"] >= 0.0
