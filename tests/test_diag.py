import torch

from trainer.configs import LADDER
from trainer.diag import codes_stats, sample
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
