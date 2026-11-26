import dataclasses

import numpy as np
import pytest

from bench.speed_law import fit, loo, macs_g
from trainer.configs import get
from trainer.model import TinyLM


def test_macs_count_the_body_and_not_the_tables():
    cfg = get("micro").model
    model = TinyLM(cfg)
    body = sum(p.numel() for name, p in model.named_parameters() if "emb" not in name and "pos" not in name)
    assert body < sum(p.numel() for p in model.parameters())
    assert body == pytest.approx(sum(p.numel() for p in model.parameters()) - cfg.vocab * cfg.d - cfg.ctx * cfg.d)
    assert macs_g(model, 8, 256) == pytest.approx(6.0 * body * 8 * 256 / 1e9)


def test_the_counted_terms_scale_the_way_the_line_assumes():
    cfg = get("micro").model
    model = TinyLM(cfg)
    one = macs_g(model, 4, 256)
    assert macs_g(model, 8, 256) == pytest.approx(2 * one)
    assert macs_g(model, 4, 512) == pytest.approx(2 * one)
    wider = TinyLM(dataclasses.replace(cfg, d=cfg.d * 2, ffn=cfg.ffn * 2, heads=cfg.heads))
    assert macs_g(wider, 4, 256) > 2 * one


def test_the_fit_recovers_planted_coefficients_and_loo_flags_an_outlier():
    rows = []
    for m, t in [(10, 1), (20, 1), (40, 2), (80, 2), (160, 4)]:
        rows.append({"macs_g": m, "tokens_k": t, "ms": 0.5 * m + 10 * t + 15})
    coef = fit(rows)
    assert coef == pytest.approx([0.5, 10.0, 15.0], abs=1e-9)
    assert np.abs(loo(rows)).max() < 1e-6
    rows[2]["ms"] += 50
    assert np.abs(loo(rows)).max() > 5  # the outlier is visible to leave-one-out
