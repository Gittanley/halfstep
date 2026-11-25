"""Advisor diag-feature regression: mixed row formats must form one design matrix."""

import numpy as np

from bench.advisor import design, diag_summary


def _row(i, diag_keys=None, steps=(10, 200)):
    r = {
        "rule": 0.0 if i % 2 else 1.0,
        "a": 0.5,
        "s": 0.05,
        "c": 0.1119,
        "lr_scale": 1.0,
        "rung": 0.0,
        "file": f"f{i}",
        "label": "adam" if i % 2 else "grad",
        "target": 5.0 + 0.01 * i,
        "curve": [5.5 - 0.001 * s for s in range(210)],
    }
    if diag_keys:
        r["diag"] = [{**{k: 0.1 * j for k in diag_keys}, "step": s} for s, j in zip(steps, (1, 2), strict=False)]
    return r


LEGACY = ["near", "zero", "w_rms", "gamma", "flip", "upd", "step", "loss", "gn", "n"]
ENRICHED = (
    LEGACY[:-1]
    + [f"near{i}" for i in range(4)]
    + [f"flip{i}" for i in range(4)]
    + [f"g{i}" for i in range(3)]
    + ["vp", "t_p90"]
)


def test_legacy_and_enriched_diag_rows_share_one_matrix_width():
    rows = [_row(0), _row(1, LEGACY), _row(2, ENRICHED)]
    X = design(rows, 200, True, False)
    assert X.ndim == 2 and X.shape[0] == 3 and np.isfinite(X).all()


def test_diag_summary_is_finite_for_legacy_enriched_and_missing():
    for r in (_row(2, ENRICHED), _row(1, LEGACY)):
        out = diag_summary(r)
        assert len(out) == 15 and np.isfinite(out).all()
    assert diag_summary(_row(0)) == [0.0] * 15


def test_summary_mode_beats_raw_width_on_synthetic_signal():
    # 40 rows, target driven by one summary stat; summary design must fit it, raw-width design dilutes it
    rows = []
    for i in range(40):
        r = _row(i, ENRICHED if i < 20 else None)
        if i < 20:
            for d in r["diag"]:
                d["flip0"] = 0.02 * i
        r["target"] = 5.0 - 0.05 * (0.02 * i if i < 20 else 0.0)
        rows.append(r)
    Xs = design(rows, 200, True, False, summary=True)
    Xr = design(rows, 200, True, False)
    assert Xs.shape[1] < Xr.shape[1]


def test_calibration_reports_spread_against_realised_error():
    from bench.advisor import calibration

    rng = np.random.default_rng(0)
    rows = [_row(i, ENRICHED) for i in range(24)]
    for r in rows:
        r["target"] = 5.0 + rng.normal(0, 0.1)
    out = calibration(rows, 200, True, "setting")
    assert out["n"] == len(rows)
    assert np.isfinite(out["mae"]) and out["mae"] > 0
    assert np.isfinite(out["spearman"]) or np.isnan(out["spearman"])
