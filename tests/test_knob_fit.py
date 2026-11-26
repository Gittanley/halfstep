"""The knob-identification pipeline must see a known positive before its null is believed."""

from __future__ import annotations

import numpy as np

from bench.knob_fit import IMPUTE, NUM, control, design, knob_effects, needed_arms

RULES = ["adam", "grad", "aug", "clip", "tag"]


def _rows(n_per=4, seed=0):
    gen = np.random.default_rng(seed)
    rows = []
    for rule in RULES:
        for i in range(n_per):
            rows.append(
                {
                    "rule": rule,
                    "seed": int(gen.integers(0, 3)),
                    "lr_scale": 1.0,
                    "thresh": 0.5,
                    "band": 0.25,
                    "sketch_k": 0.0,
                    "grad_c": float(gen.choice([0.06, 0.1119, 0.25])),
                    "boundary": [float(gen.choice([0.25, 0.5])), 0.05, "gauss"] if i == 0 else None,
                    "val": 5.0 + 0.05 * i,
                }
            )
    return rows


def test_a_known_knob_effect_is_recovered_from_synthetic_targets():
    x, y, names, _, rules = design(_rows())
    assert names[NUM.index("grad_c")] == "grad_c"
    out = control(x, y, names, rules, knob="grad_c", effect=0.30, noise=0.02)
    assert out["pass"], out
    assert out["recovered"] == "grad_c"
    assert out["arm"]["ridge"] < out["arm"]["baseline"]


def test_a_constant_knob_is_untested_not_null():
    rows = _rows()
    for r in rows:
        r["lr_scale"] = 1.0
    x, y, names, _, _ = design(rows)
    eff, dead, sd_y, resid = knob_effects(x, y, names)
    assert "lr_scale" in dead
    assert "lr_scale" not in [d["knob"] for d in eff]
    assert sd_y > 0 and resid > 0
    assert all(d["knob"] != "thresh" for d in eff)


def test_arms_needed_matches_the_power_formula():
    assert needed_arms(0.0092, target=0.008) == 11
    assert needed_arms(0.0092, target=0.004) > needed_arms(0.0092, target=0.008)
    rows = _rows()
    assert set(IMPUTE) <= set(NUM)
    for r in rows:
        assert np.isfinite(r["val"])
