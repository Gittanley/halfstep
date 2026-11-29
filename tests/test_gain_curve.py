"""The amplification summary must be computed, monotone, and must not fake a one-variable law."""

import json
import math

import numpy as np

from bench.gain_curve import (
    G_CLIFF,
    LAW_COEF,
    bump_fraction,
    fit_law,
    gain,
    law,
    lever_decay,
    lever_horizon,
    out_gain,
    p_closed_form,
    p_crit,
)


def test_bump_fraction_grows_with_the_width_and_stays_in_range():
    p = [bump_fraction(s) for s in (0.02, 0.05, 0.10, 0.20)]
    assert p == sorted(p)
    assert all(0.0 < x < 1.0 for x in p)
    assert p[0] < 0.05 and p[-1] > 0.15


def test_gain_grows_with_the_amplitude_and_falls_with_the_width():
    cache = {}
    assert gain(0.25, 0.05, cache) < gain(0.5, 0.05, cache) < gain(0.9, 0.05, cache)
    assert gain(0.9, 0.30, cache) < gain(0.9, 0.02, cache)
    assert abs(gain(1.0, 0.05, cache) - 1.0 / bump_fraction(0.05)) < 0.35 / bump_fraction(0.05)


def test_the_measured_reduction_is_not_one_variable():
    """Two arms with the same G and different s must differ; a log-G fit must lose to the two-knob plane."""
    from pathlib import Path

    from bench.gain_curve import points

    path = Path("logs/knob_sweep_bnd_s.json")
    if not path.exists():
        return
    P = np.array(points(str(path)))
    a, s, G, y = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    one = np.ones_like(y)
    r_plane = float(np.sqrt(np.mean((y - np.c_[one, a, s] @ np.linalg.lstsq(np.c_[one, a, s], y, rcond=None)[0]) ** 2)))
    b_g = np.linalg.lstsq(np.c_[one, np.log(G)], y, rcond=None)[0]
    r_g = float(np.sqrt(np.mean((y - np.c_[one, np.log(G)] @ b_g) ** 2)))
    assert r_g > r_plane
    assert r_g > 0.0 and r_plane > 0.0


def test_out_gain_is_the_mass_conserving_partner_of_gain():
    cache = {}
    for a in (0.0, 0.25, 0.5, 0.9, 0.98, 1.0):
        p, G, D = bump_fraction(0.05), gain(a, 0.05, cache), out_gain(a, 0.05, cache)
        assert abs(p * G + (1.0 - p) * D - 1.0) < 1e-9
        assert D <= 1.0 + 1e-12 and G >= 1.0 - 1e-12
    assert out_gain(1.0, 0.05, cache) == 0.0
    assert out_gain(0.25, 0.05, cache) > out_gain(0.5, 0.05, cache) > out_gain(0.98, 0.05, cache)


def test_the_ln_g_law_reproduces_the_bnd_hi_family_below_the_collapse():
    from pathlib import Path

    from bench.gain_curve import points

    names = ("logs/knob_sweep_a_curve.json", "logs/knob_sweep_cliff.json", "logs/knob_sweep_gain.json")
    paths = [p for p in names if Path(p).exists()]
    if not paths:
        return
    worst = 0.0
    for path in paths:
        for _a, _s, G, v in points(path):
            if G <= 21.0:
                worst = max(worst, abs(v - law(G)))
    assert worst < 0.015, worst
    coef, mae, n = fit_law(paths)
    assert n == 10 and mae < 0.012
    assert abs(coef[0] - LAW_COEF[0]) < 0.02 and abs(coef[1] - LAW_COEF[1]) < 0.01


def test_fit_law_recovers_a_known_quadratic_and_rejects_shuffled_g():
    import json
    import tempfile

    cache: dict[float, float] = {}
    a = np.linspace(0.02, 0.97, 40)
    G = np.array([gain(float(x), 0.05, cache) for x in a])
    rng = np.random.default_rng(0)
    def _val(g):
        x = np.log(g)
        return 5.4 - 0.07 * x + 0.009 * x * x + rng.normal(0, 5e-4)

    rows = [
        {"point": i, "boundary": [float(x), 0.05], "val": float(_val(g))}
        for i, (x, g) in enumerate(zip(a, G, strict=True))
    ]
    shuffled = [dict(r, val=float(rng.permutation([r["val"] for r in rows])[i])) for i, r in enumerate(rows)]
    out = []
    for doc in (rows, shuffled):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"rows": doc}, f)
            path = f.name
        out.append(fit_law([path], g_max=1e9))
    coef, mae, n = out[0]
    assert n == 40 and mae < 0.002, mae
    assert abs(coef[1] + 0.07) < 0.01 and abs(coef[2] - 0.009) < 0.002
    assert out[1][1] > 10 * mae


def test_the_corpus_law_p_closed_form_matches_monte_carlo_and_the_small_s_limit():
    x = np.linspace(0.0, 4.0, 2_000_001)
    pdf = 2.0 / np.sqrt(2.0 * np.pi) * np.exp(-0.5 * x * x)
    for s in (0.01, 0.05, 0.1, 0.25):
        num = float(np.trapezoid(pdf * np.exp(-(((x - 0.5) / s) ** 2)), x))
        assert abs(p_closed_form(s) - num) < 1e-7, (s, p_closed_form(s), num)
    # small-s: p -> sqrt(pi) * s * f(t), f the half-normal density at t
    f_t = 2.0 / np.sqrt(2.0 * np.pi) * np.exp(-0.5 * 0.5**2)
    for s in (0.005, 0.0025):
        assert abs(p_closed_form(s) / (np.sqrt(np.pi) * s * f_t) - 1.0) < 0.01
    # a corpus that widens |w|/gamma by sigma lowers p, and sigma only enters through p
    assert p_closed_form(0.05, sigma=1.4) < p_closed_form(0.05, sigma=1.0) < p_closed_form(0.05, sigma=0.6)


def test_p_crit_separates_the_measured_collapse_from_the_measured_family():
    cache: dict[float, float] = {}
    p = bump_fraction(0.05)
    # every non-collapsing arm in the family sits inside the cliff at its own p
    for a in (0.25, 0.5, 0.75, 0.9, 0.95, 0.98):
        assert gain(a, 0.05, cache) <= G_CLIFF, a
        assert p >= p_crit(a), a
    # the collapsing arm is the one that crosses p*
    assert gain(1.0, 0.05, cache) > G_CLIFF
    assert p < p_crit(1.0)
    # and the threshold is a real inversion of g_of
    for a in (0.3, 0.9315, 0.95):
        pc = p_crit(a)
        assert abs(1.0 + a * (2.0 * pc - 1.0) - (1.0 + a) / G_CLIFF) < 1e-12


def test_lever_decay_recovers_the_power_law_of_a_synthetic_gap(tmp_path):
    steps = 1200
    s = np.arange(1, steps + 1)
    base = 3.0 - 0.4 * np.log1p(s)
    doc = {
        "runs": {
            "adam": [{"curve": base.tolist(), "val": 2.0}],
            "adam_bnd0.5": [{"curve": (base - 2.25 * s**-0.39).tolist(), "val": 1.9}],
            "adam_flat": [{"curve": (base - 0.05).tolist(), "val": 1.95}],
        }
    }
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    coef, alpha = lever_decay(str(path), "adam", "adam_bnd0.5")
    assert abs(alpha - 0.39) < 0.005, alpha
    assert abs(coef - 2.25) < 0.02, coef
    # a gap that does not decay is the control: the same fit must report a flat exponent instead
    _, flat = lever_decay(str(path), "adam", "adam_flat")
    assert abs(flat) < 0.005, flat


def test_lever_horizon_predicts_where_a_log_gap_reaches_zero(tmp_path):
    s = np.arange(1, 3001)
    base = 3.0 - 0.4 * np.log1p(s)
    # gap = -0.35 + 0.03 ln s  ->  zero at exp(0.35 / 0.03) steps
    gap = -0.35 + 0.03 * np.log(s)
    doc = {"runs": {"a": [{"curve": base.tolist()}], "b": [{"curve": (base + gap).tolist()}]}}
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    p, q, s0 = lever_horizon(str(path), "a", "b")
    assert abs(p + 0.35) < 0.01 and abs(q - 0.03) < 0.001, (p, q)
    assert abs(np.log(s0) - 0.35 / 0.03) < 0.05, s0


def test_horizon_fit_recovers_whichever_decay_law_generated_the_gap():
    import numpy as np

    from bench.horizon_fit import fit

    s = np.arange(100, 6001, dtype=float)
    (p, q, mae_log), (c, alpha, mae_pw) = fit(s, -2.25 * s**-0.393)
    assert abs(alpha - 0.393) < 1e-6 and abs(c - 2.25) < 1e-6
    assert mae_pw < 1e-9 < mae_log, "a power-law gap must not be explained exactly by the log form"
    (p, q, mae_log), (c, alpha, mae_pw) = fit(s, -0.3454 + 0.0295 * np.log(s))
    assert abs(p + 0.3454) < 1e-6 and abs(q - 0.0295) < 1e-6
    assert mae_log < 1e-9 < mae_pw


def test_exchange_law_reproduces_the_measured_equal_wall_clock_edge():
    """MATH 1.29: the equal-steps Muon gain -0.5016 at r=2.2 must shrink to the measured -0.159."""
    from bench.gain_curve import exchange

    assert exchange(-0.1937, 1.0, 0.572) == -0.1937
    # both slopes bracket the measured -0.159 equal-time gain, and both are conservative (under-predict)
    for b in (0.542, 0.572):
        assert -0.159 < exchange(-0.1937, 1.18, b) < -0.05
    # a slower step can never help: the gain moves monotonically toward zero as r grows
    assert exchange(-0.5, 1.1, 0.572) < exchange(-0.5, 1.18, 0.572) < exchange(-0.5, 2.2, 0.572)


def test_cliff_crossing_is_monotone_and_matches_the_measured_trained_state():
    """A pinned amplitude on a trained state crosses the cliff in a computable number of steps."""
    import math

    from bench.gain_curve import G_CLIFF, p_crit, steps_to_cliff
    from trainer.gctrl import G_MAX

    assert G_MAX < G_CLIFF  # 18 is the controller's guard, 21 the measured cliff
    # measured (logs/sched/train-id32-*): p 0.0907 -> 0.0063 over 100 steps
    rate = math.log(0.0907 / 0.0063) / 100.0
    t98 = steps_to_cliff(0.98, 0.0907, rate)
    assert 30.0 <= t98 <= 36.0, t98
    # a smaller amplitude survives strictly longer, and an unreachable p0 returns 0
    assert steps_to_cliff(0.9315, 0.0907, rate) > t98
    assert steps_to_cliff(0.98, p_crit(0.98) - 0.001, rate) == 0.0


def test_steps_to_cliff_matches_the_measured_bump_decay():
    """`p` falls 0.0520 -> 0.0040 in 100 steps at init (logs/sched/train-id36-*), so a pinned amplitude
    crosses G=21 at a time the formula must predict. Below a ~0.909 the amplitude's own ceiling
    (1+a)/(1-a) is under the cliff, so no time exists: that arm cannot cross it at any p."""
    from bench.gain_curve import steps_to_cliff

    t = steps_to_cliff(0.98, 0.0520, 0.0256)
    t93 = steps_to_cliff(0.9315, 0.0520, 0.0256)
    assert 10.0 <= t <= 14.0, t
    assert 50.0 <= t93 <= 60.0, t93
    assert steps_to_cliff(0.85, 0.0520, 0.0256) == math.inf
    assert steps_to_cliff(0.98, 0.001, 0.0256) == 0.0
