import numpy as np

from bench.windows import feats_single, feats_windows, loo, window_means


def test_loo_recovers_a_linear_law():
    # The intercept column must not be standardised: a constant column has sd 0 and
    # scaling it by 1/1e-12 injects float noise. Before that fix this MAE was 0.068.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 1))
    y = 3.0 + 2.0 * x[:, 0] + 0.01 * rng.normal(size=60)
    X = np.column_stack([np.ones(60), x])
    pred = loo(X, y)
    assert np.mean(np.abs(pred - y)) < 0.05


def test_window_means_separate_an_early_drop_from_a_late_one():
    early = [0.0] * 100 + [1.0] * 200
    late = [1.0] * 200 + [0.0] * 100
    we, wl = window_means(early, 300), window_means(late, 300)
    assert we[0] < we[2] and wl[0] > wl[2]
    assert abs(we[0] - wl[0]) > 0.5


def test_a_single_window_cannot_tell_two_shapes_apart():
    # Same last-25 mean, different history: the one-number protocol is blind to it.
    a = {"curve": [0.0] * 175 + [1.0] * 25}
    b = {"curve": [1.0] * 175 + [1.0] * 25}
    ctrl = {"curve": [1.0] * 200}
    assert abs(feats_single(a, ctrl, 200)[1] - feats_single(b, ctrl, 200)[1]) < 1e-12
    assert abs(feats_windows(a, ctrl, 200)[1] - feats_windows(b, ctrl, 200)[1]) > 0.5
