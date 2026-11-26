from types import SimpleNamespace

import numpy as np

from bench.vram_law import endpoint, fit, terms


def _cfg(vocab=8192, d=512, layers=8, depth=0):
    return SimpleNamespace(vocab=vocab, d=d, layers=layers, depth=depth)


def test_the_line_recovers_coefficients_it_was_given():
    truth = np.array([1.5e-05, 60.0, 15.0, 100.0])
    # one row per column, so the design is full rank: a real sweep has batch in every column and is NOT
    basis = np.eye(4)
    rows = [{"terms": list(r), "peak_mib": float(r @ truth)} for r in basis]
    coef, _, _ = fit(rows)
    assert np.allclose(coef, truth, rtol=1e-6, atol=1e-6)


def test_a_batch_sweep_alone_cannot_separate_the_two_activation_columns():
    """Why the sweep varies the rung as well as the batch: A and G are both linear in batch."""
    cfg = _cfg()
    truth = np.array([1.5e-05, 60.0, 15.0, 100.0])
    rows = [
        {"terms": terms(cfg, 3.0e7, b, 512), "peak_mib": float(np.array(terms(cfg, 3.0e7, b, 512)) @ truth)}
        for b in (2, 4, 8)
    ]
    coef, _, _ = fit(rows)
    assert not np.allclose(coef, truth, rtol=1e-3, atol=1e-3)


def test_the_endpoint_prediction_grows_with_batch_and_is_extrapolation_sized():
    coef = np.array([1.1e-05, 62.0, 15.0, 27.0])
    small = endpoint(coef, 29_639_680, 512, 8, 8192, 8, 512)
    big = endpoint(coef, 147_372_032, 1024, 11, 8192, 8, 512)
    assert big > small
    assert endpoint(coef, 147_372_032, 1024, 11, 8192, 8, 512) > endpoint(coef, 147_372_032, 1024, 11, 8192, 4, 512)


def test_terms_count_params_activations_and_logits_separately():
    t = terms(_cfg(), 1_000_000, 8, 512)
    assert t[0] == 1_000_000
    assert t[1] == 8 * 512 * 512 / 1e6 * 8  # B*S*d*L in millions of elements
    assert t[2] == 8 * 512 * 8192 / 1e6  # B*S*V in millions of logits
    assert t[3] == 1.0
    # depth sharing: compute depth, parameter count
    assert terms(_cfg(depth=16), 1_000_000, 8, 512)[1] == 2 * t[1]
