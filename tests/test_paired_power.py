"""The identifiability relation must invert itself: a protocol whose se is sigma/sqrt(n) resolves a delta
exactly when the token count reaches (z*sigma/delta)**2."""

import math

import numpy as np

from bench.paired_power import power


def test_the_token_count_reported_is_the_one_that_reaches_two_sigma():
    rng = np.random.default_rng(0)
    sigma = 3.0
    n = 40_000
    tok = [rng.normal(0.05, sigma, 500) for _ in range(n // 500)]
    batch = [float(t.mean()) for t in tok]
    res = power(tok, batch)
    assert abs(res["sigma_per_token"] - sigma) < 0.05 * sigma
    need = res["tokens_for_2sigma_iid"]["0.01"]
    # a protocol with that many tokens really does read 0.01 nats at 2 se
    assert abs(2.0 * sigma / math.sqrt(need) - 0.01) < 1e-4  # rounding to whole tokens
    assert res["tokens"] == n


def test_a_correlated_corpus_costs_more_tokens_than_the_iid_bar_says():
    # batches carry a shared offset, so the batch-level se is larger than the per-token bar pretends
    rng = np.random.default_rng(1)
    offs, tok = [], []
    for _ in range(20):
        o = rng.normal(0.0, 1.0)
        t = rng.normal(0.0, 1.0, 500) + o
        offs.append(float(t.mean()))
        tok.append(t)
    res = power(tok, offs)
    assert res["se_batch_level"] > res["se_per_token_iid"]
    assert res["effective_sample_factor"] > 1.0
    for k, v in res["tokens_for_2sigma_batch"].items():
        assert v > res["tokens_for_2sigma_iid"][k], k
