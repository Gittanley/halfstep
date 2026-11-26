"""Offline checks for the diversity metric, no model and no GPU."""

import numpy as np

from bench.diversity import boot, metrics, ngrams


class StubSp:
    """One id per character, so a string's tokens are its characters."""

    def encode(self, s, out_type=int):
        del out_type
        return [ord(c) for c in s]


def test_ngrams_counts_windows():
    assert ngrams([1, 2, 3], 2) == [(1, 2), (2, 3)]
    assert ngrams([1], 2) == []


def test_a_repeating_text_is_less_diverse_than_a_varied_one():
    sp = StubSp()
    loops = ["abab" * 50]
    rng = np.random.default_rng(0)
    varied = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz0123456789"), 200))]
    a = metrics(loops, sp)
    b = metrics(varied, sp)
    assert a["distinct3"][0] < 0.3 < b["distinct3"][0]
    assert a["bits_per_token"][0] < b["bits_per_token"][0]


def test_novelty_is_measured_against_earlier_samples_only():
    sp = StubSp()
    text = "abcdefgh" * 25
    one = metrics([text], sp)["novel4"][0]
    two = metrics([text, text], sp)["novel4"]
    assert one > 0.99
    assert two[1] == 0.0  # the second copy is entirely old


def test_the_bootstrap_error_bar_shrinks_with_the_sample_count():
    vals = list(np.random.default_rng(0).normal(0.0, 1.0, 200))
    _, se_small = boot(vals[:20])
    _, se_big = boot(vals)
    assert se_big < se_small / 2
