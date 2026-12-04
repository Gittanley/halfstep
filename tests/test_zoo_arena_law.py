"""The zoo's arena-law item has to keep its only two promises: the target is the sim, and the net is
learning something the naive guess cannot. Both are cheap to check; the capacity sweep is not a test."""

from __future__ import annotations

import numpy as np

from zoo import arena_law as law


def test_the_closed_form_is_the_sim_on_wall_free_rows():
    x, y, free = law.collect(resets=1, steps=4, n=256, seed=11)
    assert free.mean() > 0.5
    err = np.abs(law.closed_form(x)[free] - y[free])
    assert err[:, 0].mean() < 1e-3 and err[:, 2].mean() < 1e-6


def test_a_ternary_net_beats_the_naive_guess_on_the_same_bytes():
    x, y, _free = law.collect(resets=1, steps=6, n=2048, seed=12)
    model, stats = law.fit(x, y, 64, steps=800)
    got = law.residual_static(law._predict(model, stats, x), y)[0]
    naive = law.residual_static(law.naive(x), y)[0]
    assert got < 0.6 * naive, (got, naive)
    assert law.packed_bytes(model) < 4096
