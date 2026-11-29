"""The allocator's arithmetic: ordering, composition, exclusivity, and the token exchange rate."""

from bench import alloc


def test_the_ordering_is_by_nats_per_gpu_hour_and_the_mask_wins():
    rows = alloc.table()
    assert [r[5] for r in rows] == sorted(r[5] for r in rows), "table must be sorted by nats/GPU-hour"
    assert rows[0][0] == "step_mask_muon"


def test_an_expensive_lever_can_still_win_on_equal_wall_clock():
    """Muon costs 1.348x a step: at equal steps it is the biggest lever, so it must survive the exchange."""
    g_step, r = alloc.LEVERS["muon"][:2]
    assert alloc.equal_time(g_step, r) > g_step, "paying more per step must cost some of the gain back"
    assert 0.4 * abs(g_step) < abs(alloc.equal_time(g_step, r)) < abs(g_step), "the exchange keeps 40-100%"


def test_composition_is_retention_not_a_sum():
    gains = [-0.3, -0.15]
    assert alloc.compose(gains, retention=1.0) == gains[0] + gains[1]
    assert abs(alloc.compose(gains) - (gains[0] + alloc.RETENTION * gains[1])) < 1e-12
    assert alloc.compose([]) == 0.0


def test_the_greedy_takes_one_lever_per_group_and_respects_the_budget():
    chosen, total = alloc.recipe(budget_h=1.0)
    assert total < 0.0
    assert sum(1 for c in chosen if c in ("muon", "step_mask_muon")) <= 1, "muon and its masked form are one axis"
    cheap, _t = alloc.recipe(budget_h=0.5)
    assert _t < 0.5, "the greedy may never exceed its budget"
    assert "step_mask_muon" in cheap, "the best nats-per-hour lever is bought first"
    none, _t0 = alloc.recipe(budget_h=0.10)
    assert none == [], "ten minutes buys no measured lever, so the recipe must be empty"


def test_training_longer_is_far_more_expensive_than_any_lever():
    per_hour = alloc.tokens_per_hour_at()
    assert per_hour < 0.0, "more tokens must lower the loss"
    assert per_hour > -0.05, "an epoch is 12 h for 0.15 nats, so an hour cannot be worth a big lever"
