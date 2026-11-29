"""The one-launch predictor has to be invertible and has to reproduce the recorded hero endpoint."""

from bench import train_once


def test_the_hero_budget_is_one_epoch_at_the_pinned_parameter_count():
    assert train_once.PARAMS == 29_639_680
    assert train_once.STEPS == 94_543
    assert abs(train_once.STEPS * train_once.TOK_PER_STEP - train_once.EPOCH_TOKENS_M * 1e6) < train_once.TOK_PER_STEP


def test_the_annealed_endpoint_is_predicted_within_two_seed_sd():
    p, _err = train_once.fit_level()
    hero = train_once.predict_tokens(p, train_once.EPOCH_TOKENS_M) + train_once.anneal_gain()
    assert abs(hero - train_once.HERO[1]) < 2 * train_once.SEED_SD


def test_a_gain_inverts_to_the_token_count_that_would_buy_it():
    """The token equivalent must round-trip: level(tokens(g)) == level(epoch) + g."""
    for gain in (-0.05, -0.10, -0.38):
        tokens = train_once.token_equivalent(gain)
        assert tokens > train_once.EPOCH_TOKENS_M, "a negative gain cannot need fewer tokens than the epoch"
        assert abs(train_once.level(tokens) - (train_once.level() + gain)) < 1e-6


def test_inverting_a_target_below_the_asymptote_is_reported_unreachable():
    assert train_once.invert(0.5)["reachable"] is False


def test_the_check_backtest_passes():
    assert train_once.check() == 0
