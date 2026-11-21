import pytest

from trainer.cost_model import (
    RATES,
    Cfg,
    fwd_macs_per_token,
    hours,
    non_gemm_visits_per_token,
    param_breakdown,
    plan,
    step_macs_per_token,
)

CFG = Cfg()


def test_reference_config_is_29_4M_not_17_3M():
    assert param_breakdown(CFG)["total"] == 29_360_128


def test_macs_per_token_is_3N_not_6N():
    """6ND is FLOPs. Counting it as MACs doubles every schedule estimate."""
    f = fwd_macs_per_token(CFG)
    assert f["total"] == 33_554_432
    assert f["total"] == param_breakdown(CFG)["total"] + f["attention"]


def test_backward_is_twice_forward_stage_by_stage():
    s = step_macs_per_token(CFG)
    assert s["bwd_dx"] == s["fwd"] and s["bwd_dw"] == s["fwd"]
    assert s["total"] == 3 * s["fwd"]


def test_attention_terms_are_not_dropped():
    assert fwd_macs_per_token(CFG)["attention"] == 8 * 2 * 512 * 512


def test_non_gemm_work_is_counted_but_not_timed():
    v = non_gemm_visits_per_token(CFG)
    assert v["softmax_fwd"] == 8 * CFG.ctx
    assert set(plan(CFG)) == {"fwd_s", "bwd_dx_s", "bwd_dw_s", "step_s", "dW_engine"}


def test_integer_dW_is_the_expensive_decision():
    a, b = plan(CFG, "dp4a"), plan(CFG, "bf16")
    assert b["step_s"] > a["step_s"]
    assert b["step_s"] / a["step_s"] == pytest.approx(2.34, abs=0.05)


def test_epoch_times_match_hand_arithmetic():
    # 100_663_296 MACs/token * 470e6 tokens / 4.13e12 MAC/s / 3600
    # 33.55M/4.13e12 + 33.55M/3.75e12 + 33.55M/3.42e12 = 26.9 us/token
    assert hours(CFG, 470e6, "dp4a") == pytest.approx(3.51, abs=0.02)
    assert hours(CFG, 470e6, "bf16") == pytest.approx(8.22, abs=0.05)


def test_rates_are_mac_rates_not_flop_rates():
    """dp4a measured 4.13 T-MAC/s = 8.26 TFLOP/s. Anything near 8 T-MAC/s would be
    the register-resident ceiling that no memory-fed GEMM reaches."""
    assert RATES["dp4a"] < 5e12


def test_tokenizer_choice_is_a_4x_schedule_decision():
    """Same 2.2 GB of text: byte-level tokens cost 4x a 4-byte BPE."""
    from trainer.cost_model import hours_for_corpus
    byte = hours_for_corpus(CFG, 2.2, 1.00)
    bpe = hours_for_corpus(CFG, 2.2, 0.25)
    assert byte / bpe == pytest.approx(4.0, abs=0.01)
    assert byte > 15.0 and bpe > 3.5


def test_the_470m_token_estimate_was_a_bpe_figure():
    """470M tokens implies 0.21 tokens/byte for ~2.2 GB, i.e. a BPE-ish tokenizer,
    NOT the byte-level tokenizer whose epoch would be ~4x longer."""
    implied = 470e6 / (2.2 * 1e9)
    assert 0.15 < implied < 0.30


def test_epoch_hours_uses_the_measured_tokenizer():
    """Every schedule number derives from CORPUS, which carries its own measurement."""
    from trainer.cost_model import CORPUS, corpus_tokens, epoch_hours
    assert CORPUS["tokens_per_byte"] == 0.2358          # measured on the valid split
    assert 0.44e9 < corpus_tokens(dedup=False) < 0.48e9     # 0.4538 B tokens, original
    assert 0.36e9 < corpus_tokens() < 0.40e9               # 0.3811 B tokens, deduplicated
    assert epoch_hours(dW_engine="dp4a") == pytest.approx(2.85, abs=0.08)
    assert epoch_hours(dW_engine="bf16") == pytest.approx(6.66, abs=0.20)
    # deduplication removes 15.11% of stories but only 15.64% of bytes
    assert CORPUS["stories_dedup"] / CORPUS["stories"] == pytest.approx(0.8489, abs=0.001)
    # the byte-level alternative costs 4.2x more for identical text
    from trainer.cost_model import hours_for_corpus
    assert hours_for_corpus(CFG, CORPUS["bytes_dedup"] / 1e9, 1.0) / epoch_hours() == pytest.approx(4.2, abs=0.1)
