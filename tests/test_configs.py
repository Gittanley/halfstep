import pytest

from trainer.configs import LADDER, get, regime
from trainer.cost_model import param_breakdown
from trainer.model import TinyLM, n_params


def test_ladder_is_ordered_small_to_large():
    sizes = [regime(r)["params"] for r in LADDER]
    assert sizes == sorted(sizes)
    assert [r.name for r in LADDER] == ["micro", "small", "reference"]


def test_get_rejects_unknown_rungs():
    with pytest.raises(KeyError):
        get("huge")


def test_the_flagship_body_is_gettable_but_not_in_the_ladder():
    """smol135 quotes throughput at the product size; putting it on the ladder would invite a
    quality comparison against rungs trained on two orders fewer tokens."""
    r = get("smol135")
    assert (r.model.d, r.model.layers, r.model.heads, r.model.ffn) == (576, 30, 9, 1536)
    assert param_breakdown(r.cost)["total"] == 97_615_872  # 8192 vocab; 49,152 adds 28 M more
    assert "smol135" not in [x.name for x in LADDER]


def test_tiny_rung_is_gettable_but_not_in_the_ladder():
    assert get("tiny").name == "tiny"
    assert "tiny" not in [r.name for r in LADDER]


def test_cost_model_and_torch_model_agree_exactly():
    """The two config families must differ only by learned positions and LayerNorm gains.
    Any other gap means one of them has drifted from the architecture."""
    for r in (*LADDER, get("smol135")):
        c = r.cost
        expected = (param_breakdown(c)["total"]
                    + c.ctx * c.d                 # learned position embedding
                    + c.layers * 4 * c.d          # two LayerNorms per block
                    + 2 * c.d)                    # final LayerNorm
        assert n_params(TinyLM(r.model)) == expected, r.name


def test_regime_shares_match_the_recorded_transfer_argument():
    """body:embed 1.50 / 3.38 / 6.00 is why micro cannot settle body questions."""
    got = [round(regime(r)["body_to_embed"], 2) for r in LADDER]
    assert got == [1.50, 3.38, 6.00]
    assert round(regime(LADDER[0])["embed_share"], 3) == 0.400
    assert round(regime(LADDER[2])["embed_share"], 3) == 0.143


def test_ffn_ratio_is_held_constant_across_the_ladder():
    """A ladder that also changes ffn/d would confound depth with width."""
    for r in LADDER:
        assert r.model.ffn == 4 * r.model.d


def test_every_rung_carries_its_trust_statement():
    for r in LADDER:
        assert len(r.trust) > 20


def test_with_vocab_changes_the_embedding_and_nothing_else():
    """A vocab comparison must vary only the tokenizer-side tables, or the arms differ in more
    than one knob."""
    from trainer import configs

    small = configs.with_vocab(configs.MICRO, 4096)
    assert small.model.vocab == 4096 and small.cost.vocab == 4096
    for field in ("ctx", "d", "layers", "heads", "ffn"):
        assert getattr(small.cost, field) == getattr(configs.MICRO.cost, field)
    assert small.train.batch_size == configs.MICRO.train.batch_size
    assert small.train.seq_len == configs.MICRO.train.seq_len
    assert small.name == "micro"
    assert configs.MICRO.model.vocab == 8192  # the original is untouched
