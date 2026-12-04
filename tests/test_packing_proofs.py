"""The packing lemmas must keep checking, and must keep checking against the shipped packer."""

from __future__ import annotations

from proofs import packing


def test_the_packing_lemmas_hold():
    assert packing.lemma_pack_roundtrip() == "proved"
    assert packing.lemma_no_third_code() == "proved"
    assert packing.lemma_scale_is_positive() == "proved"
    assert packing.exhaustive_pack_roundtrip().startswith("proved through the shipped packer")
