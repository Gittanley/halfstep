"""The tokenizer card must count what P12.2 claims it counts."""

from __future__ import annotations

import sentencepiece as spm

from bench.tokcard import card


def _tiny(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text("Albert Einstein met Marie Curie again. " * 40, encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / "t"),
        vocab_size=300,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        minloglevel=2,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
    )
    return spm.SentencePieceProcessor(model_file=str(tmp_path / "t.model")), corpus.read_text(encoding="utf-8")


def test_the_card_counts_tokens_bytes_and_entities(tmp_path):
    sp, text = _tiny(tmp_path)
    out = card(sp, text)
    assert out["tokens"] == len(sp.encode(text))
    assert out["bytes"] == len(text.encode("utf-8"))
    assert abs(out["bytes_per_token"] - out["bytes"] / out["tokens"]) < 1e-9
    # Albert, Einstein, Marie and Curie each appear more than five times.
    assert out["entities"] == 4
    assert out["entity_single_token"] >= 0.5


def test_a_byte_tokenizer_scores_one_token_per_byte(tmp_path):
    sp, _ = _tiny(tmp_path)
    text = "".join(chr(0x400 + (i % 64)) for i in range(2000))  # unseen script: byte fallback only
    out = card(sp, text)
    assert out["tokens_per_byte"] >= 1.0
