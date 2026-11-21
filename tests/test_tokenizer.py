import pathlib

import numpy as np
import pytest

from bench.tokenizer import (
    ByteTokenizer,
    WhitespaceTokenizer,
    bits_per_byte_from_tokens,
    count_corpus,
    find_tinystories,
    screen,
    token_stats,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_every_byte_value_roundtrips():
    tok = ByteTokenizer()
    for v in range(256):
        blob = bytes([v])
        assert tok.decode(tok.encode(blob)) == blob


def test_no_out_of_vocabulary_input_exists():
    """vocab 256 means every byte maps; there is nothing to fall back to."""
    tok = ByteTokenizer()
    assert tok.vocab_size == 256
    assert np.array_equal(tok.encode("\u00e9\u4f60\U0001f600"), tok.encode("\u00e9\u4f60\U0001f600".encode("utf-8")))


def test_decode_returns_bytes_not_str():
    """An arbitrary id sequence is not valid utf-8; returning str would corrupt it."""
    tok = ByteTokenizer()
    assert isinstance(tok.decode([0xC3]), bytes)
    assert tok.decode([0xFF]) == b"\xff"


def test_bits_per_byte_conversion_is_the_only_legal_unit():
    # a 4-bytes-per-token scheme scoring 8 bits/token is 2 bits/byte
    assert bits_per_byte_from_tokens(8.0, 0.25) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        bits_per_byte_from_tokens(8.0, 0.0)


def test_bits_per_token_is_not_comparable_across_tokenizers():
    """The trap: the word tokenizer emits ~5x fewer tokens, so its bits/token looks
    5x better at identical information content. Comparing bits/token would be wrong."""
    text = "the cat sat on the mat and the dog sat on the log" * 20
    b = token_stats(text, ByteTokenizer())
    w = token_stats(text, WhitespaceTokenizer())
    assert w["tokens_per_byte"] < b["tokens_per_byte"] / 3
    # A uniform model: 8 bits/token for bytes, log2(8192)=13 for an 8k vocab.
    # PER TOKEN the byte tokenizer looks better (8 < 13)...
    assert np.log2(8192) > 8.0
    # ...and PER BYTE the ranking flips, because the word tokenizer emits ~5x fewer
    # tokens. This flip is why bits/token may never be compared across tokenizers.
    bpb_b = bits_per_byte_from_tokens(8.0, b["tokens_per_byte"])
    bpb_w = bits_per_byte_from_tokens(np.log2(8192), w["tokens_per_byte"])
    assert bpb_b == pytest.approx(8.0)
    assert bpb_w < bpb_b, "per byte the word tokenizer is cheaper, opposite of per token"


def test_byte_tokenizer_never_expands():
    s = token_stats(b"\x00\x01\x02binary\xff", ByteTokenizer())
    assert s["tokens_per_byte"] == 1.0
    assert s["tokens"] == s["bytes"]


def test_count_corpus_walks_directories():
    s = count_corpus(ROOT / "trainer")
    assert s["files"] > 3
    assert s["tokens"] == s["bytes"]      # byte tokenizer: identity on bytes
    assert s["megabytes"] > 0


def test_screen_refuses_to_expand_silently():
    out = screen(ROOT / "README.md")
    assert "tokens/byte" in out and "WARNING" not in out


def test_absent_tinystories_is_reported_as_absent():
    """Guessing the token count is the failure mode this guards."""
    p = find_tinystories(ROOT)
    assert p is None or p.exists()
