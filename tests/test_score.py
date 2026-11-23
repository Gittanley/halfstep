"""The scoring protocol must not be able to lie about units.

These tests pin the identity that converts nats to bits per byte, the measured tokens/byte the
conversion is applied with, and the refusal to convert at all when the byte budget is unknown.
"""

import json
import math

import pytest

from bench.score import bpb, nats_from_bpb, tokens_per_byte

TINY_TPB = 3101936 / 13054131


def test_the_bpb_identity_reproduces_the_shipped_row():
    # shipped artifact: 1.5042 nats on TinyStories, and the documented 0.5157 BPB
    assert bpb(1.5042, TINY_TPB) == pytest.approx(0.5157, abs=5e-4)
    assert 1.0 / (1.0 / TINY_TPB) / math.log(2) == pytest.approx(0.3428, abs=5e-4)


def test_bpb_and_nats_invert_each_other():
    for bits in (0.4, 0.5157, 1.05):
        assert bpb(nats_from_bpb(bits, TINY_TPB), TINY_TPB) == pytest.approx(bits, abs=1e-12)


def test_a_denser_tokenizer_lowers_nats_per_token_but_not_bpb():
    # 8 bits/token at 4 bytes/token and 6 bits/token at 3 bytes/token are the same text at the same cost
    assert bpb(8 * math.log(2), 0.25) == pytest.approx(bpb(6 * math.log(2), 1 / 3), abs=1e-12)


def test_tokens_per_byte_comes_from_the_manifest(tmp_path):
    d = tmp_path / "shards"
    d.mkdir()
    (d / "manifest.json").write_text(
        json.dumps({"source": "x.txt", "source_bytes": 1000, "tokens": 250, "shards": [{"tokens": 250}]}),
        encoding="utf-8",
    )
    assert tokens_per_byte(str(d)) == pytest.approx((0.25, 250, 1000))


def test_a_mismatched_text_file_is_flagged_not_silently_converted(tmp_path, capsys):
    d = tmp_path / "shards"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"source_bytes": 1000, "tokens": 250}), encoding="utf-8")
    text = tmp_path / "other.txt"
    text.write_text("x" * 800, encoding="utf-8")
    tpb, _, nbytes = tokens_per_byte(str(d), str(text))
    assert (tpb, nbytes) == pytest.approx((0.25, 1000))
    assert "WARNING" in capsys.readouterr().err


def test_no_byte_budget_is_an_error_not_a_guess(tmp_path):
    d = tmp_path / "shards"
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"tokens": 250}), encoding="utf-8")
    with pytest.raises(ValueError, match="source_bytes"):
        tokens_per_byte(str(d))
    with pytest.raises(ValueError, match="positive"):
        bpb(1.0, 0.0)
