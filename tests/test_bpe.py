import pathlib

import pytest

pytest.importorskip("sentencepiece")

from bench.train_bpe import measure, train

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = tmp_path_factory.mktemp("bpe")
    corpus = d / "corpus.txt"
    corpus.write_text(("One day, a little girl named Lily found a needle in her room. "
                       "She wanted to share it with her mom. " * 400 + "\n") * 40,
                      encoding="utf-8")
    sp, sampled, _ = train(corpus, vocab_size=320, sample_bytes=10_000_000,
                           out_prefix=str(d / "m"))
    return sp, corpus


def test_roundtrip_is_lossless_with_byte_fallback(model):
    sp, _ = model
    text = "One day, Lily found a needle \u2014 she said \u201csharp!\u201d \U0001f600"
    assert sp.decode(sp.encode(text)) == text


def test_bpe_reduces_tokens_per_byte_below_one(model):
    sp, corpus = model
    n_tok, n_bytes, tpb = measure(sp, corpus, 0, 200_000)
    assert n_bytes > 0
    assert 0.05 < tpb < 1.0, "text BPE must be under 1 token/byte, got %.3f" % tpb


def test_bpe_can_expand_on_adversarial_bytes(model):
    """tokens/byte is a property of the CORPUS, not of the vocab size. Measured on this
    model: English text 0.245 tokens/byte, a near-random byte blob 0.925 - a 3.8x swing.
    (byte_fallback keeps arbitrary bytes representable, so the blob does not exceed 1.0;
    it merely stops compressing.) That swing is why the cost model must use a number
    measured on the real corpus rather than a figure derived from the vocab size."""
    sp, corpus = model
    _, _, eng = measure(sp, corpus, 0, 200_000)
    blob = bytes(range(256)) * 20
    text = blob.decode("latin-1")
    noise = len(sp.encode(text)) / len(text.encode("utf-8"))
    assert noise > 1.5 * eng, "noise %.3f should cost far more than text %.3f" % (noise, eng)
    assert 0.85 < noise < 1.05


MEASURED = ROOT / "data" / "tokenizer" / "ts8k.model"


@pytest.mark.skipif(not MEASURED.exists(), reason="8k BPE artifact not present")
def test_trained_bpe_reproduces_the_recorded_tokens_per_byte():
    """Drift guard on the artifact that every schedule number depends on.
    Recorded on the held-out valid split: 0.2358 tokens/byte, 0.458B tokens."""
    import sentencepiece as _spm
    sp = _spm.SentencePieceProcessor(model_file=str(MEASURED))
    assert sp.get_piece_size() == 8192
    valid = ROOT / "data" / "tinystories" / "TinyStories-valid.txt"
    if not valid.exists():
        pytest.skip("corpus not downloaded")
    n_tok, n_bytes, tpb = measure(sp, valid, 0, valid.stat().st_size)
    assert 0.20 < tpb < 0.30, "tokens/byte drifted to %.4f" % tpb
    total = (ROOT / "data" / "tinystories" / "TinyStories-train.txt").stat().st_size
    assert 0.40e9 < total * tpb < 0.52e9, "whole-file token count drifted"
