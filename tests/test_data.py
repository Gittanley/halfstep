import json

import numpy as np
import pytest

from trainer.data import Shards, write_shards


class FakeTok:
    """Deterministic byte tokenizer stand-in: no model file needed for the pipeline tests."""

    vocab_size = 256

    def get_piece_size(self):
        return self.vocab_size

    def encode(self, text):
        return list(text.encode("utf-8"))


def make_corpus(tmp_path, n_bytes=5000, name="c.txt"):
    """ASCII text, because write_shards decodes to UTF-8 before tokenizing.
    Feeding it arbitrary bytes would test a case a text corpus never has."""
    p = tmp_path / name
    pattern = b"the quick brown fox jumps over the lazy dog. "
    p.write_bytes((pattern * (n_bytes // len(pattern) + 1))[:n_bytes])
    return p


def test_shards_roundtrip_the_full_token_stream(tmp_path):
    corpus = make_corpus(tmp_path)
    out = tmp_path / "shards"
    m = write_shards(corpus, FakeTok(), out, tokens_per_shard=1024)
    expected = np.frombuffer(corpus.read_bytes(), dtype=np.uint8)
    assert m["tokens"] == expected.size
    assert len(m["shards"]) == int(np.ceil(expected.size / 1024))
    got = np.concatenate([np.fromfile(str(out / s["file"]), dtype=np.uint16) for s in m["shards"]])
    assert np.array_equal(got.astype(np.uint16), expected.astype(np.uint16))


def test_manifest_records_the_numbers_a_run_needs(tmp_path):
    corpus = make_corpus(tmp_path, 4096)
    out = tmp_path / "s"
    m = write_shards(corpus, FakeTok(), out, tokens_per_shard=1000)
    on_disk = json.loads((out / "manifest.json").read_text())
    assert on_disk["tokens"] == m["tokens"] == 4096
    assert on_disk["source_bytes"] == 4096
    assert on_disk["tokens_per_byte"] == pytest.approx(1.0)
    assert on_disk["vocab"] == 256 and on_disk["dtype"] == "uint16"
    assert sum(s["tokens"] for s in on_disk["shards"]) == 4096


def test_vocabulary_too_large_for_the_dtype_is_refused(tmp_path):
    """Silent truncation of token ids would be an unrecoverable data bug."""
    corpus = make_corpus(tmp_path)

    class Big(FakeTok):
        vocab_size = 70000

    with pytest.raises(ValueError):
        write_shards(corpus, Big(), tmp_path / "x", tokens_per_shard=1024)


def test_shards_object_cross_checks_manifest_against_files(tmp_path):
    corpus = make_corpus(tmp_path)
    out = tmp_path / "s"
    write_shards(corpus, FakeTok(), out, tokens_per_shard=2048)
    sh = Shards(out)
    assert sh.total_tokens == 5000
    assert sh.manifest["vocab"] == 256


def test_batches_stay_inside_one_shard_and_are_shifted(tmp_path):
    corpus = make_corpus(tmp_path)
    out = tmp_path / "s"
    write_shards(corpus, FakeTok(), out, tokens_per_shard=2048)
    sh = Shards(out)
    gen = np.random.default_rng(0)
    for _ in range(50):
        x, y = sh.batch(4, 32, gen)
        assert x.shape == (4, 32) and y.shape == (4, 32)
        assert np.array_equal(y[:, :-1], x[:, 1:])
        assert x.min() >= 0 and x.max() < 256


def test_sampling_is_deterministic_given_the_seed(tmp_path):
    corpus = make_corpus(tmp_path)
    out = tmp_path / "s"
    write_shards(corpus, FakeTok(), out, tokens_per_shard=1024)
    sh = Shards(out)
    a = sh.batch(4, 16, np.random.default_rng(7))
    b = sh.batch(4, 16, np.random.default_rng(7))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_shards_shorter_than_seq_len_are_skipped(tmp_path):
    corpus = make_corpus(tmp_path, 500)
    out = tmp_path / "s"
    write_shards(corpus, FakeTok(), out, tokens_per_shard=100)
    sh = Shards(out)
    x, _ = sh.batch(2, 16, np.random.default_rng(0))
    assert x.shape == (2, 16)


def test_a_corpus_shorter_than_one_shard_still_works(tmp_path):
    corpus = make_corpus(tmp_path, 512)
    out = tmp_path / "s"
    m = write_shards(corpus, FakeTok(), out, tokens_per_shard=10_000)
    assert len(m["shards"]) == 1 and m["tokens"] == 512
    sh = Shards(out)
    x, _ = sh.batch(2, 8, np.random.default_rng(0))
    assert x.shape == (2, 8)


def test_chunked_tokenisation_matches_whole_file(tmp_path):
    """write_shards streams the corpus in chunks; chunking must not change the token stream."""
    import numpy as np
    import sentencepiece as spm

    tok_path = "data/tokenizer/ts8k.model"
    corpus = "data/tinystories/_probe24.txt"
    import pathlib
    if not (pathlib.Path(tok_path).exists() and pathlib.Path(corpus).exists()):
        import pytest
        pytest.skip("tokenizer or corpus sample missing")

    from trainer.data import write_shards

    tok = spm.SentencePieceProcessor(model_file=tok_path)
    text = pathlib.Path(corpus).read_text(encoding="utf-8", errors="ignore")
    want = np.asarray(tok.encode(text), dtype=np.uint16)[:400_000]

    a = write_shards(corpus, tok, str(tmp_path / "chunked"), tokens_per_shard=100_000,
                     limit_bytes=None, chunk_bytes=4096)
    got = np.concatenate([np.fromfile(str(tmp_path / "chunked" / s["file"]), dtype=np.uint16)
                          for s in a["shards"]])
    n = min(len(got), len(want))
    assert n > 1000
    assert np.array_equal(got[:n], want[:n]), "chunked tokenization differs from whole-file"
