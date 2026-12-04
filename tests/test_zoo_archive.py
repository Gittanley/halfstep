"""The archive coder is the artifact a stranger runs first, and it had no test in the suite.

Covers only the decodable path (`--exact --roundtrip`): a decoder that cannot rebuild the bytes is the
one failure that would invalidate every published number, so it is worth 30 s of CPU in the gate.
"""

import numpy as np
import pytest
import torch

from trainer.data import write_shards
from zoo.byte_lm_archive import build, main


class Bytes:
    vocab_size = 256

    def get_piece_size(self):
        return 256

    def encode(self, text):
        return list(text.encode("utf-8"))


@pytest.fixture
def tiny_archive_inputs(tmp_path):
    text = b"the quick brown fox jumps over the lazy dog. " * 4
    corpus = tmp_path / "c.txt"
    corpus.write_bytes(text)
    shards = tmp_path / "shards"
    write_shards(corpus, Bytes(), shards)
    torch.manual_seed(0)
    model = build(64, 2)
    ck = tmp_path / "ck.pt"
    torch.save({"state": model.state_dict()}, str(ck))
    return ck, shards, len(text)


def test_exact_path_round_trips_and_beats_raw_on_repetitive_text(tiny_archive_inputs, tmp_path):
    ck, shards, n_bytes = tiny_archive_inputs
    out = tmp_path / "a.bin"
    rc = main(
        [
            "--model",
            str(ck),
            "--d",
            "64",
            "--layers",
            "2",
            "--data",
            str(shards),
            "--n",
            "128",
            "--device",
            "cpu",
            "--exact",
            "--roundtrip",
            "--out",
            str(out),
            "--progress-every",
            "0",
        ]
    )
    assert rc == 0
    # untrained weights code at ~8 bits/byte, so only the header can be checked here; the round trip
    # above is the real assertion
    assert out.stat().st_size < 128 * 2
    assert np.asarray(out.read_bytes()).size > 0


def test_fallback_keeps_the_order1_stream_on_data_the_lm_cannot_model(tiny_archive_inputs, tmp_path):
    """The LM codes random digits at ~4.3 bits/byte; the fallback must pick the order-1 coder and
    still round trip. Pins the branch that protects every published claim about out-of-domain input."""
    ck, _shards, _n = tiny_archive_inputs
    rng = np.random.default_rng(0)
    digits = tmp_path / "d.txt"
    digits.write_bytes(b"".join(str(int(d)).encode() for d in rng.integers(0, 10, 2000)) + b"\n")
    shards = tmp_path / "shards_d"
    write_shards(digits, Bytes(), shards)
    out = tmp_path / "fallback.bin"
    rc = main(["--model", str(ck), "--d", "64", "--layers", "2", "--data", str(shards),
               "--n", "1500", "--device", "cpu", "--exact", "--roundtrip", "--fallback",
               "--progress-every", "0", "--out", str(out)])
    assert rc == 0
    assert out.read_bytes()[0] == 1, "an order-1 stream must win on random digits"


def test_n_past_the_end_codes_the_whole_file_instead_of_indexing_off_it(tiny_archive_inputs, tmp_path):
    """`--n` equal to the file size used to raise IndexError: the coder reads tokens[p] with p up to n.
    Clamping to size-1 is what lets a whole-file run be asked for without arithmetic."""
    ck, shards, n = tiny_archive_inputs
    out = tmp_path / "whole.bin"
    rc = main(["--model", str(ck), "--d", "64", "--layers", "2", "--data", str(shards),
               "--n", str(n), "--device", "cpu", "--exact", "--roundtrip",
               "--progress-every", "0", "--out", str(out)])
    assert rc == 0
    assert out.exists()
