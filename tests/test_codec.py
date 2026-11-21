"""tests/test_codec.py -- acceptance is coder output length, never wall clock."""
import pathlib

import pytest

from bench.codec import MarkovByteModel, UniformModel, baselines, bits_per_byte, decode, encode

HERE = pathlib.Path(__file__).resolve().parents[1]

SIMPLE = (b"One day, a little girl named Lily found a needle in her room. "
          b"She wanted to share the needle with her mom. Her mom smiled and said, "
          b"\"Yes, Lily, we can share the needle and fix your shirt.\" "
          b"Lily was happy. They both felt happy because they had shared. "
          b"One day, a little boy named Tom found a red ball in the garden. "
          b"He wanted to play with the ball with his dog. The dog ran and ran. "
          b"Tom laughed and said, \"Come back, we can play together!\" ") * 6


def test_roundtrip_is_lossless():
    m = MarkovByteModel.train(SIMPLE)
    syms = list(SIMPLE[:2000])
    blob = encode(m, syms)
    assert decode(m, blob, len(syms)) == syms


def test_uniform_model_is_exactly_8_bits_per_byte():
    m = UniformModel(256)
    assert abs(bits_per_byte(m, b"abcdefgh") - 8.0) < 0.02
    blob = encode(m, list(b"abcdefgh"))
    # 8 symbols x 8 bits = 8 bytes, plus the coder's flush byte: incompressible
    # input cannot shrink, only pay a constant terminator (amortised away on
    # real inputs -- the 1500-byte test above lands within 2% of the analytic
    # figure, which is the assertion that actually matters).
    assert len(blob) == 9


def test_coder_length_matches_the_analytic_figure():
    m = MarkovByteModel.train(SIMPLE)
    text = SIMPLE[:1500]
    analytic = bits_per_byte(m, text)
    actual = 8.0 * len(encode(m, list(text))) / len(text)
    assert abs(actual - analytic) / analytic < 0.02


def test_markov_beats_uniform_on_its_own_domain():
    m = MarkovByteModel.train(SIMPLE)
    simple = bits_per_byte(m, SIMPLE[:2000])
    assert 1.0 < simple < 4.5, simple
    assert simple < bits_per_byte(UniformModel(256), SIMPLE[:2000])


def test_out_of_domain_is_worse_than_in_domain():
    """The falsifiable prediction from Part 9: compression ratio == domain knowledge."""
    prose = (HERE / "README.md").read_bytes()
    m = MarkovByteModel.train(prose)
    in_domain = bits_per_byte(m, prose[:3000])
    out_domain = bits_per_byte(m, SIMPLE[:3000])
    assert in_domain < out_domain, (in_domain, out_domain)


def test_baselines_beat_uniform_and_are_sane():
    b = baselines(SIMPLE)
    for name, bpb in b.items():
        assert 0.5 < bpb < 8.0, (name, bpb)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
