"""Oracle and state-machine tests for the coder (bench/codec.py) and the sampler (trainer/data.py).

The coder oracle is information-theoretic, not a copy of the coder: an encoder that writes the wrong
cumulative interval changes the output length away from -sum log2 p, and a decoder that reads a different
interval fails the round trip. Both directions are checked, so "wrong in the same way twice" cannot pass.

The sampler is a state machine: rules draw batches and reset the generator, invariants hold after every
transition (y == x+1, one shard per row, same seed reproduces the batch).
"""
import json
import os
import pathlib

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from bench.codec import FREQ_TOTAL, UniformModel, decode, encode
from trainer.data import Shards, write_shards

# One knob so a mutation run can cut the example budget: HYP_MAX=30 pytest ...
MAX = int(os.environ.get("HYP_MAX", "0")) or 300


class RaggedModel:
    """A model whose symbol probabilities are wildly unequal, quantised the way bench/codec.py does it."""

    def __init__(self, probs):
        p = np.asarray(probs, dtype=np.float64)
        assert p.sum() > 0
        counts = np.maximum(np.round(p / p.sum() * FREQ_TOTAL).astype(np.int64), 1)
        cum = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
        self._cum = cum
        self.vocab = int(len(cum) - 1)

    def cum(self, prefix):
        return self._cum, int(self._cum[-1])


def analytic_bits(model, symbols):
    bits, prefix = 0.0, []
    for s in symbols:
        cum, total = model.cum(prefix)
        bits -= np.log2((cum[s + 1] - cum[s]) / total)
        prefix.append(s)
    return bits


PROBS = st.lists(st.integers(1, 1000), min_size=2, max_size=8)


@settings(max_examples=MAX, deadline=None, suppress_health_check=[HealthCheck.filter_too_much])
@given(probs=PROBS, data=st.data())
def test_round_trip_and_length_bound_on_a_ragged_model(probs, data):
    model = RaggedModel(probs)
    n = data.draw(st.integers(1, 40))
    syms = [data.draw(st.integers(0, model.vocab - 1)) for _ in range(n)]
    blob = encode(model, syms)
    assert decode(model, blob, n) == syms
    bits = analytic_bits(model, syms)
    # a correct arithmetic coder is within a couple of bytes of -sum log2 p, in both directions
    assert len(blob) * 8 <= bits + 40, (len(blob) * 8, bits)
    assert len(blob) * 8 >= bits - 2, (len(blob) * 8, bits)


@settings(max_examples=MAX * 2 // 3, deadline=None)
@given(data=st.data())
def test_round_trip_on_an_adversarial_pattern(data):
    model = UniformModel(256)
    kind = data.draw(st.integers(0, 3))
    n = data.draw(st.integers(1, 64))
    v = data.draw(st.integers(0, 255))
    if kind == 0:
        syms = [v] * n                                    # one long run
    elif kind == 1:
        syms = [v, 255 - v] * (n // 2 + 1)
        syms = syms[:n]                                   # alternating pair
    elif kind == 2:
        syms = list(range(n))                             # monotone
    else:
        syms = [0] * n                                    # the extreme symbol on both ends
        syms[0] = syms[-1] = 255
    assert decode(model, encode(model, syms), len(syms)) == syms


def test_a_symbol_outside_the_vocabulary_is_refused():
    with pytest.raises(ValueError, match="outside model vocabulary"):
        encode(UniformModel(256), [256])


class FakeTok:
    """Stand-in tokenizer with globally increasing ids: the i-th character of the corpus becomes token i.

    That makes a shard's token ids equal its global offset range, which is what lets the tests below tell a
    crop that stays inside one shard from one that straddles a boundary -- `trainer/data.py` documents
    "cross-shard crops are skipped, never wrapped", and a plain byte-valued fake cannot observe it.
    """

    vocab_size = 8192

    def __init__(self):
        self.n = 0

    def encode(self, text):
        ids = list(range(self.n, self.n + len(text)))
        self.n += len(text)
        return ids

    def get_piece_size(self):
        return 8192


def make_shards(tmp_path, sizes=(200, 150, 90), tokens_per_shard=100):
    """A corpus of `sum(sizes)` characters, cut into shards of `tokens_per_shard` tokens."""
    out = pathlib.Path(tmp_path) / "shards"
    text = "".join("x" * n for n in sizes)
    path = pathlib.Path(tmp_path) / "corpus.txt"
    path.write_text(text, encoding="utf-8")
    write_shards(path, FakeTok(), out, tokens_per_shard=tokens_per_shard)
    return out


def shard_ranges(out):
    m = json.loads((pathlib.Path(out) / "manifest.json").read_text(encoding="utf-8"))
    starts = np.cumsum([0] + [s["tokens"] for s in m["shards"]])
    return [(int(starts[i]), int(starts[i + 1])) for i in range(len(starts) - 1)]


class SamplerMachine(RuleBasedStateMachine):
    """Every transition must leave the sampler's contract intact."""

    def __init__(self):
        super().__init__()
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()
        self.out = make_shards(self._tmp.name)
        self.view = Shards(self.out, cache=True)
        self.ranges = shard_ranges(self.out)
        self.seed = 0
        self.last = None

    def teardown(self):
        self._tmp.cleanup()

    @rule(batch_size=st.integers(1, 4), seq_len=st.integers(1, 20), seed=st.integers(0, 10_000))
    def draw(self, batch_size, seq_len, seed):
        self.seed = seed
        self.last = (batch_size, seq_len, self.view.batch(batch_size, seq_len, np.random.default_rng(seed)))

    @precondition(lambda self: self.last is not None)
    @rule()
    def redraw_with_the_same_seed(self):
        batch_size, seq_len, (x, y) = self.last
        again = self.view.batch(batch_size, seq_len, np.random.default_rng(self.seed))
        assert np.array_equal(again[0], x) and np.array_equal(again[1], y), "same seed, different batch"

    @precondition(lambda self: self.last is not None)
    @rule()
    def reset(self):
        self.last = None

    @invariant()
    def next_token_follows(self):
        assert self.view.total_tokens == self.view.sizes.sum()
        if self.last is None:
            return
        batch_size, seq_len, (x, y) = self.last
        assert x.shape == (batch_size, seq_len) == y.shape
        assert x.dtype == np.int64
        assert np.array_equal(y, x + 1), "y must be x shifted by one token"
        assert np.all(np.diff(x, axis=1) == 1), "a row must be one contiguous crop"

    @invariant()
    def rows_stay_inside_one_shard(self):
        if self.last is None:
            return
        _, _, (x, _) = self.last
        for row in x:
            lo, hi = int(row.min()), int(row.max()) + 1
            inside = any(a <= lo and hi <= b for a, b in self.ranges)
            assert inside, ("row crossed a shard boundary", (lo, hi), self.ranges)


def test_sampler_state_machine():
    SamplerMachine.TestCase().runTest()


def test_every_usable_shard_is_sampled():
    """Length-proportional pick: a sampler stuck on shard 0 would train on one fifth of the corpus."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = make_shards(tmp)
        view = Shards(out, cache=True)
        ranges = shard_ranges(out)
        gen = np.random.default_rng(7)
        seen = set()
        for _ in range(400):
            x, y = view.batch(2, 8, gen)
            assert np.array_equal(y, x + 1)
            for row in x:
                lo = int(row.min())
                for i, (a, b) in enumerate(ranges):
                    if a <= lo < b:
                        seen.add(i)
        assert len(seen) == len(ranges), (ranges, seen)


def test_a_shard_shorter_than_the_window_is_unusable():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        out = make_shards(tmp, sizes=(5,), tokens_per_shard=100)
        view = Shards(out, cache=True)
        with pytest.raises(ValueError, match=r"no shard longer than seq_len\+1"):
            view.batch(1, 20, np.random.default_rng(0))
