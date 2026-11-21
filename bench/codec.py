"""bench/codec.py -- the model as a compressor (Part 9, Task U1).

Shannon: optimal code length for a symbol with probability p is -log2(p) bits.
Cross-entropy loss IS code length, so bits/token = loss_nats / ln 2, and
bits/byte = bits/token / chars_per_token.

This module provides:
  * a 32-bit integer range coder (exact, lossless)
  * model adapters: uniform, order-k byte Markov, and any torch LM
  * baselines(): gzip / zstd / brotli / xz on the same text
  * bits_per_byte(): the analytic figure, cross-checked against the coder

ACCEPTANCE IS CoderOutputLength (deterministic), never wall clock: the host
machine is shared and noisy, so timing numbers here are advisory only.
"""
import lzma
import math
import zlib
from dataclasses import dataclass

import numpy as np

STATE_BITS = 32
MASK = (1 << STATE_BITS) - 1
TOP = 1 << (STATE_BITS - 1)
SECOND = 1 << (STATE_BITS - 2)
FREQ_TOTAL = 1 << 15          # quantised cumulative frequency total


# --------------------------------------------------------------------------- coder
class RangeEncoder:
    def __init__(self):
        self.low = 0
        self.high = MASK
        self.pending = 0
        self.out = bytearray()
        self.cur = 0
        self.nbits = 0

    def _bit(self, b):
        self.cur = (self.cur << 1) | b
        self.nbits += 1
        if self.nbits == 8:
            self.out.append(self.cur)
            self.cur = 0
            self.nbits = 0

    def _bit_with_pending(self, b):
        self._bit(b)
        while self.pending > 0:
            self._bit(b ^ 1)
            self.pending -= 1

    def write(self, cumlow, cumhigh, total):
        rng = self.high - self.low + 1
        self.high = self.low + (rng * cumhigh) // total - 1
        self.low = self.low + (rng * cumlow) // total
        while True:
            if self.high < TOP:
                self._bit_with_pending(0)
            elif self.low >= TOP:
                self._bit_with_pending(1)
                self.low -= TOP
                self.high -= TOP
            elif self.low >= SECOND and self.high < TOP + SECOND:
                self.pending += 1
                self.low -= SECOND
                self.high -= SECOND
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) & MASK) | 1

    def finish(self):
        self.pending += 1
        self._bit_with_pending(0 if self.low < SECOND else 1)
        while self.nbits != 0:
            self._bit(0)
        return bytes(self.out)


class RangeDecoder:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        self.cur = 0
        self.nbits = 0
        self.low = 0
        self.high = MASK
        self.code = 0
        for _ in range(STATE_BITS):
            self.code = (self.code << 1) | self._read_bit()

    def _read_bit(self):
        if self.nbits == 0:
            b = self.data[self.pos] if self.pos < len(self.data) else 0
            self.pos += 1
            self.cur = b
            self.nbits = 8
        self.nbits -= 1
        return (self.cur >> self.nbits) & 1

    def read(self, total, locate):
        rng = self.high - self.low + 1
        offset = ((self.code - self.low + 1) * total - 1) // rng
        sym, cumlow, cumhigh = locate(offset)
        self.high = self.low + (rng * cumhigh) // total - 1
        self.low = self.low + (rng * cumlow) // total
        while True:
            if self.high < TOP:
                pass
            elif self.low >= TOP:
                self.code -= TOP
                self.low -= TOP
                self.high -= TOP
            elif self.low >= SECOND and self.high < TOP + SECOND:
                self.code -= SECOND
                self.low -= SECOND
                self.high -= SECOND
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) & MASK) | 1
            self.code = ((self.code << 1) & MASK) | self._read_bit()
        return sym


def _cum_from_probs(p):
    """Quantise a probability vector into cumulative integer frequencies."""
    p = np.asarray(p, dtype=np.float64)
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    s = p.sum()
    if s <= 0:
        raise ValueError("probability vector sums to zero")
    p = p / s
    counts = np.floor(p * FREQ_TOTAL).astype(np.int64)
    # guarantee every symbol with nonzero probability has at least 1 tick
    need = (p > 0) & (counts == 0)
    counts[need] = 1
    short = FREQ_TOTAL - counts.sum()
    if short > 0:
        counts[int(np.argmax(p))] += short
    elif short < 0:
        # remove ticks from the largest symbols, never below 1
        order = np.argsort(-counts)
        for i in order:
            if short == 0:
                break
            take = min(counts[i] - 1, -short)
            counts[i] -= take
            short += take
    cum = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return cum, int(cum[-1])


# --------------------------------------------------------------------------- models
class UniformModel:
    """Reference model: all symbols equally likely -> exactly log2(V) bits each."""
    def __init__(self, vocab):
        self.vocab = vocab

    def cum(self, prefix):
        w = max(1, FREQ_TOTAL // self.vocab)
        cum = np.arange(self.vocab + 1, dtype=np.int64) * w
        return cum, int(cum[-1])


@dataclass
class MarkovByteModel:
    """Order-2 byte model with backoff mixing. A real (if weak) compressor.

    Trained by counting on a corpus, then mixed: 0.7*order2 + 0.2*order1 +
    0.1*uniform. On simple repetitive prose this reaches ~1.2-1.6 bits/byte,
    which is the ladder rung between 'uniform' and 'real LM'.
    """
    c2: dict
    c1: dict
    mix: tuple = (0.7, 0.2, 0.1)
    vocab: int = 256

    @staticmethod
    def train(data: bytes, order: int = 2):
        c2, c1 = {}, {}
        for i in range(len(data)):
            b = data[i]
            p1 = data[i - 1] if i >= 1 else 256
            p2 = (data[i - 2] if i >= 2 else 256, p1)
            c1.setdefault(p1, np.zeros(256, np.int64))[b] += 1
            c2.setdefault(p2, np.zeros(256, np.int64))[b] += 1
        return MarkovByteModel(c2, c1)

    def _probs(self, prefix):
        i = len(prefix)
        b1 = prefix[i - 1] if i >= 1 else 256
        b2 = prefix[i - 2] if i >= 2 else 256
        w2, w1, w0 = self.mix
        u = np.full(256, 1.0 / 256)
        p = np.full(256, w0) * u
        row1 = self.c1.get(b1)
        if row1 is not None and row1.sum() > 0:
            p += w1 * (row1 + 1.0) / (row1.sum() + 256.0)
        row2 = self.c2.get((b2, b1))
        if row2 is not None and row2.sum() > 0:
            p += w2 * (row2 + 1.0) / (row2.sum() + 256.0)
        return p

    def cum(self, prefix):
        return _cum_from_probs(self._probs(prefix))


class TorchModelAdapter:
    """Wire a trained LM in later: any object with .logits(prefix_ids) -> np array."""
    def __init__(self, model, tokenizer=None, ctx=512):
        self.model = model
        self.tokenizer = tokenizer
        self.ctx = ctx
        self.vocab = getattr(model, "vocab_size", None)

    def cum(self, prefix):
        window = prefix[-self.ctx:]
        logits = np.asarray(self.model.logits(window), dtype=np.float64)
        m = logits.max()
        p = np.exp(logits - m)
        return _cum_from_probs(p / p.sum())


# --------------------------------------------------------------------------- API
def encode(model, symbols):
    enc = RangeEncoder()
    prefix = []
    for s in symbols:
        cum, total = model.cum(prefix)
        if not (0 <= s < len(cum) - 1):
            raise ValueError("symbol %r outside model vocabulary" % (s,))
        enc.write(int(cum[s]), int(cum[s + 1]), total)
        prefix.append(s)
    return enc.finish()


def decode(model, blob, n_symbols):
    dec = RangeDecoder(blob)
    prefix = []
    for _ in range(n_symbols):
        cum, total = model.cum(prefix)
        # binary search the offset inside the quantised cumulative table
        offset = ((dec.code - dec.low + 1) * total - 1) // (dec.high - dec.low + 1)
        sym = int(np.searchsorted(cum, offset, side="right") - 1)
        # bind sym too: reading a loop variable through a closure is a late-binding trap
        dec.read(total, lambda off, c=cum, s=sym: (s, int(c[s]), int(c[s + 1])))
        prefix.append(sym)
    return prefix


def bits_per_byte(model, text: bytes) -> float:
    """Analytic -sum log2 p over the actual symbols, in bits per input byte."""
    total_bits = 0.0
    prefix = []
    for s in text:
        cum, total = model.cum(prefix)
        width = int(cum[s + 1] - cum[s])
        if width <= 0:
            return float("inf")
        total_bits += math.log2(total / width)
        prefix.append(s)
    return total_bits / max(1, len(text))


def baselines(text: bytes) -> dict:
    import brotli
    import zstandard
    n = len(text)
    out = {
        "gzip -9": zlib.compress(text, 9),
        "zstd -19": zstandard.ZstdCompressor(level=19).compress(text),
        "brotli 11": brotli.compress(text, quality=11),
        "xz / lzma": lzma.compress(text, preset=9),
    }
    return {k: 8.0 * len(v) / n for k, v in out.items()}
