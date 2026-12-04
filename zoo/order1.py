"""Adaptive order-1 byte coder: the floor the language model must not lose to.

Measured on the user's 100 kB random-digit file (docs/MEASURED.md, 2026-12-02 17:1x): the byte LM
codes it at 4.28 bits/byte while this 40-line counter reaches 3.37, i.e. the model is confidently
wrong on data outside its distribution. `byte_lm_archive --fallback` codes both and keeps the
smaller, so the artifact is never worse than a trivial adaptive model -- which is also the claim we
can publish without an asterisk.
"""

import numpy as np

from zoo.ac import Decoder, Encoder, pick, quantise

ALPHA = 256
START = ALPHA  # the context before the first byte


class Order1:
    """Per-context counts over one previous byte, with a 0.5 prior so no symbol is impossible."""

    def __init__(self):
        self.counts = np.full((ALPHA + 1, ALPHA), 0.5)

    def probs(self, ctx):
        row = self.counts[ctx]
        return row / row.sum()

    def learn(self, ctx, sym):
        self.counts[ctx, sym] += 1.0


def encode(data: bytes):
    """(archive bytes, bits used) for `data` under the adaptive order-1 model."""
    enc = Encoder()
    model = Order1()
    ctx = START
    for sym in data:
        cum, total = quantise(model.probs(ctx))
        enc.write(cum[sym], cum[sym + 1], total)
        model.learn(ctx, sym)
        ctx = sym
    return enc.finish()


def decode(data: bytes, nbits: int, n: int) -> bytes:
    dec = Decoder(data, nbits)
    model = Order1()
    out = bytearray()
    ctx = START
    for _ in range(n):
        cum, total = quantise(model.probs(ctx))
        sym = pick(cum, dec.target(total))
        dec.update(cum[sym], cum[sym + 1], total)
        out.append(sym)
        model.learn(ctx, sym)
        ctx = sym
    return bytes(out)
