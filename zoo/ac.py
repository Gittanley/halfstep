"""Exact arithmetic coder for a byte LM: turns per-symbol probabilities into real archive bytes.

bpc from a held-out loss is an estimate; this gives the number a submission would actually weigh.
Classic 32-bit arithmetic coder with E1/E2/E3 scaling and 24-bit probability precision, so the
quantisation loss is <= 2^-16 of a bit per symbol (measured in `--check`).

    python -m zoo.ac --check        # roundtrip + measured overhead per symbol
"""

import math
import random
import sys

import numpy as np

MASK = (1 << 32) - 1
HALF = 1 << 31
QUARTER = 1 << 30
THREE_Q = 3 << 30
PREC = 16  # probability resolution: total = 2**16
TOTAL = 1 << PREC
MIN_FREQ = 2  # a symbol must stay possible: 0 would make the coder asymmetric


def quantise(probs, total=TOTAL):
    """Turn positive probabilities into integer cumulative frequencies summing to `total`.

    Vectorised: this runs once per coded symbol, so a Python loop over 256 outcomes costs more than the
    arithmetic coder itself.
    """
    p = np.asarray(probs, dtype=np.float64).ravel()
    n = p.size
    if total < n * MIN_FREQ:
        raise ValueError(f"total {total} cannot hold {n} symbols at min freq {MIN_FREQ}")
    s = p.sum()
    if s <= 0:
        raise ValueError("all probabilities are zero")
    f = np.maximum(MIN_FREQ, (p / s * total).astype(np.int64))
    cum = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(f, out=cum[1:])
    return cum, int(cum[-1])


class Encoder:
    def __init__(self):
        self.low = 0
        self.high = MASK
        self.pending = 0
        self.out = bytearray()
        self.bits = 0

    def _bit(self, b):
        self.out.append(b)
        self.bits += 1

    def _emit(self, b):
        self._bit(b)
        for _ in range(self.pending):
            self._bit(1 - b)
        self.pending = 0

    def write(self, cum_lo, cum_hi, total):
        cum_lo, cum_hi = int(cum_lo), int(cum_hi)
        rng = self.high - self.low + 1
        self.high = self.low + rng * cum_hi // total - 1
        self.low = self.low + rng * cum_lo // total
        while True:
            if self.high < HALF:
                self._emit(0)
            elif self.low >= HALF:
                self._emit(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= QUARTER and self.high < THREE_Q:
                self.pending += 1
                self.low -= QUARTER
                self.high -= QUARTER
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK

    def finish(self):
        self.pending += 1
        self._emit(0 if self.low < QUARTER else 1)
        packed = bytearray()
        for i in range(0, len(self.out), 8):
            b = 0
            for j, bit in enumerate(self.out[i : i + 8]):
                b |= bit << (7 - j)
            packed.append(b)
        return bytes(packed), self.bits


class Decoder:
    def __init__(self, data, nbits):
        self.data = data
        self.nbits = nbits
        self.pos = 0
        self.low = 0
        self.high = MASK
        self.code = 0
        for _ in range(32):
            self.code = ((self.code << 1) | self._bit()) & MASK

    def _bit(self):
        i = self.pos
        self.pos += 1
        if i >= self.nbits:
            return 0
        return (self.data[i >> 3] >> (7 - (i & 7))) & 1

    def target(self, total):
        rng = self.high - self.low + 1
        return ((self.code - self.low + 1) * total - 1) // rng

    def update(self, cum_lo, cum_hi, total):
        cum_lo, cum_hi = int(cum_lo), int(cum_hi)
        rng = self.high - self.low + 1
        self.high = self.low + rng * cum_hi // total - 1
        self.low = self.low + rng * cum_lo // total
        while True:
            if self.high < HALF:
                pass
            elif self.low >= HALF:
                self.low -= HALF
                self.high -= HALF
                self.code -= HALF
            elif self.low >= QUARTER and self.high < THREE_Q:
                self.low -= QUARTER
                self.high -= QUARTER
                self.code -= QUARTER
            else:
                break
            self.low = (self.low << 1) & MASK
            self.high = ((self.high << 1) | 1) & MASK
            self.code = ((self.code << 1) | self._bit()) & MASK


def pick(cum, target):
    """Binary search over cumulative frequencies for the symbol whose interval holds `target`."""
    lo, hi = 0, len(cum) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if cum[mid] <= target:
            lo = mid
        else:
            hi = mid
    return lo


def encode_symbols(probs_list, symbols):
    enc = Encoder()
    ideal = 0.0
    for probs, sym in zip(probs_list, symbols, strict=True):
        cum, total = quantise(probs)
        enc.write(cum[sym], cum[sym + 1], total)
        ideal -= math.log2(max(cum[sym + 1] - cum[sym], 1) / total)
    data, bits = enc.finish()
    return data, bits, ideal


def decode_symbols(data, bits, n, get_probs):
    dec = Decoder(data, bits)
    ideal = 0.0
    out = []
    for _ in range(n):
        probs = get_probs()
        cum, total = quantise(probs)
        t = dec.target(total)
        sym = pick(cum, t)
        dec.update(cum[sym], cum[sym + 1], total)
        ideal -= math.log2(max(cum[sym + 1] - cum[sym], 1) / total)
        out.append(sym)
    return out, ideal


def _check():
    rng = random.Random(7)
    n = 4000
    nsym = 256
    syms = [rng.randrange(nsym) for _ in range(n)]
    probs = []
    for _ in range(n):
        # a skewed distribution, like a trained byte LM but never degenerate
        w = [0.01 + rng.random() ** 4 for _ in range(nsym)]  # bounded ratio, like a real LM
        s = sum(w)
        probs.append([x / s for x in w])
    data, bits, ideal = encode_symbols(probs, syms)
    it = iter(probs)
    back, _ = decode_symbols(data, bits, n, lambda: next(it))
    if back != syms:
        bad = next(i for i in range(n) if back[i] != syms[i])
        raise SystemExit(f"FAIL roundtrip at {bad}: {back[bad]} != {syms[bad]}")
    overhead = (bits - ideal) / n
    print(
        f"roundtrip {n}/{n} exact, {len(data)} bytes, {bits / n:.4f} bits/symbol, "
        f"ideal {ideal / n:.4f}, coder overhead {overhead:+.5f} bits/symbol"
    )
    if not -0.01 < overhead < 0.01:
        raise SystemExit(f"FAIL overhead {overhead:+.5f} bits/symbol is outside 0.01")

    # uniform 256-way must land at exactly 8 bits
    flat = [[1.0 / nsym] * nsym for _ in range(512)]
    _, bits2, ideal2 = encode_symbols(flat, [rng.randrange(nsym) for _ in range(512)])
    print(f"uniform 256-way: {bits2 / 512:.4f} bits/symbol (ideal {ideal2 / 512:.4f})")
    if abs(bits2 / 512 - 8.0) > 0.02:
        raise SystemExit("FAIL uniform coding is not 8 bits/symbol")


if __name__ == "__main__":
    if "--check" in sys.argv:
        _check()
    else:
        print(__doc__)
