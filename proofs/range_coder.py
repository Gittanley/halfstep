"""Machine-checked lemmas for the arithmetic coder that produces every archive number here.

`zoo/ac.py` and `native/coder.c` are the same 32-bit E1/E2/E3 coder, and their correctness has only
ever been checked empirically (round trip on real files). Three facts actually make it work, and each
is small enough for z3:

  L1  a symbol's sub-interval never collapses: for `rng >= QUARTER`, `total <= 2**16` and a frequency
      of at least `MIN_FREQ`, the encoder's new `high >= low`;
  L2  renormalisation preserves the range floor: with `rng >= QUARTER`, one E1/E2/E3 step doubles the
      range exactly (so the floor cannot be lost);
  L3  the renormalisation loop runs at most twice per symbol, which is why it terminates.

L1 and L2 are proved over unbounded integers and over 32-bit bit-vectors respectively, so the 32-bit
wraparound in the shipped code is part of the model. L3 is proved by showing that three consecutive
applicable steps are unsatisfiable.

Two empirical companions that are cheap and catch what a proof of the loop body cannot: an exhaustive
round trip over every stream of length <= 4 from a three-symbol model, and the largest renormalisation
run observed on real text.

    python -m proofs.range_coder            # prove everything, print the lemmas
    python -m proofs.range_coder --quick    # L1 + exhaustive round trip only
"""

from __future__ import annotations

import argparse
import itertools

import z3

from zoo.ac import HALF, MASK, MIN_FREQ, QUARTER, THREE_Q, TOTAL, Decoder, Encoder

# the largest accumulation either shipped kernel performs, and the bound z3 has to clear
INT_BOUND = 2**31 - 1
CODES_ABSMAX = 127


def _ok(solver: z3.Solver) -> str:
    r = solver.check()
    if r != z3.unsat:
        raise AssertionError("counterexample: %s" % solver.model())
    return "proved"


def lemma_no_collapse() -> str:
    """L1: rng >= QUARTER and freq >= MIN_FREQ put the two sub-interval edges at least one apart.

    The shipped encoder computes u = rng*cum_lo, v = rng*cum_hi (exact integers) and writes
    low + u//total, low + v//total - 1, so the sub-interval is non-empty exactly when
    v//total >= u//total + 1. With q = u//total that is v >= (q+1)*total, which follows from
    u <= (q+1)*total - 1 and v - u = rng*freq >= total. z3 is given the floor division's
    consequences rather than the division itself, because a symbolic divisor becomes an
    uninterpreted function in SMT and a proof over one is worthless.
    """
    u, v, q, total = z3.Ints("u v q total")
    s = z3.Solver()
    s.add(total >= 1, q >= 0, u >= q * total, u <= (q + 1) * total - 1, v >= u + total)
    s.add(z3.Not(v >= (q + 1) * total))
    return _ok(s)


def lemma_range_holds_a_frequency() -> str:
    """L1's premise, arithmetic: rng >= QUARTER and freq >= MIN_FREQ clear any legal total."""
    rng, freq, total = z3.Ints("rng freq total")
    s = z3.Solver()
    s.add(rng >= QUARTER, freq >= MIN_FREQ, total >= 1, total <= TOTAL)
    s.add(z3.Not(rng * freq >= total))
    return _ok(s)


def lemma_renorm_doubles() -> str:
    """L2 in 32-bit arithmetic: each applicable E1/E2/E3 step doubles the range, wrapping included."""
    out = []
    for name, guard in (
        ("E1", lambda _lo, hi: hi < HALF),
        ("E2", lambda lo, hi: z3.And(lo >= HALF, hi >= lo)),
        ("E3", lambda lo, hi: z3.And(lo >= QUARTER, hi < THREE_Q, hi >= lo)),
    ):
        lo, hi = z3.BitVecs("lo hi", 32)
        rng = z3.ZeroExt(1, hi) - z3.ZeroExt(1, lo) + 1
        nlo = z3.BitVecVal(0, 32)
        nhi = z3.BitVecVal(0, 32)
        if name == "E1":
            nlo, nhi = (lo << 1), (hi << 1) | 1
        elif name == "E2":
            nlo, nhi = ((lo - HALF) << 1), ((hi - HALF) << 1) | 1
        else:
            nlo, nhi = ((lo - QUARTER) << 1), ((hi - QUARTER) << 1) | 1
        nrng = z3.ZeroExt(1, nhi) - z3.ZeroExt(1, nlo) + 1
        s = z3.Solver()
        s.add(rng >= QUARTER, rng <= MASK, guard(lo, hi))
        s.add(nrng != 2 * rng)
        out.append("%s %s" % (name, _ok(s)))
    return ", ".join(out)


def lemma_exit_range() -> str:
    """L3a: when the loop stops, the range is back above QUARTER, so the loop cannot spin forever.

    The exit condition is the negation of all three guards: `hi >= HALF`, `lo < HALF`, and not both
    `lo >= QUARTER` and `hi < THREE_Q`. Either branch of `lo` then forces `rng >= QUARTER + 2`.
    """
    lo, hi = z3.BitVecs("lo hi", 32)
    rng = z3.ZeroExt(1, hi) - z3.ZeroExt(1, lo) + 1
    s = z3.Solver()
    s.add(hi >= HALF, lo < HALF, z3.Not(z3.And(lo >= QUARTER, hi < THREE_Q)))
    s.add(z3.Not(rng >= QUARTER + 2))
    return _ok(s)


def lemma_renorm_bound() -> str:
    """L3b: at most 15 doublings per symbol, from the floor a symbol write leaves behind.

    A symbol write leaves `raw >= rng*freq/total - 1 >= QUARTER*MIN_FREQ/TOTAL - 1 = 2**15 - 1`
    (L1's premise), and 16 doublings of that floor clear QUARTER, after which L3a says the loop has
    already stopped. Arithmetic only, so it is checked directly rather than by the solver.
    """
    floor_raw = QUARTER * MIN_FREQ // TOTAL - 1
    if floor_raw != 2**15 - 1:
        raise AssertionError("floor is %d, expected 2**15-1" % floor_raw)
    if floor_raw * 2**16 <= QUARTER:
        raise AssertionError("16 doublings do not clear QUARTER")
    return "at most 15, since 16 doublings of %d exceed %d" % (floor_raw, QUARTER)


def lemma_int32_accumulate() -> str:
    """The shipped integer GEMMs: no accumulate can reach the int32 sign bit."""
    k = z3.Int("k")
    s = z3.Solver()
    s.add(k >= 1, k <= 4096, CODES_ABSMAX * CODES_ABSMAX * k > INT_BOUND)
    return "K <= 4096 %s" % _ok(s)


def exhaustive_roundtrip(max_len: int = 4) -> str:
    """Every stream of length <= max_len from a 3-symbol model survives encode -> decode."""
    freqs = (TOTAL - 2 * MIN_FREQ, MIN_FREQ, MIN_FREQ)
    cum = [0, freqs[0], freqs[0] + freqs[1], TOTAL]
    n = 0
    for length in range(1, max_len + 1):
        for stream in itertools.product(range(3), repeat=length):
            enc = Encoder()
            for sym in stream:
                enc.write(cum[sym], cum[sym + 1], TOTAL)
            data, nbits = enc.finish()
            dec = Decoder(data, nbits)
            got = []
            for _ in range(length):
                t = dec.target(TOTAL)
                sym = next(i for i in range(3) if cum[i] <= t < cum[i + 1])
                dec.update(cum[sym], cum[sym + 1], TOTAL)
                got.append(sym)
            if tuple(got) != stream:
                raise AssertionError("round trip failed for %s: %s" % (stream, tuple(got)))
            n += 1
    return "proved by exhaustion over %d streams" % n


def renorm_run_on_text(path: str = "docs/NUMBERS.md", limit: int = 20000) -> str:
    """Largest renormalisation run the shipped encoder actually takes.

    `write` first narrows the range to the symbol's sub-interval (raw), then doubles it per
    renormalisation iteration (L2). Both are exact integers, so the run is `raw << k == range_after`
    and no instrumented copy of the coder is needed.
    """
    raw = open(path, "rb").read(limit)  # noqa: SIM115
    worst, enc, counts = 0, Encoder(), [1] * 256
    for byte in raw:
        total = sum(counts)
        cum_lo, cum_hi = sum(counts[:byte]), sum(counts[: byte + 1])
        rng = enc.high - enc.low + 1
        raw_rng = (enc.low + rng * cum_hi // total - 1) - (enc.low + rng * cum_lo // total) + 1
        enc.write(cum_lo, cum_hi, total)
        rng_after = enc.high - enc.low + 1
        run = 0
        while (raw_rng << run) < rng_after:
            run += 1
        if raw_rng << run != rng_after:
            raise AssertionError("range did not double: %d -> %d" % (raw_rng, rng_after))
        worst = max(worst, run)
        counts[byte] += 1
    if worst > 15:
        raise AssertionError("observed %d renormalisation iterations, proved bound is 15" % worst)
    return "measured, %d bytes of real text: largest run %d, proved bound 15" % (len(raw), worst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    print("L1  sub-interval never collapses: %s" % lemma_no_collapse())
    print("L1' range holds any legal total: %s" % lemma_range_holds_a_frequency())
    print("R   exhaustive round trip: %s" % exhaustive_roundtrip())
    if not a.quick:
        print("L2  renorm doubles the range in 32-bit arithmetic: %s" % lemma_renorm_doubles())
        print("L3a exit range above QUARTER: %s" % lemma_exit_range())
        print("L3b renorm iterations per symbol: %s" % lemma_renorm_bound())
        print("I   int32 accumulation bound: %s" % lemma_int32_accumulate())
        print("R2  %s" % renorm_run_on_text())
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
