# PROOFS -- what is proved about the code, not measured

Every number in `docs/NUMBERS.md` comes from a run. A handful of the properties those runs depend on are
not sampling questions at all: they are statements about integer arithmetic, and they are either true for
all inputs or the archives are not decodable. This file lists them, states them, and gives the command
that re-checks them.

    python -m proofs.range_coder

The module prints one line per lemma and exits non-zero if any of them stops proving. `tests/test_range_coder_proofs.py`
runs it, so a lemma that quietly becomes false fails the test gate instead of rotting in prose.

## The arithmetic coder

`zoo/ac.py` and `native/coder.c` are the same 32-bit E1/E2/E3 coder with 16-bit probability resolution
(`TOTAL = 2^16`, `MIN_FREQ = 2`). Encoding a symbol with cumulative frequencies writes

$$
lo' = lo + \left\lfloor \frac{rng \cdot cum_{lo}}{total} \right\rfloor, \qquad
hi' = lo + \left\lfloor \frac{rng \cdot cum_{hi}}{total} \right\rfloor - 1,
\qquad rng = hi - lo + 1
$$

and then renormalises while the range sits in a half or a quarter of the code space.

**L1 -- a sub-interval never collapses.** If $rng \ge 2^{30}$, $total \le 2^{16}$ and
$cum_{hi} - cum_{lo} \ge 2$, then $hi' \ge lo'$.

The proof does not hand a symbolic divisor to the solver -- in SMT a division by a variable becomes an
uninterpreted function and a proof over one proves nothing. It is stated in the form the floor division's
consequences take: with $q = \lfloor u/total \rfloor$, $u \le (q+1)\,total - 1$ and $v - u \ge total$ give
$v \ge (q+1)\,total$, which is exactly $\lfloor v/total\rfloor \ge q + 1$.

**L1' -- the range always holds a legal total.** $rng \ge 2^{30} \wedge f \ge 2 \wedge total \le 2^{16}
\Rightarrow rng \cdot f \ge total$, the premise L1 needs.

**L2 -- renormalisation preserves the range floor, in 32-bit arithmetic.** For each of the three E1/E2/E3
cases, one step doubles the range exactly, wraparound included, so $rng \ge 2^{30}$ cannot be lost.

**L3a -- on exit the range is back above a quarter.** The exit condition is the negation of all three
guards, and either branch of the low end then forces $rng \ge 2^{30} + 2$. This is what makes the loop
terminate rather than spin.

**L3b -- at most 15 renormalisation iterations per symbol.** A symbol write leaves
$raw \ge \lfloor rng \cdot 2 / 2^{16} \rfloor - 1 = 2^{15} - 1$, and 16 doublings of that floor clear a
quarter, after which L3a says the loop has already stopped.

**R -- the round trip holds by exhaustion** over all 120 streams of length at most 4 drawn from a
three-symbol model, driven through the shipped `zoo.ac.Encoder` / `zoo.ac.Decoder`.

**R2 -- the bound is tight.** Coding 10,183 bytes of real text, the largest renormalisation run the
shipped encoder actually takes is **14**, against the proved bound of 15. A bound nobody approaches is a
bound that is not about the code.

## Integer accumulation

**I -- no integer GEMM can reach the int32 sign bit.** Codes are bounded by 127, so a dot product of
length $K \le 4096$ is at most $127^2 \cdot 4096 = 66{,}060{,}288 < 2^{31} - 1$. This covers the widest
shape either shipped kernel uses (the wgrad accumulation over $T = 4096$ positions).

## The same statements in Lean 4

`proofs/Arithmetic.lean` states the integer facts in a proof assistant whose kernel will not accept a hand
wave. It deliberately imports nothing but `Init` -- the checks are seconds and there is no dependency tree:

    lean proofs/Arithmetic.lean

| theorem | statement |
|---|---|
| `ternary_forms_agree` | for all integers $r$ and thresholds $t > 0$, `where(|r| < t, 0, sign r)` equals `(r >= t) - (r <= -t)` |
| `ternary_idempotent` | for $q \in \{-1,0,1\}$ and $0 < t \le 1$, the C form maps $q$ to itself |
| `int32_accumulate_safe` | $127^2 n \le 2^{31}-1$ for every length $n \le 4096$ |
| `coder_subinterval_nonempty` | a scaled width of at least one `total` makes the sub-interval at least one wide |
| `range_holds_a_frequency` | $2^{30} \cdot 2 \ge 2^{16}$, the constants as the code uses them |

The file is checked by `tests/test_proofs_lean.py`, which skips when `elan` is absent. The loader is a
black box: a deliberately wrong proof of the first theorem is rejected by the kernel (`rfl` fails), so a
green run means the statements were really proved rather than skipped.

A typeset version of the same three sections is `docs/tex/halfstep-math.tex`.

## The 2-bit packing the kernels read back

`proofs/packing.py` (`python -m proofs.packing`) proves the packing every integer kernel depends on:
`trainer/inttorch.py::pack_t` writes four codes as `c0 | c1<<2 | c2<<4 | c3<<6` with `c = code + 1 in {0,1,2}`,
and each CUDA kernel reads a field back as `(byte >> 2k) & 3`.

| lemma | statement | how |
|---|---|---|
| P1 | every field reads back the code written into it, for all 81 combinations | z3, BitVec 8 |
| P2 | no field can ever hold 3, so a read of 3 means memory is not what the packer wrote | z3, BitVec 8 |
| P3 | the packing scale `absmean + 1e-12` is strictly positive, so no code comes from a division by zero | z3, Float32 |
| P4 | P1 and P2 through the shipped `pack_t` rather than a model of it, 24 codes | numpy read-back |

P1 and P2 are the ones that matter: a wrong field is not an exception, it is a slightly wrong weight in
every matmul.

## What these proofs do not cover

- They say nothing about the **model**: that a ternary grid is a good quantiser, that the loss is small,
  or that a byte distribution is well predicted. Those are measurements, and they live in
  `docs/MEASURED.md`.
- They do not verify the C against the Python as programs. Each is proved against the same arithmetic
  independently, and the two are checked against each other by round-tripping the same streams; a
  transcription error that preserves the arithmetic would still be caught by the round trip, but a
  divergence in the *bit* pattern would not (and is documented: the two order-1 models produce equal
  lengths, not equal bits).
- L1/L1' are unbounded-integer statements, L2/L3a are 32-bit bit-vector statements. Where the two meet
  (`rng` at most $2^{32}$, `total` at most $2^{16}$) the bounds are stated explicitly in the hypotheses.
