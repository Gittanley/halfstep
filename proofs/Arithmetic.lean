/-
Arithmetic.lean -- the integer facts the shipped kernels rest on, checked by Lean 4's kernel.

The z3 module (`proofs/range_coder.py`) proves the same statements existentially over SMT; this file
states the two that the code actually leans on, in a proof assistant that will not accept a hand wave.
No mathlib: everything here is `omega` over `Int`, so the checks are seconds and the file does not depend
on a 5 GB dependency tree.

    lean proofs/Arithmetic.lean
-/

namespace Halfstep

/-! ### The ternary rule has two equal forms

`trainer/qat.py` and `bench/ternary_matvec.c` disagree only in spelling: Python writes
`where(|r| < t, 0, sign r)`, the C writes `(r >= t) - (r <= -t)`. On integers they are the same function,
which is why the C rewrite was allowed to land at 19 retired instructions against 71. -/
theorem ternary_forms_agree (r t : Int) (ht : 0 < t) :
    (if r.natAbs < t.natAbs then 0 else if 0 < r then 1 else if r < 0 then -1 else 0)
      = (if r ≥ t then 1 else 0) - (if r ≤ -t then 1 else 0) := by
  omega

/-- The same rule is idempotent on the codes it produces: re-quantising a code with a threshold no larger
than one unit returns the code, so a decoded weight survives a re-pack unchanged. -/
theorem ternary_idempotent (q : Int) (hq : -1 ≤ q ∧ q ≤ 1) (ht : 0 < t) (h1 : t ≤ 1) :
    (if q ≥ t then 1 else 0) - (if q ≤ -t then 1 else 0) = q := by
  omega

/-! ### A dot product of quantised codes cannot reach the int32 sign bit

Codes are bounded by 127, so the widest accumulation either shipped GEMM performs is 127² per term. At the
largest length in use (the wgrad accumulation over `T = 4096` positions) that stays far below 2³¹, which is
why `intgemm_dw_dev` can accumulate in int32 and reorder its lanes freely. -/
theorem int32_accumulate_safe (n : Int) (h1 : 1 ≤ n) (h2 : n ≤ 4096) :
    127 * 127 * n ≤ 2147483647 := by
  omega

/-! ### The coder's sub-interval cannot collapse

`rng ≥ 2³⁰`, `total ≤ 2¹⁶`, and a symbol frequency of at least 2, so the scaled width the symbol asks for
is at least `2¹⁵` and therefore at least one `total`. With `u = ⌊rng·cum_lo⌋` and `v = ⌊rng·cum_hi⌋` the
sub-interval is `⌊v/total⌋ - ⌊u/total⌋` wide, and `v ≥ u + total` makes that at least one. Only the last
step is linear, which is why it is the one stated here; the two products that establish `v ≥ u + total` are
proved over SMT in `proofs/range_coder.py`. -/

theorem coder_subinterval_nonempty (u v total : Nat) (htotal : 0 < total) (hv : u + total ≤ v) :
    u / total + 1 ≤ v / total := by
  have h1 : (u + total) / total = u / total + 1 := by
    simpa using Nat.add_mul_div_right u 1 htotal
  have h2 : (u + total) / total ≤ v / total := Nat.div_le_div_right hv
  omega

/-- The premise, at the constants the code uses: a 2-symbol-width of the smallest legal range already
exceeds the largest legal `total`. -/
theorem range_holds_a_frequency : 1073741824 * 2 ≥ 65536 := by
  decide

end Halfstep
