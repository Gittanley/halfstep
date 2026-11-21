# BitNet-Style Integer Training on a 4 GB Edge GPU — Implementation Plan (v2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Supersedes** `2026-11-19-tinystories-edge-training.md` (v1, float-first) for the model core. v1 remains correct for the data pipeline, meter, soak and copy-schedule tasks and those are carried over by reference rather than re-specified.

**Goal:** Train a 30-100M parameter language model on TinyStories where **every multiply in the forward and backward pass is an integer multiply-add**, using ternary (2-bit) weights and int8 activations through `__dp4a`, with the float pipe used only where it is provably free. Then apply compression to the remaining float-precision state (optimizer, master weights) only where it buys measured time.

**Architecture:** BitNet b1.58 with 8-bit activations. Matmul is `int8 × int8 -> int32` via `__dp4a` (4 MACs per instruction, 9.66 T-MAC/s measured ceiling, and 9.6 T-MAC/s reproduced with 2-bit packed ternary weights — unpacking through a shared-memory LUT is free because LDS issues on a different port than the INT pipe). LayerNorm and softmax stay in fp16 on the float pipe, which is idle during the GEMMs, so they cost nothing measurable. Backward splits naturally: `dgrad = Wᵀ·dy` stays integer (W is ternary), `wgrad = xᵀ·dy` uses fp16 on the float pipe — a real hybrid, not a synthetic one.

**Tech Stack:** CUDA 13.4 / nvcc, C++17, PyTorch 2.14.1+cu130 (Python 3.14) as the host framework with hand-written CUDA kernels for ternary GEMM and quantization, pytest, MSVC extension build on Windows.

**Spec:** this document, Part 0.

## Global Constraints

- Hardware: GTX 1650 SUPER, cc 7.5, 20 SMs, **no tensor cores (TU116)**, measured stock clock ~1877 MHz.
- **All measured, none assumed.** Integer rates from `ints_tier1/3/4.cu`, ternary rates from `probe_ternary.cu` (2026-11-19), float rates from `flops_tier1/3.cu`.
- Measured ceilings this plan is built on:

  | engine | rate | instruction | note |
  |---|---:|---|---|
  | int32 IMAD | 2.40 T-MAC/s | 1 MAC | baseline integer |
  | **int8 `__dp4a`** | **9.66 T-MAC/s** | 4 MAC | the plan's engine |
  | int8 dp4a, 2-bit packed ternary weights | **9.52-9.60 T-MAC/s** | 4 MAC + 1 LDS | 99% of dp4a — unpack is free |
  | packed fp16 `__hfma2` | 9.45 TFLOP/s | 2 FMA | float pipe |
  | dp4a + hfma2 **fused in one kernel** | 12.19 T-ops/s | — | both pipes drop to 6.09 |
  | dp4a + hfma2 **as two concurrent kernels** | 18.6 T-ops/s | — | measured in `ints_tier4.cu`; needs co-residency |
  | fp32 training via torch | 1.88 TFLOP/s | — | the baseline to beat |
  | VRAM / PCIe / RAM | 151 GB/s / 11.2 GB/s / 15.8 GB (5.5 free) | — | |

- **Instruction budget law.** dp4a issues 1 instruction per 4 MACs and is the bottleneck at 9.66 T-MAC/s. Any per-MAC overhead must ride a *different port* (LDS, FP, or the spare issue slots), or it costs throughput linearly. Measured proof: 1 LUT unpack per dp4a still hits 9.60 (different port); 1 unpack per 8 dp4a hits 9.52-9.62 (the reuse variant is not actually better, which is why the kernel does not need to contort for it).
- **No fp32 GEMM anywhere in the model.** LayerNorm/softmax/embedding/optimizer may use float; the matmuls may not. Enforced by a runtime counter test (Task I7), not by discipline.
- Windows/WDDM: throughput claims come from runs ≥ 8 ms; verification output required for every benchmark, in the style of `ints_tier*.cu`.
- Never trust a build: check `nvcc`'s real exit code before running an exe (this repo has been bitten twice by stale binaries).

### Measurement protocol on a shared, noisy host

This machine is shared, so wall-clock numbers move between runs. Therefore:

- **Gate on deterministic quantities wherever one exists** — coder output length, bits/byte, parameter counts, bit-exact integer results, SASS instruction presence. These cannot be faked by a busy box.
- **Never gate on a single timing sample.** Any throughput assertion uses the **median of >= 5 runs**, each with >= 8 ms of GPU work, and reports min/median/max so the spread is visible.
- **Re-run throughput gates when the box is quiet**; treat a marginal failure during noise as "inconclusive", not "failed". Tasks I3, I8 and S4 are the timing-sensitive ones and should be scheduled accordingly.
- **Prefer relative A/B in one process** (paired, same launch) over absolute rates, because noise affects both arms together.

## Review Focus

Failure modes a reasonable person would not expect here, most likely first:

1. **A ternary GEMM that is secretly fp16.** "Integer end to end" degrades silently — one `F.linear` left in the attention path or an autocast context re-enabled puts a 1.9 TFLOP/s cuBLAS call back in a 9.6 T-MAC/s graph, and nothing crashes. Pinned by Task I7's issue counter.
2. **2-bit packing that overflows the accumulator or the scale.** int8 activation absmax quantization with a per-tensor scale overflows on outlier tokens (TinyStories has long rare words); int32 accumulation overflows if per-token scales are folded in at the wrong point. Pinned by Task I2's overflow tests.
3. **The LUT unpack quietly becoming a hot global load** instead of a shared/broadcast load, halving throughput. Pinned by Task I1's instruction-mix assertion and Task I3's ≥ 60% gate.
4. **Straight-through estimation that works at 1M steps but not at 10k.** Ternary QAT needs the latent fp32 weights to survive; a learning rate or gradient-scaling choice that kills the latent weights looks like "ternary models don't learn at small scale". Pinned by Task I5's latent-weight health check.
5. **Hybrid measured as a fused kernel when the design wanted co-residency**, i.e. claiming 18.6 while the implementation can only reach 12.2. Pinned by Task I8 testing both schedules explicitly.

---

# Part 0 — Why integer wins on this specific card

The same instruction slot does `1 mac` (int32 IMAD), `2 FMA` (hfma2) or `4 MACs` (dp4a). So on this card:

| engine | MAC rate | vs int32 | vs fp32 FMA (2.4 T-MAC/s) |
|---|---:|---:|---:|
| int32 IMAD | 2.40 T-MAC/s | 1.0x | 1.0x |
| packed fp16 hfma2 | 4.72 T-MAC/s | 2.0x | 2.0x |
| **int8 dp4a** | **9.66 T-MAC/s** | **4.0x** | **4.0x** |
| dp4a + hfma2 fused | 6.09 + 6.09 = 12.19 T-ops/s | — | 2.5x combined |
| dp4a + hfma2 co-resident kernels | 18.6 T-ops/s | — | 3.9x combined |

Two consequences drive every task below:

1. **Integer is the fastest single engine available** — 4x int32, 2x packed fp16, 5x the 1.88 TFLOP/s torch actually delivers. That justifies the work.
2. **The hybrid's real ceiling is 12.2 T-ops/s in a fused kernel, 18.6 with co-resident kernels.** Chasing 18.6 everywhere is not free: it needs two kernels whose occupancy is capped so both fit on the same 20 SMs. The plan therefore uses the float pipe for the ops that are *structurally* float (LayerNorm, softmax, wgrad) and measures whether co-residency is worth it (Task I8) instead of assuming it.

Size calibration at these rates, `MACs = 3·N·D`:

| model | tokens | MACs | wall clock @ 9.66 T-MAC/s | vs torch fp32 (1.88 TFLOP/s) |
|---|---:|---:|---:|---:|
| 29M | 1 B | 8.7e16 | **2.5 h** | 25.7 h (10.3x) |
| 29M | 2 B | 1.7e17 | 5.0 h | 51 h |
| 60M | 2 B | 3.6e17 | 10.4 h | 106 h |
| 1B | 20 B | 6.0e19 | 1726 h (72 d) | — **rejected** |

The last row is why 1B is out: at *any* efficiency this card's integer peak needs 72 days for a Chinchilla-optimal 1B, and TinyStories cannot feed a 1B model anyway (it overfits long before it sees enough tokens). The plan targets 30M as the reference configuration and keeps 60-100M as scale-up options.

---

# Part 1 — Reference model and numerics

Locked configuration for the reference run (`cfg` in `trainer/config.py`):

```
vocab 8192, ctx 512, d_model 512, n_layer 8, n_head 8, ffn_hidden 2048
  (= 29.4M params: 4.19M tied embedding + 8 x 3.15M per layer)
weights: ternary {-1,0,+1}, 2-bit packed, per-channel scale (fp16)
activations: int8, per-token absmax scale (fp32), zero-point free
accumulate: int32
norm/softmax/embedding: fp16 on the float pipe
optimizer: AdamW on fp32 latent weights, lr 3e-3 (ternary QAT needs a higher lr than fp32)
```

Numerics that must be pinned, because they are the whole model's correctness:

1. **Weight quantization (ternary).** `gamma = mean(|W|)` per output channel; `W_q = clamp(round(W/gamma), -1, 1)`; dequantized weight is `gamma * W_q`. The scale is applied **after** the int32 accumulation (`acc * gamma_x * gamma_w`), never before, so int32 range is preserved.
2. **Activation quantization (int8).** Per token, per layer: `s = absmax/127`, `x_q = clamp(round(x/s), -127, 127)`. Scale applied after accumulation.
3. **Accumulator overflow.** Worst case `K * 127 * 1` for ternary weights, so `K <= 2^31/127 = 16.9M` — safe for any layer here, but the kernel asserts `K <= 16384` and falls back to two-pass accumulation above that. Tested, not assumed.
4. **Gradient path.** `dgrad = Wᵀ_q · dy_q` in int32 then scaled (integer). `wgrad = x_qᵀ · dy_q` in fp16 on the float pipe, because wgrad must stay high precision for the latent weights to learn. This split is the hybrid, and it is where the float pipe earns its keep.
5. **Latent weight health.** After every 100 steps assert `latent.abs().mean() / latent.abs().mean_at_init()` is in `[0.1, 10]` and that the ternary flip rate is in `[1e-4, 5e-2]` — too low means the latent weights have stopped moving (dead ternary), too high means noise.

---

# Part 2 — Tasks

## Task I1: Ternary pack/unpack with a verified instruction mix

**Files:** Create `trainer/csrc/q1_58.cuh`, `tests/test_pack.py`

**Interfaces:**
- Produces: `pack_ternary(w: Tensor) -> (codes: uint8 packed 4-per-byte, gamma: Tensor fp16)`; `unpack_ternary(codes, gamma) -> Tensor`; `TERNARY_LUT_HOST[256] -> np.uint32` (byte -> four int8 lanes) that is **bit-identical** to the device-side `__constant__` table; `CODES_PER_BYTE = 4`.
- Consumes: nothing.

- [ ] **Step 1: Write the failing test** — `tests/test_pack.py::test_lut_matches_unpack` builds a tensor containing all 256 code bytes, unpacks on device, and compares to `unpack_ternary` in Python (exact equality, no tolerance, it is an integer path).
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_pack.py -v` → `ImportError`.
- [ ] **Step 3: Implement** the 2-bit codec `{-1 -> 0, 0 -> 1, +1 -> 2}` with code 3 rejected on decode (assert), plus the 256-entry LUT generated by the same Python function that generates the CUDA `__constant__` initializer so they cannot drift.
- [ ] **Step 4: Run the test** — PASS.
- [ ] **Step 5: Add the instruction-mix test** — `tests/test_pack.py::test_unpack_is_shared_memory` runs `cuobjdump -sass` over the compiled kernel and asserts the unpack loop contains `LDS` (or `LDSM`) and **no** `LDG` inside the inner loop. This is the guard on Review Focus 3.
- [ ] **Step 6: Commit** — `git commit -am "feat(q158): 2-bit ternary codec, host/device LUT parity"`

## Task I2: Quantization of weights and activations with overflow tests

**Files:** Create `trainer/quant.py`, `tests/test_quant.py`

**Interfaces:**
- Produces: `quantize_weights(w: Tensor) -> (codes, gamma_fp16)`; `quantize_acts(x: Tensor) -> (int8 Tensor, fp32 scale per token)`; `dequant(x_q, s) -> Tensor`; `assert_accum_safe(K: int) -> None` raising `ValueError` naming the `K > 16384` limit.
- Consumes: `pack_ternary` (Task I1).

- [ ] **Step 1: Write the failing tests** — `tests/test_quant.py`:
  `test_ternary_matches_reference_formula` (gamma = mean|W| per channel, clamp to {-1,0,+1}, exact);
  `test_act_absmax_overflow_clamped` (a token with one value `1e4` and the rest `1e-2` must clamp to ±127, not wrap — this is the numeric trap in Review Focus 2);
  `test_accum_safe_rejects_large_k` (`assert_accum_safe(20000)` raises with "16384" in the message);
  `test_dequant_error_bounded` (relative error of the ternary roundtrip ≤ 0.6 * gamma per element).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** all four, per-token (not per-tensor) activation scaling.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Commit** — `git commit -am "feat(quant): ternary weights + int8 per-token activations, overflow guarded"`

## Task I3: The dp4a ternary GEMM (forward), gated on the measured ceiling

**Files:** Create `trainer/csrc/gemm_dp4a.cu`, `trainer/csrc/gemm_bind.cpp`, `trainer/gemm_dp4a.py`, `tests/test_gemm_dp4a.py`

**Interfaces:**
- Produces: `dp4a_gemm(x_q: int8 Tensor (M,K), codes: uint8 (K/4,N), gamma_w, s_x, K, M, N) -> Tensor (M,N) fp32` registered as `torch.ops.flops_ops.dp4a_gemm`; internal `REUSE_M = 8` (weight tile reused over 8 output rows, per the instruction budget law); `assert K % 4 == 0`.
- Consumes: Tasks I1, I2.

- [ ] **Step 1: Write the failing test** — `tests/test_gemm_dp4a.py::test_matches_integer_reference` computes the reference by exact int arithmetic in numpy (`int8 @ int8 -> int32`) and asserts the kernel's int32 accumulator matches **bit-exactly** before scaling; then the scaled result matches within `1e-6` relative.
- [ ] **Step 2: Run it, expect failure** — `AttributeError: flops_ops`.
- [ ] **Step 3: Implement** — 128x128 block tile, 32x32 warp tile, ternary codes staged into shared memory as int8 via the LUT, `__dp4a` with 16 accumulators, `__launch_bounds__(256, 2)`, scales applied once in the epilogue.
- [ ] **Step 4: Run the test** — PASS (bit-exact integer path).
- [ ] **Step 5: Write and run the throughput gate** — `tests/test_gemm_dp4a.py::test_reaches_60_percent_of_ceiling` times `(4096, 384) × (384, 1536)` for ≥ 8 ms of work and asserts `>= 5.8 T-MAC/s` (60% of 9.66); prints the achieved number. Below the gate, the kernel is not adiabatically close enough to launch-overhead-free and Task I8's conclusions would be noise.
- [ ] **Step 6: Commit** — `git commit -am "feat(dp4a): ternary GEMM at X T-MAC/s (Y% of 9.66)"`

## Task I4: Integer backward (dgrad integer, wgrad fp16)

**Files:** Modify `trainer/csrc/gemm_dp4a.cu`; Create `trainer/csrc/gemm_wgrad.cu`, `tests/test_backward_int.py`

**Interfaces:**
- Produces: `dp4a_gemm_dgrad(dy_q, s_dy, codes, gamma_w) -> dx (fp16)` computing `Wᵀ·dy` with integer MACs; `h2_wgrad(x_q, s_x, dy_q, s_dy) -> dW (fp32)` on the float pipe; `class IntegerLinear(torch.autograd.Function)` wiring both.
- Consumes: Task I3.

- [ ] **Step 1: Write the failing test** — `tests/test_backward_int.py::test_gradcheck_against_fp32_reference` on `(64,128)x(128,32)` with ternary weights: `dgrad` matches `W_dequant.float().T @ dy` within `2e-2` relative, `wgrad` within `2e-2`.
- [ ] **Step 2: Run it, expect failure** — `NotImplementedError`.
- [ ] **Step 3: Implement** both, transposing via the code layout rather than re-packing at runtime (assert on shapes).
- [ ] **Step 4: Run the test** — PASS.
- [ ] **Step 5: Record the pipe split** — a test `test_wgrad_uses_float_pipe` asserts via SASS that `gemm_wgrad` contains `HFMA2` and **no** `DP4A`, and that `dp4a_gemm_dgrad` contains `DP4A` and no `HFMA2`. This is the hybrid claim made checkable.
- [ ] **Step 6: Commit** — `git commit -am "feat: integer dgrad + fp16 wgrad on the float pipe"`

## Task I5: QAT training loop with latent-weight health checks

**Files:** Create `trainer/train_int.py`, `tests/test_qat_health.py`

**Interfaces:**
- Produces: `train_int(cfg) -> dict` with `t_mac_s`, `loss`, `flip_rate`, `latent_ratio`, `peak_vram_gb`; `health_check(model, step) -> None` enforcing the Part 1 item-5 bounds; `IntegerBlock` (pre-LN, ternary QKV/proj/FFN, fp16 LN, int8 attention scores optional in Task I6).
- Consumes: Tasks I2-I4, plus v1's `iter_batches` (Task 0.1) and `Meter` (Task 0.3).

- [ ] **Step 1: Write the failing test** — `tests/test_qat_health.py::test_dead_ternary_detected` freezes the latent weights and asserts `health_check` raises on `flip_rate < 1e-4`.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the loop with fp32 latent weights, ternary forward, STE backward, and `health_check` every 100 steps.
- [ ] **Step 4: Run the health test, then a 300-step smoke run** — `pytest tests/test_qat_health.py -v` PASS; `python trainer/train_int.py --steps 300` with loss decreasing and `t_mac_s` reported.
- [ ] **Step 5: The parity gate** — run 2000 steps of the ternary model and of the fp16 baseline (v1 Task 0.2 model) on the same data order; record both loss curves in `docs/superpowers/plans/2026-11-19-int-parity.md`. Acceptance: ternary final loss within `0.05` of fp16 final loss **and** ≥ 3x faster. Predictive-parity at 2000 steps on TinyStories is noise, so the gate is on loss, not perplexity.
- [ ] **Step 6: Commit** — `git commit -am "feat(qat): ternary training loop, X T-MAC/s, loss within Y of fp16"`

## Task I6: Fully integer attention (optional rung, measured)

**Files:** Create `trainer/csrc/attn_int.cu`, `tests/test_attn_int.py`

**Interfaces:**
- Produces: `int_attention(q_q, k_q, s_q, s_k, scale_q31) -> Tensor` computing scores with dp4a and int32 accumulation, softmax in fixed point (`exp` via a 256-entry LUT, sum in int32, normalization by `imul` reciprocal); `cfg.attn = "fp16" | "int"`.
- Consumes: Task I4.

- [ ] **Step 1: Write the failing test** — `tests/test_attn_int.py::test_scores_match_fp16_within_quantization_error` (`1e-2` relative on scores; probabilities within `2e-2` total variation), `test_softmax_sums_to_one` (|sum − 1| < 1e-3).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the fixed-point softmax with int32 accumulate and an LUT `exp`.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Measure, do not assume** — paired A/B of `attn=fp16` vs `attn=int` over 500 steps: report step time and loss delta. Attention is a small fraction of FLOPs at ctx 512, so the expected outcome is "no measurable speedup, small loss risk"; if so, **record that and keep fp16**. The rung exists to have the answer, not to have the code.
- [ ] **Step 6: Commit** — `git commit -am "feat(attn): integer attention measured at X% time, Y loss delta"`

## Task I7: The end-to-end integer audit

**Files:** Create `trainer/audit.py`, `tests/test_audit.py`

**Interfaces:**
- Produces: `audit_graph(model, batch) -> dict` counting, per forward+backward, the number of `cublas`/`addmm`/`hfma2`-based GEMM calls and `dp4a` calls by reading a kernel-name histogram from `torch.profiler`; `assert_all_integer(histogram) -> None` raising with the offending kernel names.
- Consumes: Task I5's model.

- [ ] **Step 1: Write the failing test** — `tests/test_audit.py::test_flags_a_float_linear` inserts one `nn.Linear` into the model and asserts `assert_all_integer` raises naming the cuBLAS kernel (this is Review Focus 1's tripwire).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the profiler-based histogram and the allowlist (`dp4a_gemm`, `dp4a_gemm_dgrad`, `h2_wgrad`, `LayerNorm`, `softmax`, `embedding`, elementwise) with a documented exception list.
- [ ] **Step 4: Run the test, then audit the real model** — PASS; the real model's histogram shows zero cuBLAS GEMMs. Paste the histogram into the run report.
- [ ] **Step 5: Commit** — `git commit -am "feat(audit): no float GEMM in the model, enforced"`

## Task I8: Hybrid scheduling — fused vs co-resident, measured

**Files:** Create `trainer/csrc/hybrid_sched.cu`, `bench/hybrid.py`, `docs/superpowers/plans/2026-11-19-hybrid.md`

**Interfaces:**
- Produces: `sched_fused(...)` (one kernel, dp4a + hfma2 interleaved, the 12.19 T-ops/s path) and `sched_coresident(...)` (two kernels, `__launch_bounds__`-capped so two blocks co-reside per SM, priority streams, the 18.6 T-ops/s path); `bench_hybrid() -> dict` with both rates plus the achieved co-residency (blocks per SM).
- Consumes: Tasks I3, I4.

- [ ] **Step 1: Write the failing test** — `bench/test_hybrid.py::test_both_schedules_reported` asserts the returned dict has `fused_tops`, `coresident_tops`, `blocks_per_sm` and that both are within `[10, 20]` T-ops/s (a number outside that band means a schedule failed to saturate and must not be reported as a result).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** both schedules with the same work decomposition so the comparison is fair.
- [ ] **Step 4: Run the bench** — record both numbers and `blocks_per_sm`; the decision rule is fixed in advance: adopt co-residency only if it beats fused by ≥ 25% **and** the model's step time improves ≥ 10% in a paired A/B. Otherwise the model uses the fused path (12.19 T-ops/s) and the co-resident number is documented as the hardware's ceiling.
- [ ] **Step 5: Commit** — `git commit -am "bench: hybrid fused 12.2 vs co-resident X T-ops/s, decision Y"`

---

# Part 3 — What is left to compress

Ternary weights remove the biggest compression problem before it starts: the model's weights are **2 bits per parameter by construction**, so a 30M model is 7.5 MB of weights. At this scale nothing needs to fit, which changes Stage 1's honest purpose:

| state | size at 30M | compressible? | why bother |
|---|---:|---|---|
| weights | 7.5 MB (2-bit) | already done by the architecture | — |
| int8 activations | 0.4 GB at ctx 512 × batch 8 | checkpointing, not quantization (already 1 byte) | VRAM headroom for larger batch |
| fp32 latent weights (master) | 120 MB | yes, 4x with int8 master + fp32 refresh | matters only if scaling to 300M+ |
| AdamW m,v | 240 MB | int8 blockwise, 4x | same |
| gradients across PCIe | 120 MB/step in fp32 | int8 blockwise, 4x | only if offloading the optimizer |

So Part 3 is deliberately small, and the same discipline as v1 applies — paired A/B, loss-curve gate, no rung accepted on an unpaired number:

- **Task C1 (carry over v1 Task 1.7):** activation checkpointing. At 30M this is the only rung that matters, because it sets the achievable batch size, which sets whether the GEMMs are launch-bound.
- **Task C2 (carry over v1 Task 1.5):** int8 optimizer + offload. Gate: only adopt if `state_bytes()` reduction is needed to reach the target model size in Task S2; at 30M it is not, and the honest answer is "not yet".
- **Task C3 (new):** int8 master weights with periodic fp32 refresh (`refresh_every = 1000`) — test that 5000 steps do not drift more than `1e-3` in relative weight norm versus the fp32-master run. This is the rung that unlocks 300M+ on this card, so it gets built and measured even though 30M does not need it.

**Explicitly not built, with reasons:** entropy coding of ternary codes (at 2 bits per weight the remaining entropy is mostly noise; decompression costs the INT pipe that is already the bottleneck), unstructured sparsity (dp4a with zeros gains nothing; there is no sparse hardware here), fp8 (the float pipe is not the bottleneck and this card has no fp8 rate advantage).

---

# Part 4 — Scale plan

Reference target is **29M ternary** (`D 512, L 8, V 8192, tied`, = 29.4M), 1-2B tokens, 2.5-5.0 hours. The minimum viable quality tier is **8-10M** (paper: fluent below 10M). Steps:

- **Task S1:** train the reference model to 1B tokens (`python trainer/train_int.py --tokens 1e9 --ckpt-every 500`), logging every 100 steps to `runs/ref30m/`, with the integer audit (Task I7) run at the start and the parity gate (Task I5) rerun mid-training. Acceptance: loss curve shows no divergence, `flip_rate` stays in band, wall clock within 20% of the 2.6 h estimate.
- **Task S2:** one scale-up to 60M (10.4 h estimate) if and only if the reference run's `t_mac_s` is ≥ 7.7 (80% of ceiling). Otherwise fix the kernel first — scaling a 60%-efficient kernel is how 5 hours becomes 15.
- **Task S3:** the honest comparison table — 30M ternary (measured hours) vs 30M fp16 torch (26.6 h estimate, measured in v1 Task 0.2 for the smaller config) vs BitNet-paper-expected quality. This is the document that answers "was integer worth it", and it must contain measured wall clocks on both sides, not extrapolations.

**What "good enough" looks like for this project:** a 30M ternary TinyStories model that produces grammatical simple English, trained end-to-end with integer matmuls in a measured 2.6 hours, with every stage of the pipeline (data, quantization, GEMM, backward, audit, hybrid) covered by a test that fails if the property it claims stops holding. Quality per parameter is a research question; the plan's contract is the systems property.
---

# Part 5 — Getting 29M-class quality in fewer parameters

The question this part answers: *what is the cheapest way to match a 28-29M TinyStories model while using materially fewer parameters?* Every lever below is stated with its exact parameter arithmetic, and every claim is gated on a measurement in Task P4, because "same intelligence, fewer params" is otherwise an unfalsifiable claim.

**First, separate two different goals, because they have different answers:**

- **Fewer bits, same model** — ternary/int8 quantization. 29.4M params at 2 bits = **7.4 MB**. Part 2 already does this. Capacity is unchanged; only storage and bandwidth shrink.
- **Fewer parameters, same quality** — architecture and distillation. That is this part, and the honest achievable range is **1.5-2.5x fewer**, not 10x.

## Where the parameters actually are

At TinyStories scale a third of the model can be a lookup table, which is pure waste for a corpus with a ~1,500-word core vocabulary:

| configuration | embedding | transformer | **total** |
|---|---:|---:|---:|
| GPT-2 vocab 50257, D512, L8, tied | 25.73M | 25.18M | 50.90M |
| **V8192, D512, L8, tied** | **4.19M** | 25.18M | **29.36M** |
| V8192, D320, L10, tied | 2.62M | 12.29M | 14.91M |
| V8192, D512, L8, tied, **FFN shared** | 4.19M | 10.49M attn + 2.10M ffn | 14.68M |
| V8192, D384, L10, tied (distill target) | 3.15M | 17.69M | 20.84M |
| V8192, D512, L8, SwiGLU at 2/3 width | 4.19M | 25.18M -> 19.58M | 23.77M |

Two facts fall out and they are the whole answer:

1. **Vocabulary + weight tying alone is a 1.7x parameter reduction at identical depth** (50.9M -> 29.4M). Going from GPT-2's 50k BPE to an 8k vocabulary is not a compromise on TinyStories; the corpus repeats ~1,500 core words. This is already in the reference config.
2. **The FFN is 2/3 of the transformer**, so the FFN is where sharing/factorising pays. Sharing one FFN across all 8 layers is a further **2.0x** reduction (29.4M -> 14.7M) while keeping 8 distinct attention blocks.

## The levers, ranked by measured-cost-to-benefit

| # | lever | param effect | expected quality effect | cost here |
|---|---|---|---:|---|
| 1 | 8k vocab + tied embedding/head | -21.5M vs 50k vocab | ~0 | free (tokenizer choice) |
| 2 | **Distillation 29M -> 15-21M** | target size | smallest gap, most reliable | teacher 1.3 h + student 1-2 h |
| 3 | Share FFN across layers | -50% of FFN | small; ALBERT-style, works on narrow data | free |
| 4 | Deeper + narrower at same budget (D320 L10) | 0 (redistribution) | paper: depth helps consistency | free |
| 5 | SwiGLU at 2/3 width (same params as GELU-4x) | 0 (redistribution) | usually +small | free |
| 6 | GQA, 2 KV heads | -2.8M at D512 L8 | ~0 at this scale | kernel work |
| 7 | RMSNorm, no biases, RoPE instead of learned pos | -0.2M, and -S*D | ~0, often +stability | free |
| 8 | Train longer instead of bigger (same MACs) | 0 (reallocation) | often + | wall clock |
| 9 | Share attention Q/K/V across depth (not just FFN) | -0.59M/layer -> attn 4D²→2D² | small; K/V are the most cross-layer-similar tensors | free |
| 10 | **Looped depth** (one block applied N times) | /N on the shared block | moderate; universal-transformer result | 2x compute at same params |
| 11 | **Structured factorisation** (Monarch/butterfly, Kronecker, shared basis across layers) | 1.3-2x on FFN+attn | small at moderate rank | kernel work, still dp4a |
| 12 | **Corpus denoising + better objective** (GPT-4-only V2 subset, dedupe, multi-token prediction) | ~0 (MTP adds a head) | improves quality *per parameter* without changing count | free-ish |

Rows 9-11 plus **Q3 (SVD rank sweep)** and **Q5 (structured pruning)** are the parameter-count levers; Part 6's bit-width work is orthogonal and multiplies with them.

**Levers 2-5 combined are the credible path to ~15M params at 29M quality.** Beyond that the curve bends hard: at 7-9M you are in the paper's "fluent but loses plot consistency" band, and no amount of tying fixes it, because the loss is information-theoretic, not architectural.

What is *not* a parameter-count lever, despite looking like one: **mixture-of-experts**. It raises total parameters and lowers active parameters per token. That is capacity-per-FLOP, the opposite trade. Useful if FLOPs were the constraint; here the constraint is quality per parameter.

## Task P1: Parameter accounting as code, not prose

**Files:** Create `trainer/params.py`, `tests/test_params.py`

**Interfaces:**
- Produces: `count_params(V, D, L, ffn_ratio, tied, share_ffn, gqa_kv, swiglu) -> dict[str, int]` returning a breakdown keyed `embedding`, `attn_per_layer`, `ffn_per_layer`, `total`; `assert_budget(cfg, target: int, tol: float = 0.02) -> None` raising with the actual total.
- Consumes: nothing.

- [ ] **Step 1: Write the failing test** — `tests/test_params.py::test_reference_config_is_29_4m` asserts the reference config totals 29.4M ± 2% and that `embedding == 8192*512`.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the closed-form counter and have `train_int.py` print it at startup, so no run can claim a size that the arithmetic does not support (this session already produced a plan claiming 30M for a 17.3M config).
- [ ] **Step 4: Run the test and the startup print** — PASS; the printed breakdown matches Part 5's table.
- [ ] **Step 5: Commit** — `git commit -am "feat(params): closed-form param accounting, reference = 29.4M"`

## Task P2: Tied embeddings, no biases, RMSNorm, RoPE

**Files:** Modify `trainer/model.py`, `trainer/train_int.py`; Create `tests/test_tied.py`

**Interfaces:**
- Produces: `IntegerBlock(..., tie_embedding=True, norm="rms", pos="rope")`; `count_params` must be consulted at construction and asserted.
- Consumes: Task P1.

- [ ] **Step 1: Write the failing test** — `test_tied_embedding_shares_storage` (the output head and embedding are the same tensor object) and `test_rope_matches_learned_pos_in_loss` (200 fixed steps, loss within 0.02).
- [ ] **Step 2: Run them, expect failure** — `AttributeError`.
- [ ] **Step 3: Implement** all four (they are small) with the head reusing the embedding weight transposed.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Commit** — `git commit -am "feat(model): tied embeddings, RMSNorm, RoPE, no bias"`

## Task P3: FFN sharing and depth/width ablation harness

**Files:** Create `bench/ablate.py`, `tests/test_ablate.py`; Modify `trainer/model.py`

**Interfaces:**
- Produces: `AblationCfg` with `share_ffn: bool`, `D: int`, `L: int`, `ffn_ratio: float`; `run_ablation(cfgs: list[AblationCfg], tokens: int) -> list[dict]` returning `{params, total`_loss`, `valid_loss`, `wall_clock_h, t_mac_s}` per config, writing `runs/ablate.jsonl`; deterministic data order across configs (same seed, same token stream).
- Consumes: Tasks P1, P2, I5.

- [ ] **Step 1: Write the failing test** — `tests/test_ablate.py::test_ablation_is_reproducible` runs two configs for 20 steps twice and asserts identical losses; `test_all_configs_share_data_order` asserts the first batch hash is equal across configs.
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** sharing one FFN across layers (`self.ffn` outside the block list) and the harness.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Commit** — `git commit -am "feat(ablate): shared-FFN + depth/width sweep harness"`

## Task P4: The comparison itself — does 15M match 29M?

**Files:** Create `docs/superpowers/plans/2026-11-19-param-efficiency.md`, `bench/eval_quality.py`, `tests/test_eval.py`

**Interfaces:**
- Produces: `heldout_loss(model, tokens_file) -> float`; `consistency_score(model, prompts, samples=10) -> dict` measuring the three things the paper grades — grammar (fraction of samples with no agreement/article error, via a small hand-written rule set applied to 20 samples), consistency (does the protagonist's name persist across the story), diversity (distinct-4-gram ratio); `EFFICIENCY_TARGETS = {"29M": 0.0, "15M": 0.03, "9M": 0.08}` as the pre-registered acceptance thresholds in held-out loss.
- Consumes: Task P3.

- [ ] **Step 1: Write the failing test** — `tests/test_eval.py::test_consistency_proxy_flags_name_switch` feeds two synthetic story sets (one consistent, one that switches the protagonist) and asserts the score separates them.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the three proxies and state in the module docstring that they are **weaker than the paper's GPT-4 grading** and are used for relative comparison only, never as an absolute claim.
- [ ] **Step 4: Run the sweep** — configs: 29.4M baseline; 14.7M shared-FFN; 14.9M deep-narrow; 20.8M; 9M. Same tokens (1B), same order. Acceptance: a config "matches" 29M if `heldout_loss <= 29M_loss + threshold` **and** `consistency_score` within 10% of baseline. Pre-registered, no post-hoc adjustment.
- [ ] **Step 5: Write the report** with the table and the honest verdict, including the configs that failed.
- [ ] **Step 6: Commit** — `git commit -am "docs: param-efficiency sweep, X M matches 29M within Y"`

## Task P5: Distillation 29M teacher -> 15-21M student

**Files:** Create `trainer/distill.py`, `tests/test_distill.py`

**Interfaces:**
- Produces: `distill(teacher_ckpt, student_cfg, tokens, T: float = 2.0, alpha: float = 0.5)` with loss `alpha*CE + (1-alpha)*T^2*KL(student/T || teacher/T)`; `TeacherLogits` caching 1B tokens of fp16 logits is impossible on 4 GB, so logits are computed **on the fly** (documented cost below).
- Consumes: Tasks P2, P3; the integer model from Part 2 as both teacher and student.

- [ ] **Step 1: Write the failing test** — `tests/test_distill.py::test_student_matches_teacher_on_seen_batch` (with `T=1, alpha=0` and a student initialised to the teacher's weights, the loss must match plain CE within 1e-5 — a wiring check, not a quality claim).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** on-the-fly teacher forward; document the cost: teacher forward over 1B tokens ≈ 2.9e16 MAC ≈ 0.8 h at 9.66 T-MAC/s for a 29M teacher, so distillation of a 15M student over 1B tokens costs about 1.3 h student + 0.8 h teacher.
- [ ] **Step 4: Run the test** — PASS.
- [ ] **Step 5: Distill and evaluate** — student `D384 L10` (20.8M) and `D320 L10` (14.9M); evaluate with Task P4's proxies against the 29M baseline. Report delivered/killed.
- [ ] **Step 6: Commit** — `git commit -am "feat(distill): teacher-student, 15M student at X loss vs 29M Y"`

## Task P6: Fixed-compute comparison — smaller-and-longer vs bigger-and-shorter

**Files:** Modify `bench/ablate.py`; Create `docs/superpowers/plans/2026-11-19-fixed-compute.md`

**Interfaces:**
- Produces: `fixed_compute_pair(budget_macs: int) -> list[dict]` running `(29M, 2 epochs)` against `(15M, 4 epochs)` and `(9M, 6 epochs)` at equal MAC budgets.
- Consumes: Task P3's harness.

- [ ] **Step 1: Write the failing test** — `test_equal_macs` asserts `abs(macs_a - macs_b) / macs_a < 0.02` for each pair.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the budget-matched pairing.
- [ ] **Step 4: Run the three runs** and record loss + proxies. This is the cheapest possible answer to "how small can I go at equal compute", and it either refutes or confirms the common claim that small models trained longer win below Chinchilla.
- [ ] **Step 5: Commit** — `git commit -am "docs: fixed-compute sweep, X M x Y epochs matches 29M x 2"`

## Task P7: Depth sharing — attention, and looped depth

**Files:** Modify `trainer/model.py`; Create `tests/test_depth_share.py`

**Interfaces:**
- Produces: `cfg.share_attn = "none" | "qkv" | "all"`; `cfg.loops: int = 1` applying the same block `loops` times (universal-transformer style); `count_params` accounting for both. Parameter arithmetic at D512: `qkv` sharing drops attention from 4D² to 2D² per layer (2.1M saved over 8 layers at D512); `loops=2` with `L=4` halving the block count.
- Consumes: Task P1's accounting, Task P3's harness.

- [ ] **Step 1: Write the failing tests** — `test_qkv_sharing_saves_params` (>= 2.0M at D512 L8) and `test_looped_depth_compute_note` documenting that `loops=2` doubles compute per token at identical parameters (so it is a *quality-per-parameter* trade, not a speed win).
- [ ] **Step 2: Run them, expect failure** — `AttributeError`.
- [ ] **Step 3: Implement** both; keep everything ternary so the dp4a path is untouched (sharing is an aliasing decision, not a kernel change).
- [ ] **Step 4: A/B at matched tokens** — `share_attn=none/qkv/all` and `L8 loops1` vs `L4 loops2`. Pre-registered gate: adopt a sharing mode only at held-out loss delta <= 0.02; looped depth must beat plain `L4` by >= 0.02 to justify its 2x compute.
- [ ] **Step 5: Commit** — `git commit -am "feat: depth-shared attention + looped depth, X M saved at Y loss delta"`

## Task P8: Structured factorisation (Monarch / shared basis)

**Files:** Create `trainer/csrc/gemm_monarch.cu`, `trainer/monarch.py`, `tests/test_monarch.py`

**Interfaces:**
- Produces: `monarch_factor(W, nblocks) -> (P, blocks, Q)` replacing a dense `(d1,d2)` matrix with a product of block-diagonal and permutation factors, params `~d·sqrt(d)` instead of `d²`; `monarch_gemm(x_q, factors) -> Tensor` implemented as a sequence of small dp4a GEMMs (so the integer path is preserved); `shared_basis_factor(Ws, rank)` factoring all layers against one shared basis.
- Consumes: Task I3's dp4a GEMM, Task Q3's SVD utilities.

- [ ] **Step 1: Write the failing test** — `test_monarch_expressivity_sanity` (the factorisation with full block size reproduces the original exactly; with 1/4 blocks it approximates within a stated bound) and `test_monarch_gemm_matches_dense_reference` (dense-equivalent path matches within 1e-2).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the factorisation and the int8 dp4a kernel sequence, with the block count as a compile-time template parameter so the small GEMMs stay launch-efficient.
- [ ] **Step 4: Sweep blocks in {1, 2, 4, 8} on the trained 29M** — report params vs held-out loss. Gate: adopt only if a configuration gives >= 25% parameter reduction at <= 0.02 loss delta, with the measured T-MAC/s reported so a quality win that halves throughput is visible rather than hidden.
- [ ] **Step 5: Commit** — `git commit -am "feat(monarch): structured factorisation, X% params at Y T-MAC/s"`

## Task P9: Quality per parameter — corpus denoising and multi-token prediction

**Files:** Create `trainer/compress/corpus.py`, `trainer/mtp.py`, `tests/test_mtp.py`

**Interfaces:**
- Produces: `dedupe(stream) -> stream` (exact + near-duplicate removal by 8-gram shingle hash, reporting removed fraction), `use_v2_gpt4: bool` flag in the prepare script; `MultiTokenHead(k: int)` predicting the next `k` tokens with a shared trunk (adds `k*D*V` params in the head, so it must be justified on quality-per-parameter, not claimed as free).
- Consumes: Task 0.1's prepare script.

- [ ] **Step 1: Write the failing tests** — `test_dedupe_removes_exact_and_near_dupes` on a synthetic stream with known duplicates, `test_mtp_head_param_cost` asserting the head cost is reported by `count_params`.
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** dedupe (this is the cheap half) and `k=2` MTP behind a flag.
- [ ] **Step 4: Measure three arms at identical parameters and tokens** — raw corpus; deduped; deduped + MTP `k=2`. Gate: report held-out loss for each. The expected honest outcome is that deduping helps a little and MTP helps a little more while costing head parameters; if neither clears 0.02, record the negative result and move on.
- [ ] **Step 5: Commit** — `git commit -am "exp: corpus denoise + MTP, X loss delta at Y params"`

---

## Honest expected outcome

From the arithmetic and the paper: **~15M at 29M quality** is the realistic target (levers 1-5). Rows 9-11 and Q3/Q5 add on top of that: **~9-12M at parity, or ~7M accepting a small, disclosed loss**. Below that you are in the paper's "fluent grammar, loses plot consistency" band and should call it a different product, not a cost saving. Anything claiming 3x+ reduction at parity on TinyStories should be assumed to be measuring held-out loss only, because the paper's own finding is that consistency and reasoning are the capabilities that scale last.

---

# Part 6 — Compression beyond ternary, without losing quality

Measured, 29.36M parameters, ternary RTN (2026-11-19):

| representation | size | bits/param | note |
|---|---:|---:|---|
| fp16 | 56.0 MB | 16.00 | baseline |
| int8 | 28.0 MB | 8.00 | |
| 2-bit ternary (Part 1) | **7.0 MB** | 2.00 | what training uses |
| 2-bit + gzip -9 | **5.7 MB** | 1.62 | zero code, lossless |
| base-3, 5 trits/byte (3^5=243<256) | **5.6 MB** | 1.60 | lossless, needs pack/unpack |
| entropy floor (i.i.d.) | 5.5 MB | 1.583 | nothing can beat this by coding |

Two conclusions that shape the tasks below:

1. **Storage compression is solved and it is not where the work is.** Ternary plus a packer is 5.6-7.0 MB; the entropy floor is 5.5 MB. Nothing on the coding side can gain more than 20% over what is already planned. At these sizes the artifact crosses PCIe in 0.5 ms, so this is a distribution concern, never a speed concern.
2. **Quality recovery at 2 bits is a *rounding* problem, not a coding problem.** Round-to-nearest is the naive choice; the lever is choosing the ternary assignment that minimises the layer's *output* error using calibration data.

## Task Q1: Lossless artifact codec (base-3 + gzip)

**Files:** Create `trainer/compress/artifact.py`, `tests/test_artifact.py`

**Interfaces:**
- Produces: `save_ternary(model, path)` / `load_ternary(path)` using base-3 packing (5 trits/byte) wrapped in zlib; `artifact_bytes(n_params: int) -> int` reporting the predicted size; `CODES = {-1: 0, 0: 1, 1: 2}`, `TRITS_PER_BYTE = 5`.
- Consumes: Task I1's codec definition.

- [ ] **Step 1: Write the failing tests** — `test_roundtrip_is_byte_exact` (pack -> unpack -> identical int8 tensor for all 256-byte patterns and for a 29M tensor), `test_size_beats_the_floor_claim` (29.36M params -> file <= 5.8 MB, else the coder is wrong).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** base-3 packing with a divide-by-243 loop on the host; explicitly **do not** put this in the training loop (decode is serial integer work competing with the dp4a bottleneck).
- [ ] **Step 4: Run the tests; also time load** — PASS, and record load time (must be < 1 s so checkpoints stay cheap).
- [ ] **Step 5: Commit** — `git commit -am "feat(artifact): base-3 + zlib checkpoint, X MB for 29.4M"`

## Task Q2: Error-compensating ternary rounding (the quality lever)

**Files:** Create `trainer/compress/obq.py`, `tests/test_obq.py`

**Interfaces:**
- Produces: `quantize_obq(W: Tensor, calib_x: Tensor, gamma: Tensor | None = None) -> (codes, gamma)` — greedy per-row coordinate descent that picks `W_q ∈ {-1,0,+1}` minimising `||(W - gamma*W_q) X||_F^2` over calibration activations, with per-row error propagation (OBQ-style); `quantize_rtn(W)` retained as the reference; `calib_batches(n_batches=32) -> list[Tensor]` from TinyStories.
- Consumes: Task I2 (`quantize_weights`), Task 0.1 (data).

- [ ] **Step 1: Write the failing test** — `tests/test_obq.py::test_obq_beats_rtn_in_output_error` on a synthetic 256x256 matrix with correlated inputs: `||(W-W_obq)X||^2 < 0.8 * ||(W-W_rtn)X||^2`. If OBQ does not beat RTN, the implementation is wrong and must not ship as "better".
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** with a Hessian proxy accumulated from calibration batches, per-row Cholesky-free update, and a hard assertion that codes remain in {-1,0,+1}.
- [ ] **Step 4: Run the test** — PASS.
- [ ] **Step 5: The end-to-end gate** — take a trained 29M checkpoint; quantize with RTN vs OBQ; measure held-out loss and 200 more steps of recovery training for each. Pre-registered gate: **OBQ must recover at least half of the RTN-vs-fp16 loss gap**, else record the failure and keep RTN.
- [ ] **Step 6: Commit** — `git commit -am "feat(obq): error-compensating ternary rounding, recovers X of the gap"`

## Task Q3: Low-rank factorisation sweep on the trained model

**Files:** Create `bench/lowrank.py`, `tests/test_lowrank.py`

**Interfaces:**
- Produces: `svd_compress(model, rank_frac: float) -> model'` applying truncated SVD per 2D weight then optionally re-quantising both factors; `rank_sweep(fracs=[0.5,0.65,0.8,0.9]) -> list[dict]` with `{frac, params, heldout_loss}`. Note in the docstring: factors are int8 with per-block scales, so the two-stage GEMM is two dp4a passes and remains integer.
- Consumes: Tasks P1, Q2.

- [ ] **Step 1: Write the failing test** — `test_svd_at_full_rank_is_identity` (rank_frac=1.0 reproduces the model within 1e-6) and `test_params_actually_drop` (rank_frac=0.7 reduces total params by >= 20%).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the sweep, keeping embeddings full-rank (they are lookup, not math).
- [ ] **Step 4: Run the sweep** — record the Pareto frontier; adopt the largest compression with held-out loss delta <= 0.02.
- [ ] **Step 5: Commit** — `git commit -am "bench: SVD rank sweep, X% params at Y loss delta"`

## Task Q4: Depth-wise KV sharing

**Files:** Modify `trainer/model.py`; Create `tests/test_kvshare.py`

**Interfaces:**
- Produces: `cfg.share_kv = "none" | "across_layers" | "gqa2"`; `count_params` accounts for it (attention drops from 4D² to 2D² + 2D²/n_heads or 3D² for gqa2).
- Consumes: Tasks P1, P3.

- [ ] **Step 1: Write the failing test** — `test_kv_sharing_saves_params` (at D512 L8: >= 3.5M saved) and `test_kv_sharing_loss_delta` (200 fixed steps, within 0.03 of baseline).
- [ ] **Step 2: Run them, expect failure** — `AttributeError`.
- [ ] **Step 3: Implement** both variants behind the flag (integer path unchanged — K/V are ternary too).
- [ ] **Step 4: Run the 1B-token A/B** — gate: adopt only if loss delta <= 0.02 at equal tokens, since KV sharing is known to hurt recall of long context and this model's whole point is plot consistency.
- [ ] **Step 5: Commit** — `git commit -am "feat: KV sharing measured, X M saved at Y loss delta"`

## Task Q5: Structured pruning with short retrain

**Files:** Create `trainer/compress/prune.py`, `tests/test_prune.py`

**Interfaces:**
- Produces: `importance_heads(model, calib) -> Tensor`, `prune_heads(model, frac)` and `prune_ffn_neurons(model, frac)` removing whole units (never individual weights — unstructured sparsity buys nothing on dp4a), plus `retrain(model, steps=2000)`.
- Consumes: Task Q2's calibration batches.

- [ ] **Step 1: Write the failing test** — `test_prune_removes_whole_units` (params drop by exactly the expected count), `test_unstructured_prune_is_rejected` (a `prune_weights(mask)` API must raise, documenting the reason: dp4a with zeros costs the same instructions).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** head/neuron importance by activation-times-weight norm on calibration data.
- [ ] **Step 4: Run 10%/20%/30% with 2000-step retrain each** — gate: 10% at <= 0.02 loss delta is the expected keep; anything above must be reported as rejected.
- [ ] **Step 5: Commit** — `git commit -am "feat(prune): structured head/neuron pruning, X% at Y loss delta"`

## The kill list for this part, with reasons

- **fp8 / fp4 weights:** no rate advantage on this card (no fp8 hardware), and dequantisation competes for the INT pipe that is already at 99% issue occupancy.
- **Unstructured sparsity:** `__dp4a` with zero weights costs exactly the same instruction; there is no sparse tensor hardware in TU116.
- **2:4 structured sparsity:** that is a tensor-core feature; this GPU has no tensor cores at all.
- **Entropy coding inside the training loop:** serial, data-dependent, and it steals issue slots from the dp4a stream. It is a checkpoint/distribution feature only (Task Q1), where it is free because there is no inner loop.
- **"Lossless" claims below 1.58 bits/param:** impossible for i.i.d. ternary codes; anyone reporting less is measuring structure (low-rank, shared basis) and calling it compression.

## What is realistically recoverable

Ordered by expected value at 29M: **OBQ rounding (largest, cheapest)** > **low-rank at rank 0.7-0.85** > **pruning 10% with retrain** > **KV sharing (risky for this task)** > **base-3 artifact (lossless, 20%, no quality question at all)**. Together these are plausibly another **1.5-2x** on top of ternary's 8x-over-fp16, taking a 29M-parameter model from 56 MB to roughly **2.5-3.5 MB** at held-out loss parity — and each step is gated by a pre-registered measurement rather than assumed.
---

# Part 7 — Experimental lab (speculative, gated by a kill switch)

Ideas that could beat the current design but have a real chance of failing. Each one gets a **cheap probe first** with a pre-registered threshold; nothing here is wired into the model until its probe passes. The order is by expected payoff per hour spent.

Measured basis for the first two: the LUT unpack through shared memory runs at 99% of the dp4a ceiling (`probe_ternary.cu`), which means **table lookups are free** on this card because LDS issues on a different port than the INT pipe. Two of the four ideas exploit exactly that.

## Task S1: Bit-sliced popcount for 1-bit activations

**Files:** Create `probe_bitslice.cu`, `bench/bitslice.py`, `tests/test_bitslice_probe.py`

**Interfaces:**
- Produces: a microbenchmark comparing `dp4a` ternary-int8 (baseline 9.66 T-MAC/s) against `LOP3`+`POPC` ternary-binary, reporting T-MAC/s for both; `bitslice_kernel(act_bits: uint32, w_pos: uint32, w_neg: uint32) -> int` = `popc(act_bits & w_pos) - popc(act_bits & w_neg)`.
- Consumes: nothing (standalone probe, in the style of `ints_tier*.cu`).

- [ ] **Step 1: Write the probe** with in-kernel clock measurement, 16 accumulators, runtime-derived operands (never compile-time constants), and a verification line comparing against a CPU replay — the standard used by every other benchmark in this repo.
- [ ] **Step 2: Run it and record T-MAC/s for both schemes** — the threshold is pre-registered: bit-slicing must reach **>= 1.7x dp4a** (>= 16.4 T-MAC/s) to be worth the accuracy risk of 1-bit activations.
- [ ] **Step 3: If the probe passes, write the accuracy probe** — train the reference model with binary activations for 500 steps; gate: held-out loss within 0.05 of int8 activations. If it fails, record "2x speed, unacceptable loss" and close the task.
- [ ] **Step 4: Commit** — `git commit -am "exp: bit-sliced popcount at X T-MAC/s, accuracy Y"`

## Task S2: Codebook (VQ) weights decoded through the free LDS port

**Files:** Create `trainer/compress/vq.py`, `trainer/csrc/gemm_vq.cu`, `tests/test_vq.py`

**Interfaces:**
- Produces: `train_vq(W, codebook_size=16, group=8) -> (codes: uint8, cb: Tensor)` k-means over 8-weight groups (4 bits per weight at codebook 16x8 bits/8 weights = 2 bits/weight effective, or 16-bit codes for 8 weights at higher fidelity); `vq_gemm(x_q, codes, cb, s_x, ...)` decoding code -> int8 lane vector via a shared-memory table, then `__dp4a`; `VQ_GROUP = 8`, `VQ_CB = 256` (8-bit code = 1 byte per 8 weights = **1 bit/weight**).
- Consumes: Task I3's dp4a GEMM structure, Task Q2's calibration batches.

- [ ] **Step 1: Write the failing tests** — `test_vq_decode_is_exact` (code -> table -> int8 vector roundtrip), `test_vq_storage_bits` (asserts the achieved bits/weight is what the docstring claims — the numbers in this file are claims, so they get a test), `test_vq_gemm_matches_reference`.
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** decode via `__ldg`-free shared table (`LDS`), one lookup per 8 weights, amortised across the M-tile reuse factor.
- [ ] **Step 4: The decisive comparison at equal storage** — ternary (2 bits) vs VQ-8bit-code-over-8-weights (1 bit/weight) vs VQ-16bit code (2 bits/weight), all at the same total bytes on a trained checkpoint: report held-out loss for each. Gate: VQ must beat ternary at equal or lower bits/weight by >= 0.01 loss to be adopted; throughput must stay within 10% of the dp4a baseline.
- [ ] **Step 5: Commit** — `git commit -am "exp(vq): codebook weights, X bits/weight at Y loss vs ternary Z"`

## Task S3: Ternary + low-rank fp16 delta on the idle pipe

**Files:** Create `trainer/csrc/gemm_ternary_delta.cu`, `tests/test_delta.py`

**Interfaces:**
- Produces: `TernaryDeltaLinear` whose forward is `dp4a_gemm(x_q, codes)` **plus** `h2_gemm(x, U) @ V` (rank `r=8` fp16 correction), with the second term issued on the FP pipe; `count_params` reporting the delta's cost (at D512: `2*D*r*L` = 8 x 2 x 512 x 8 = 65k params, 0.2% of the model).
- Consumes: Tasks I3, I4, v1 Task 0.4 (`h2_gemm`).

- [ ] **Step 1: Write the failing test** — `test_delta_recovers_quantization_error`: on a trained checkpoint, the delta path must reduce held-out loss versus plain ternary; assert `loss_with_delta <= loss_ternary - 0.01`. If it does not, the idea is dead and that is the recorded result.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the two-term forward and its backward (delta path is standard fp16 autograd; the ternary path is unchanged).
- [ ] **Step 4: Paired A/B** — step time must stay within 5% of plain ternary (the FP work rides otherwise-idle capacity), and the loss gate above must hold. Report all three numbers.
- [ ] **Step 5: Commit** — `git commit -am "exp: ternary + rank-8 fp16 delta, loss -X at Y% time"`

## Task S4: Persistent megakernel step scheduler with SM partitioning

**Files:** Create `trainer/csrc/megakernel.cu`, `bench/megakernel.py`, `tests/test_megakernel.py`

**Interfaces:**
- Produces: `step_kernel(job_queue)` — one persistent kernel per training step, pulling work items (GEMM tiles, LN, softmax, quantize) from a device-side queue; `partition: tuple[int,int]` giving the SM split between int-pipe and fp-pipe jobs; `measure_launch_gap()` reporting the per-step gap fraction the megakernel removes.
- Consumes: Task I3, I4, Task I8's co-residency findings.

- [ ] **Step 1: Write the failing test** — `test_megakernel_matches_stagewise` (a step run through the megakernel produces bit-identical results to the stage-wise path at fixed seed), `test_gap_fraction_reported` (the bench must report the launch-gap fraction, or it is not measuring the thing it claims).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the queue-driven scheduler with a monotonic work counter and `gridDim == SM count * blocks_per_sm`.
- [ ] **Step 4: Measure** — step time vs the stage-wise baseline, and combined T-ops/s vs the 12.11 fused / 18.6 co-resident numbers. Gate: adopt only at **>= 10% step-time improvement**, since a megakernel costs a lot of debuggability and can regress badly on the first divergence.
- [ ] **Step 5: Commit** — `git commit -am "exp: megakernel step, X% faster, Y T-ops/s"`

## Pre-registered kill switches

| idea | kill if |
|---|---|
| bit-sliced popcount | < 1.7x dp4a, or binary-activation loss delta > 0.05 |
| VQ codebook | not better than ternary at equal bits/weight, or > 10% throughput regression |
| ternary + fp16 delta | fails to recover >= 0.01 loss, or costs > 5% step time |
| megakernel | < 10% step-time win, or any non-determinism across seeds |

Nothing in Part 7 is allowed to enter Parts 1-5 unless its probe passes; the value of a speculative section is that it is *cheap to falsify*, and the record of which ideas died is worth as much as the ones that lived.
---

# Part 8 — Making the model smarter at fixed parameters

The constraint is explicit: same corpus (TinyStories), same total parameter count (± a few percent). Note that this leaves **data and compute free to vary** — that is the loophole almost every real gain comes through. Ranked by expected effect at 29M params / 0.5-1B tokens.

## Why MoE is the wrong answer here (with arithmetic)

At fixed total parameters, replacing a dense FFN with `E` experts means each expert is `1/E` the size, and top-1 routing shows each expert only `1/E` of the tokens.

| | dense 29M | 4-expert MoE, same 29M total |
|---|---:|---:|
| FFN parameters | 16.8M (2.1M x 8 layers) | 16.8M (0.52M x 8 x 4 experts) |
| active FFN compute per token | 16.8M-worth | **4.2M-worth** (1/4) |
| tokens seen per FFN parameter | 34 (at 1B tokens) | **8.6** |
| routing overhead | none | load-balance loss + collapse risk at 29M |

Three independent reasons it loses:

1. **It buys capacity-at-fixed-FLOPs, and FLOPs are not the binding constraint.** The binding constraint is that TinyStories gives ~0.5-1B tokens. MoE's whole trade is "more parameters, same compute"; you asked for the opposite.
2. **Data starvation per expert.** At 34 tokens/parameter dense, an MoE at equal total params gives each expert 8.6 tokens/parameter. Sparse models need *more* data than dense to break even; at 0.5B tokens they reliably underperform.
3. **No hardware payoff.** MoE pays off when sparse/gather kernels get more arithmetic per byte on accelerated hardware. Here, we measured that dp4a at 99% of issue capacity is the ceiling and that table lookups are free — MoE adds routing, imbalance and a bigger working set for zero instruction-level gain.

**When MoE would be right:** if the corpus were 50B+ tokens and wall clock were the constraint, then 60M-total/29M-active at dense-29M compute could win. That is a different project; it also violates the "same total parameters" rule. Task T2 measures this claim on TinyStories instead of asserting it, because the argument above is reasoning, not evidence.

## The levers that actually move quality at fixed parameters

Expectations below are literature-based ranges, not measurements on this box — every one of them is screened by Task T1 before adoption.

| lever | expected effect | param cost | compute cost | why it works |
|---|---|---|---|---|
| **LR / schedule / warmup / betas sweep** | **0.05-0.15 loss** | 0 | 0 | at 29M on 0.5B tokens this is usually the single biggest knob |
| **Weight EMA / SWA** | 0.01-0.03 | 0 (one copy at eval) | 0 | averaging flattens the noise floor of SGD |
| **QK-norm + logit soft-cap** | 0.02-0.05 (indirect: allows higher LR) | ~0 | 0 | removes attention logit blowup that caps LR |
| **SwiGLU at 2/3 width** (Llama-style) | 0.02-0.05 | 0 (same params by construction) | +small | gating gives better capacity per parameter |
| **Muon / orthogonalised momentum** | ~0.03-0.08 (equiv. 1.2-1.35x compute) | 0 | +small | better-conditioned updates on 2D weights |
| **Sequence-length curriculum** (128→512) | 0.01-0.03 | 0 | **-15-25%** | short-context steps cost less; freed compute becomes more epochs |
| **Dedupe + difficulty-based selection** | 0.02-0.06 | 0 | 0 | synthetic corpora have heavy template overlap; memorising it wastes capacity |
| **Multi-token prediction (k=2)** | 0.02-0.05 | +small head | +small | richer signal per token; known data-efficiency win |
| **Looped depth** (apply one block twice, L4→L8 effective) | 0.0-0.05 | 0 (halves blocks) | **+100%** | more sequential computation at fixed parameters |
| **Deep+narrow at fixed params** (D320 L10 vs D512 L8) | 0.0-0.03 | 0 (redistribution) | 0 | paper: depth helps plot tracking, width helps facts |
| **Aux consistency loss** (next-sentence / entity tracking) | improves the paper's *consistency* metric, small loss change | ~0 | +small | directly optimises the capability being graded |
| **SFT on TinyStories-Instruct** | **large** on instruction-following, ~0 on perplexity | 0 | +0.5 h | post-training is far cheaper per capability than pretraining |
| **Decoding: temperature/top-p + protagonist re-injection** | large on *perceived* quality | 0 | 0 | zero-cost, and often the difference between "fluent" and "coherent" |

**The honest headline:** at this scale architecture piracles 0.02-0.05 of loss, while hyperparameters, data selection and averaging give 0.10-0.20. The instinct to look for a smarter architecture is the wrong instinct for a 29M model on 0.5B tokens; the last 10% of loss is in the optimizer and the corpus.

## Task T1: The screening protocol (do this before any architecture work)

**Files:** Create `bench/screen.py`, `tests/test_screen.py`

**Interfaces:**
- Produces: `screen(variant: str, tokens: int = 1e8, seeds: tuple[int,...] = (0,1)) -> dict` running a fixed-budget run for one lever and returning `{params, final_heldout_loss, mean_loss_last_10pct, t_mac_s, wall_clock_min}`; `SCREEN_TOKENS = 100_000_000`; `CONFIRM_TOKENS = 1_000_000_000`; `rank_levers(results) -> list`.
- Consumes: Task I5's loop, Task P4's held-out loss.

- [ ] **Step 1: Write the failing test** — `tests/test_screen.py::test_screen_is_deterministic` (same variant + seed twice → identical loss), `test_screen_costs_under_20_min` (asserts the measured wall clock of one screen at 100M tokens is < 20 min, because the whole protocol depends on a screen being cheap).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the runner; 100M tokens at 29M params = 8.7e15 MAC = **15 min per screen** at 9.66 T-MAC/s, so a 10-lever sweep is 2.5 h.
- [ ] **Step 4: Screen the levers** — baseline, LR×{0.5,1,2}, EMA, QK-norm, SwiGLU, length curriculum, dedupe, MTP, D320-L10. Two seeds each. Cost: ~5 h. Rank by `mean_loss_last_10pct`.
- [ ] **Step 5: Confirm the top three at 1B tokens** — because **short-run rankings are not reliable for architectural levers** (they favour whatever converges fastest, not what ends lowest). Only hyperparameter and data rankings are usually stable across budgets. Record both rankings and the disagreement between them; that disagreement is the interesting result.
- [ ] **Step 6: Commit** — `git commit -am "bench: lever screening protocol, 15 min/screen, X levers ranked"`

## Task T2: MoE ablation — measure the claim instead of asserting it

**Files:** Create `trainer/moe.py`, `tests/test_moe.py`

**Interfaces:**
- Produces: `MoEFFN(d_model, n_experts, top_k=1)` with `count_params` matching the dense FFN exactly; `router_entropy(model) -> float` and `expert_load(path) -> Tensor` for collapse detection; `aux_load_balance_loss(coeff)`.
- Consumes: Task T1's protocol, Task I5's loop.

- [ ] **Step 1: Write the failing tests** — `test_moe_matches_dense_param_count` (`|moe_params - dense_params| / dense_params < 0.02`), `test_router_collapse_detected` (a deliberately biased router raises with the load histogram).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** top-1 routing with load balancing, keeping the ternary dp4a path for the experts (routing is a gather, the expert GEMM is unchanged).
- [ ] **Step 4: Run the head-to-head** — dense 29M vs 4-expert 29M-total at 1B tokens, two seeds. Pre-registered expectation: **dense wins** by >= 0.02 loss. Either outcome is published; the value is that the argument in this Part stops being an argument.
- [ ] **Step 5: Commit** — `git commit -am "exp(moe): 4-expert 29M vs dense 29M at 1B tokens, delta X"`

## Task T3: Cheap quality wins — EMA, QK-norm, decoding

**Files:** Create `trainer/ema.py`, `trainer/sample.py`, `tests/test_ema.py`

**Interfaces:**
- Produces: `EMA(decay=0.999)` wrapping the latent weights with `apply_to_eval()`; `qk_norm: bool` in cfg; `generate(model, prompt, temperature, top_p, reassert_entities: bool)` where re-injection re-prefixes the protagonist name every 128 generated tokens.
- Consumes: Task I5's model.

- [ ] **Step 1: Write the failing tests** — `test_ema_improves_heldout` (EMA weights must have lower held-out loss than raw final weights on a 20-min run; if not, the harness is wrong), `test_reassert_entities_changes_text` (output differs when enabled, proving it is wired).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** all three (EMA is ~30 lines; the sampling knobs already exist in torch).
- [ ] **Step 4: Measure EMA's gain at the 1B-token confirmation run** and report temperature/top-p on 20 prompts with the consistency proxy from Task P4.
- [ ] **Step 5: Commit** — `git commit -am "feat: EMA weights (-X loss), QK-norm, entity re-injection"`

## Task T4: Optimizer comparison at fixed parameters

**Files:** Create `trainer/optimizers.py`, `bench/opt_sweep.py`, `tests/test_optimizers.py`

**Interfaces:**
- Produces: `MuonLR(...)` (Newton-Schulz orthogonalisation of the momentum for 2D weights, AdamW for the rest), selected by `cfg.optim = "adamw" | "muon"`; `lr_sweep(base_lr) -> list[dict]`.
- Consumes: Task T1's screen.

- [ ] **Step 1: Write the failing test** — `test_muon_matches_adamw_on_a_quadratic` (both must minimise a convex test function to < 1e-6, proving the update rule is not silently broken).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** Muon with 5 Newton-Schulz steps and a documented `lr` scaling rule relative to AdamW.
- [ ] **Step 4: Screen both at 100M tokens across 3 LRs each** (6 screens, ~1.5 h), confirm the winner at 1B. Gate: adopt only at **>= 0.02 loss improvement**, since Muon is more code and more failure modes for an uncertain gain.
- [ ] **Step 5: Commit** — `git commit -am "exp: Muon vs AdamW, X loss at equal tokens"`

## Task T5: Post-training on TinyStories-Instruct

**Files:** Create `trainer/sft.py`, `docs/superpowers/plans/2026-11-19-sft-report.md`

**Interfaces:**
- Produces: `sft(model, instruct_split, steps)` masking loss to response tokens only; evaluation on the paper's instruction-following prompts.
- Consumes: the pretrained checkpoint from Part 4.

- [ ] **Step 1: Write the failing test** — `test_loss_masked_to_response` (gradient is exactly zero on prompt tokens).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** prompt-masked SFT over the Instruct variant, 2 epochs max.
- [ ] **Step 4: Evaluate** — instruction-following on 20 prompts before/after. This is the cheapest capability gain in the whole plan (30 min of compute) and it is measured separately from perplexity, because SFT changes capability, not loss.
- [ ] **Step 5: Commit** — `git commit -am "feat(sft): instruct tuning, X% instruction following"`

## What is deliberately not in this part

- **RLHF/DPO** — requires preference data that does not exist for TinyStories; the cost is unbounded and the payoff at 29M is unproven.
- **Retrieval / product-key memory** — adds parameters to fix a factual-recall problem TinyStories does not have (the corpus is fictional and self-consistent).
- **Longer context** — stories are ~200 words; ctx 512 already covers whole stories. Nothing to gain.
- **Bigger vocabulary or more data** — both violate the stated constraint (same corpus, same params).
---

# Part 9 — "Thinking in compressed bits": prediction, coding and MDL

The idea has a rigorous backbone, so it is worth separating what is *proved* from what is *speculative* and from what is *cheap to test here*.

## The identity that makes the idea non-vague

Shannon: the optimal code for a source with probabilities `p` uses `-log2 p` bits per symbol. Cross-entropy loss **is** code length. So a language model is a compressor by definition, and its loss is its compression rate:

```
bits/token = loss_nats / ln 2
bits/byte  = bits/token / chars_per_token
```

Measured baselines on real English prose in this repo (2026-11-19), for calibration:

| compressor | README (16.5 KB prose) | this plan doc (67 KB) |
|---|---:|---:|
| gzip -9 | 3.43 bits/byte | 2.89 |
| zstd -19 | 3.33 | 2.76 |
| xz / lzma | 3.29 | 2.71 |
| **brotli 11** | **2.96** | **2.52** |

Now the model side. A trained 29M ternary model reaches ~1.32 nats/token (the public 28M TinyStories reference lands there); at ~4.2 chars/token that is **0.45 bits/byte — roughly 5-6x better than brotli**, using 29M parameters and no dictionary. Even the 8M model (~1.62 nats/token) lands near 0.55 bits/byte, still ~4.5x better.

That is the honest content of the intuition: **a language model is not "like" a compressor, it is a (very good, domain-specific, slow) compressor.** Dethroning brotli on in-domain text is a *measurement*, not a metaphor — Task U1 makes it one.

## Four concrete readings of "think like zip"

| reading | what it means mechanically | status |
|---|---|---|
| **1. LLM as a codec** | arithmetic-code tokens using the model's softmax as the probability model | provably works, slow (one forward per token); eval + demo, not a product |
| **2. Think in bits, not tokens** | byte/bit-level modelling, vocab 256, predict raw bytes | real, measurable, and it *saves parameters* (see below) |
| **3. Compressed internal state** | reason over compressed/latent state: KV-cache quantisation, token merging, continuous "thought" vectors instead of emitted words | real research area; at 29M unproven |
| **4. Rate-distortion training (MDL)** | add `lambda * code_bits` to the loss so the *model itself* becomes compressible: entropy of VQ codes, of ternary patterns, of activation scales | the one that changes training, not just evaluation |

**Reading 2 is the interesting one for your constraints.** A byte-level model has a 256 x D embedding: at D=512 that is **131k parameters instead of 4.19M** — it hands back 4M parameters at fixed total budget, i.e. ~14% more transformer depth for free. The cost is ~1.3-1.4x longer sequences (bytes per token), so ~30% more compute. Same trade as the tokenizer question, made extreme: *more parameters for the model, less compression of the input*.

**And the deduplication thread you noticed is the same identity from the other side.** Removing duplicate text lowers the corpus's entropy, which is exactly what a compressor does. It is why 8M parameters suffices on TinyStories at all: the corpus is synthetic, templated and low-entropy. Deduplicating the corpus and compressing the model are two attacks on the same quantity.

## What is speculative (and honestly probably fails here)

- **Bits-back coding / optimal MDL inference** — theoretically ideal, requires sampling from the posterior; at 29M the overhead swamps the gain.
- **Models that emit already-compressed tokens** — you cannot emit a *code* without a decoder; the model would have to learn a coder and a code, which is strictly harder than learning the language. Multi-token prediction (Task P9) is the practical, small version of this.
- **Byte-level *and* lossless-compression-quality** — these are in tension: byte-level helps parameter count, hurts sequence length; it will not beat BPE-8k on loss at equal params, only possibly on params-at-equal-quality.
- **Latent "thought" reasoning (Coconut-style)** — genuinely promising for multi-step reasoning, but TinyStories' tasks are single-step. No signal to measure at this scale.

## Task U1: The model as a codec — measure bits/byte against brotli

**Files:** Create `bench/codec.py`, `tests/test_codec.py`, `docs/superpowers/plans/2026-11-19-compression-report.md`

**Interfaces:**
- Produces: `bits_per_byte(model, tokenizer, text: str) -> float` (from summed `-log2 p` of the actual tokens, excluding the first `ctx` tokens of warm-up); `arithmetic_encode(model, text) -> bytes` and `arithmetic_decode(model, blob) -> str` using a range coder over the model's cumulative distribution; `baselines(text) -> dict` for gzip/zstd/brotli/xz.
- Consumes: a trained checkpoint (Part 4), Task 0.1's tokenizer.

- [ ] **Step 1: Write the failing tests** — `test_roundtrip_is_lossless` (`arithmetic_decode(arithmetic_encode(t)) == t` for a held-out story), `test_bits_per_byte_matches_the_formula` (the coder's output length agrees with `bits_per_byte` within 1%), `test_out_of_domain_is_worse` — **the falsifiable prediction**: on out-of-domain text (e.g. this plan document) the model must be *worse* than brotli, because compression ratio is domain knowledge and nothing else.
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the range coder with 32-bit state, per-token cumulative frequencies from the fp32 softmax, and a `ctx`-token warm-up window.
- [ ] **Step 4: Run the comparison** — held-out TinyStories vs brotli/xz. Report bits/byte for the 8M and 29M models, plus wall-clock encode speed. Expected: **~0.45-0.55 bits/byte in domain (4-5x better than brotli), worse out of domain**. Publish whichever comes out.
- [ ] **Step 5: Commit** — `git commit -am "exp: arithmetic coding with the model, X bits/byte vs brotli Y"`

## Task U2: Byte-level variant at equal parameters (screen)

**Files:** Create `trainer/bytes.py`, `tests/test_bytes.py`

**Interfaces:**
- Produces: `ByteTokenizer` (vocab 256, no merges) and a config flag `tokenizer = "bpe8k" | "bytes"`; `chars_per_token()` reported so the compute multiplier is explicit; `count_params` accounting for the 0.13M byte embedding.
- Consumes: Task T1's screening harness.

- [ ] **Step 1: Write the failing tests** — `test_byte_roundtrip_is_exact` (bytes -> ids -> bytes for all 256 values and for a UTF-8 story), `test_byte_variant_frees_params` (at fixed 29.4M total, the byte model must have >= 3.5M more transformer parameters than the BPE model).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the tokenizer and the config flag.
- [ ] **Step 4: Screen at 100M tokens** — byte-level 29.4M-total vs BPE-level 29.4M-total. Two seeds. Gate: adopt byte-level only if `heldout_loss <= bpe_loss + 0.03` **and** `bits/byte` (Task U1's metric, which normalises away the tokenizer) is better. The normalised metric is the honest comparison; raw nats/token across tokenizers is meaningless.
- [ ] **Step 5: Commit** — `git commit -am "exp: byte-level at equal params, X bits/byte vs BPE Y"`

## Task U3: Rate-distortion training (MDL penalty)

**Files:** Create `trainer/mdl.py`, `tests/test_mdl.py`

**Interfaces:**
- Produces: `mdl_penalty(model) -> Tensor` returning a differentiable estimate of the model's own description length (`sum over layers of code-entropy of the ternary patterns + entropy of per-block scales`), and `loss = ce + lambda * mdl_penalty` with `lambda` in `[0, 1e-4]`; `code_entropy(codes) -> float` (measured, not estimated).
- Consumes: Task Q2's codebook/ternary codecs, Task S2's VQ codes if available.

- [ ] **Step 1: Write the failing test** — `test_penalty_is_zero_for_uniform_codes` (a uniformly distributed code stream has maximal entropy and the penalty must reflect that; a degenerate code stream must have near-zero entropy).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the entropy terms and the lagrangian; note that this makes the *weights* more compressible (Part 6's coders get better) rather than the *data*.
- [ ] **Step 4: Measure** — train 100M tokens with `lambda=0` vs `lambda=1e-5` vs `1e-4`, and report the *pair* `(heldout_loss, artifact_bytes_after_base3)`. This is the only experiment in the plan that treats compression and loss as a joint objective, which is precisely the rate-distortion framing the idea implies.
- [ ] **Step 5: Commit** — `git commit -am "exp(MDL): lambda sweep, X bytes for Y loss"`

## The honest verdict on the whole idea

- **Proved and worth doing:** the model *is* a compressor (U1), and it beats general-purpose codecs on its own domain by ~5x. That is a strong, measurable claim about a 29M-parameter network, and it is the answer to "can an LLM think in compressed bits": it already does — its loss *is* bits per token.
- **Worth screening:** byte-level modelling, because at fixed total parameters it buys 14% more transformer for a 30% compute increase (U2).
- **Worth one experiment:** MDL/rate-distortion training (U3), because it is the only version of the idea that changes the *training objective* rather than the evaluation or the tokenizer.
- **Not worth it now:** bits-back coding, learned code emission, latent-thought reasoning — all real research, none with a measurable signal at 29M parameters on TinyStories.
- **The sharpest thing to keep:** compression ratio is domain knowledge, quantified. The model beating brotli in-domain and losing out-of-domain (U1's third test) is a single experiment that demonstrates it cleanly.
---

# Part 10 — Compression-as-intelligence, and local/biological learning

Two ideas, taken seriously, with the provable parts separated from the speculative ones and the speculative ones given cheap kill switches. Success metrics here are **MAC counts and bits/byte**, not wall clock, because the host is noisy.

## 10.1 "Perfect knowledge of a system implies perfect compression" — what is true

**True, and precisely so.** If you know the exact generative program `P` of a corpus, you can reconstruct any sample by running `P`, so the sample only costs its *seed*: the description length becomes `|P| + log2(number of choices P made)`. Compression ratio goes to that limit.

Three caveats that matter:

1. **The shortest such program is Kolmogorov complexity `K(x)`, which is uncomputable.** Perfect compression exists as a limit, not as an algorithm. Every practical compressor is a bounded approximation.
2. **Solomonoff's bound makes the equivalence rigorous and *approximate*:** the universal mixture predictor achieves expected code length within `K(p) + O(1)` of the entropy for any computable source `p`. So *the best compressor is the best predictor*, up to an additive constant. That constant is the "cost of not knowing which generating process you are in" — and it is why two models can tie on in-domain compression while differing wildly in generality.
3. **Compression on training data is not intelligence.** Memorising the corpus minimises training bits and generalises to nothing. Only *held-out* bits/byte is a proxy for intelligence, which is exactly why Task U1 measures held-out text and why deduplication matters (it removes bits a model can win by memorisation).

**Where the equivalence breaks:** compression is about the data distribution; intelligence is about *acting* under uncertainty. AIXI ties them — optimal prediction plus optimal planning yields optimal reward in computable environments — but the planning half is not compression, and nothing in the LLM literature recovers it from a language modelling objective alone.

**The one experiment TinyStories makes possible, which is rare:** we *know the generator*. Every story was produced from a prompt with randomly chosen nouns, verbs, adjectives and features, and the dataset ships that metadata. So `H(story | prompt)` can be measured directly against `H(story)`. The gap is exactly "how much of the text was the generator's known choices versus irreducible prose entropy" — a measurable version of "perfect knowledge ⇒ perfect compression". Task V1.

## 10.2 The neuron-level ideas, mapped to real work

| your idea | what exists | status at 29M / TinyStories |
|---|---|---|
| "neurons aware of each other, not only signal-driven" | attention (token-level), capsule routing-by-agreement, divisive normalisation, lateral inhibition, hyper-connections | only attention scales; the rest are bio-plausible and untameable at this size |
| "close neurons teach new ones" | Net2Net function-preserving growth, progressive nets, dynamic sparse training (SET/RigL), unit-level distillation | growth needs data to grow into; with a fixed 0.5-1B tokens there is nothing to learn |
| "backprop local: only close units tuned" | **selective backprop**, greedy layerwise local losses, feedback alignment, predictive coding | **the one with a real win on this hardware — see below** |
| "dynamic nets are hard to tame" | correct. Tameable: growth + function preservation, fixed-topology dynamic sparsity, stochastic depth. Untameable at this scale: spiking, liquid, continuous-time | agree, and the tameable subset buys little here |

**Why "local backprop" is the interesting one on this card.** Training cost is `6ND` = `2ND` forward + `4ND` backward. Backward is **two thirds of all training FLOPs**, and at 9.66 T-MAC/s that is the scarce resource. Three concrete ways to make the backward cheaper and more local:

1. **Selective backprop** — recompute/backprop only a subset of blocks or tokens per step. Reported 30-40% wall-clock savings for sub-0.01 loss. Here: skipping half of backwards saves ~33% of total MACs.
2. **Layerwise local heads** — each block predicts the target itself; nothing propagates further than one block. Up to 2-3x compute saving, real quality cost.
3. **Feedback alignment** — random feedback matrices instead of `Wᵀ`. Fascinating, removes weight transport, but saves **zero** FLOPs here. Listed to be dismissed explicitly.

Note the third is genuinely local in the biological sense the idea asks for, and it is *useless on this hardware* — locality is not the same as cheapness. That distinction is the useful takeaway.

## Task V1: Conditional compression with generator side information

**Files:** Create `bench/sideinfo.py`, `tests/test_sideinfo.py`

**Interfaces:**
- Produces: `H_cond(model, stories, prompts) -> float` (bits/byte conditioned on the prompt) and `H_marg(model, stories) -> float`; `prompt_overhead_bits(prompts) -> float` (the cost of transmitting the side information, so the comparison is honest for the *total* file size); `METADATA = "tinystories_all_data.tar.gz"`.
- Consumes: Task U1's `bits_per_byte`, a trained checkpoint.

- [ ] **Step 1: Write the failing test** — `test_conditioning_cannot_increase_entropy` (`H_cond <= H_marg + 0.05` on the same sample: a prompt cannot make text less predictable on average).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the two entropy measurements and prompt overhead accounting.
- [ ] **Step 4: Measure** `H(story)`, `H(story | prompt)` and the total including prompt bytes. Report the gap as "how much of the prose was the generator's own choices". This number is a property of the *dataset*, not of the model, so it is worth publishing even if the model is weak.
- [ ] **Step 5: Commit** — `git commit -am "exp: conditional compression with generator metadata, X bits/byte gap"`

## Task V2: Selective backprop (the rare local-learning win)

**Files:** Create `trainer/selective.py`, `tests/test_selective.py`

**Interfaces:**
- Produces: `selective_backward(model, loss, fraction=0.5, mode="blocks" | "tokens")` marking a deterministic subset of blocks non-differentiable per step (rotating so every block is trained within `1/fraction` steps); `macs_per_step(model, fraction) -> int` counting forward + backward MACs analytically so the saving is **counted, not timed**.
- Consumes: Task I5's loop.

- [ ] **Step 1: Write the failing tests** — `test_macs_saved_matches_the_arithmetic` (at fraction 0.5 the counted MACs must be ~0.67 of baseline: `2 + 0.5*4 = 4` vs `6`), `test_every_block_trains_within_2_steps` (rotation coverage — the failure mode is silent: blocks that never receive gradients).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** rotation and MAC counting; assert that "trainable" blocks are exactly the intended set each step.
- [ ] **Step 4: Screen at equal *tokens* and at equal *MACs*** — both comparisons, because they answer different questions: does it hurt at equal data, and does it win at equal compute. Gate: adopt at equal-MACs only if `heldout_loss <= baseline_loss + 0.01`.
- [ ] **Step 5: Commit** — `git commit -am "exp: selective backprop, X% MACs saved at Y loss delta"`

## Task V3: Layerwise local heads (fully local training)

**Files:** Create `trainer/local_heads.py`, `tests/test_local_heads.py`

**Interfaces:**
- Produces: `LocalHead(cfg)` attaching a small per-block prediction head; `train_local(model, tokens)` where the gradient of block `i`'s loss reaches only block `i`; `macs_per_step` reporting the backward elimination exactly.
- Consumes: Task V2's MAC counter.

- [ ] **Step 1: Write the failing test** — `test_block_gradients_are_isolated` (after one step, block 0's parameters change only from its own local loss; verified by perturbing one head's target and checking that upstream blocks are bit-identical).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** local heads with the same vocabulary head tied to the embedding.
- [ ] **Step 4: Screen** — expected: ~2.5x fewer MACs and a real loss penalty. Gate: adopt only if it saves >= 50% MACs at <= 0.05 loss, since anything less does not pay for the complexity.
- [ ] **Step 5: Commit** — `git commit -am "exp: local heads, X% MACs at Y loss delta"`

## Task V4: Neuron-level interaction (speculative, one screen only)

**Files:** Create `trainer/lateral.py`, `tests/test_lateral.py`

**Interfaces:**
- Produces: `LateralMix(d_model, rank=8)` — a learned rank-`r` mixing across the *feature* dimension applied after each block ("neurons aware of each other"), initialised to zero so it starts as an exact identity; `cfg.lateral = 0 | rank`.
- Consumes: Task T1's screen.

- [ ] **Step 1: Write the failing test** — `test_zero_init_is_exact_identity` (at init the model's outputs are bit-identical to baseline, so any measured difference is attributable to learning, not to a changed graph).
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** zero-initialised lateral mixing.
- [ ] **Step 4: Screen at 100M tokens** — gate: `>= 0.02` loss improvement at equal params. Expected outcome is a null result; the point is to have measured the user-facing intuition rather than argued about it.
- [ ] **Step 5: Commit** — `git commit -am "exp: lateral feature mixing, X loss delta (or null)"`

## The three-part summary of Part 10

- **Compression = prediction is proved** (Shannon + Solomonoff, up to an additive constant); **compression = intelligence is not** — the missing half is acting under uncertainty, and no language-modelling objective supplies it. Held-out bits/byte is the honest proxy.
- **"Locality" and "cheapness" are different properties.** Feedback alignment is genuinely local and saves zero FLOPs; selective backprop is not biologically motivated and saves 33%. On a compute-starved card, the second is the one worth building (V2).
- **The generator-metadata experiment (V1) is the rare case where "perfect knowledge ⇒ perfect compression" is directly measurable**, because TinyStories ships the prompts that generated it.

---

# Measurement log

## Task I3 - ternary x int8 dp4a GEMM (trainer/csrc/gemm_dp4a.cu)

Verification (deterministic, noise-immune):

    FFN up   (4096x1536x384)   int32 exact: OK (0/6291456 mismatched) | scaled: OK (max rel 0.00e+00)
    FFN down (4096x384x1536)   int32 exact: OK (0/1572864 mismatched) | scaled: OK (max rel 0.00e+00)
    odd/tail (517x386x400)     int32 exact: OK (0/199562 mismatched)  | scaled: OK (max rel 0.00e+00)
    VERIFY OK

Bit-exact int32 accumulation against an independent CPU integer replay, including the K=400
tail that is not a multiple of the 128-wide k block. 64 registers, zero spills.

**Throughput: 4.13 T-MAC/s = 42.7% of the 9.66 register-resident ceiling. The 5.8 gate is NOT met,**
and the measurements below show it cannot be reached by tiling at all on this register budget.

### Why, measured rather than guessed

| experiment | result | conclusion |
|---|---|---|
| dp4a loop compiled out (-DNO_COMPUTE) | 16.09 T-MAC/s equivalent = 0.15 ms/GEMM | staging + stores are not the wall |
| 4x4 thread tile, scalar shared loads | 2.79 | |
| + 128-bit shared loads (8 LDS per 64 dp4a) | 1.59 | conflicts, not instruction count |
| + interleaved thread-to-tile mapping (no bank aliasing) | **3.50** | the real win |
| occupancy 2 -> 3 -> 4 blocks/SM (80 -> 64 registers) | 3.55 / 3.58 | occupancy is not the limit |
| 4x8 tile (1.5 B/MAC) | **4.13** | adopted |
| 4x16 tile (1.25 B/MAC) | 1.20, 540 B spill | better ratio, but operands push it over 128 registers |
| 8x8 tile (1.0 B/MAC) | 1.41-1.64, 336-348 B spill | 64 accumulators + operands exceed 128 registers |

**The limiting quantity is shared-memory bandwidth, not dp4a issue, and the model fits the data.**
A thread tile moves `4*(TM+TN)/(TM*TN)` bytes of shared data per MAC. That predicts, against
128 B/cycle/SM at 1877 MHz and the 257 MAC/cycle/SM reached by register-resident dp4a
(ints_tier3.cu):

| bytes/MAC | tile | predicted | measured |
|---|---|---|---|
| 2.00 | 4x4 | 33% | 36-37% |
| 1.50 | 4x8 | 44% | **42.7%** |
| 1.00 | 8x8 | 67% | unattainable: spills 336-348 B, measures 15% |

The 60% gate needs <= 1.0 bytes/MAC, i.e. an 8x8 tile with 64 accumulators *plus* 40 operand
registers inside a 128-register budget. It does not fit, so **the gate is unreachable by tiling**;
every larger tile converts a bandwidth win into a spill loss (measured 1.20-1.64 T-MAC/s).

### Consequence for the schedule (the number that matters)

6 * 29.4M params * 1e9 tokens = 1.76e17 MACs:

| rate used | reference 1B-token run |
|---|---|
| 9.66 T-MAC/s (register ceiling, the old assumption) | 2.9 h |
| **4.13 T-MAC/s (measured GEMM)** | **6.8 h** |
| 5.8 T-MAC/s (I3 gate, still unmet) | 4.8 h |

**Correction:** these rows first read 5.1 / 11.9 / 8.4 h because `6*N*D` (FLOPs) was divided by a
MAC-per-second rate. `3*N*D` is the MAC count; see Part 11 and `trainer/cost_model.py`.

The reference 1B-token run is a **6.8-hour job**, not the 2.9 hours the register ceiling would
imply. Every downstream time budget must use 4.13 T-MAC/s and MACs, never FLOPs.

### Where the next 1.6x would come from (not done here)

Tiling is exhausted: the register file, not the algorithm, caps bytes/MAC at 1.5. The two
remaining ways past the gate both replace shared-memory traffic with something else:

1. **Warp-cooperative loading with `__shfl_sync`.** Load each tile cooperatively and broadcast
   through the shuffle network (1 instruction/cycle, separate from the LSU port), so shared
   traffic drops without needing more accumulator registers.
2. **Weights-stationary persistent blocks.** The whole FFN-up weight is 147 KB of ternary codes;
   pin a slice in shared memory for the block's lifetime and stream activations past it. Loads of
   W then amortise to zero over the 64 M-tiles, leaving only A traffic (~0.5 bytes/MAC).

Neither is needed for Stage 0, so neither is built. Both are recorded so the gate is pursued
with a method rather than by guessing at tile sizes; the pre-registered stop rule (one build,
accept if < 5.0 T-MAC/s) was honoured after the 4x8 win.

---

# Part 11 - Backward-pass cost accounting (no GPU time)

Generated by `trainer/cost_model.py` (8 tests in `tests/test_cost_model.py`), which exists because
a schedule number that is computed by hand twice gets computed two different ways.

## Correction to every earlier time estimate in this document

`6*N*D` is FLOPs, not MACs. MACs are `3*N*D`, and every engine in this project reports T-MAC/s.
The earlier draft of the Measurement log divided MAC-per-second rates into a FLOP count, which
overstated the reference run by exactly 2x. Corrected figures for 1e9 tokens:

| rate | 1e9 tokens |
|---|---|
| 9.66 T-MAC/s (register-resident ceiling) | 2.9 h |
| **4.13 T-MAC/s (measured dp4a GEMM)** | **6.8 h** |
| 5.8 T-MAC/s (unmet I3 gate) | 4.8 h |

## The step, exactly

| stage | MACs / token | engine | why |
|---|---:|---|---|
| forward body + head | 29,360,128 | dp4a | built and bit-exact (I3) |
| forward attention (ctx 512) | 4,194,304 | dp4a | QK^T and A*V; the `6ND` rule of thumb omits these, 12.5% of the true count |
| **forward total** | **33,554,432** | | |
| backward dX | 33,554,432 | **dp4a** | `dOut x W^T`: W is ternary, so the weights are exact and only `dOut` is quantized |
| backward dW | 33,554,432 | **undecided** | `dOut^T x activations`: *both* operands are quantized |
| **step total** | **100,663,296** | | |

Non-GEMM work (softmax fwd/bwd, layernorm, GELU, residuals, optimizer) is counted in
`non_gemm_visits_per_token` and deliberately **not timed**: every duration quoted here is a lower
bound on the real step.

## The one decision that dominates the schedule

| dW engine | fwd | bwd dX | bwd dW | step | 470M tokens |
|---|---:|---:|---:|---:|---:|
| dp4a | 8.1 us | 8.1 us | 8.1 us | 24.4 us | **3.18 h** |
| bf16 | 8.1 us | 8.1 us | 45.9 us | 62.1 us | 8.11 h |

**Integer dW is worth 4.9 h per epoch**, and it is not a tuning detail: in the bf16 case the weight
gradient alone is 74% of the step. This is a 2.55x schedule decision made by one kernel.

Note the asymmetry that makes dX the safe one: `dOut x W^T` touches ternary weights, which are
exact integers, so the only error is `dOut` quantization - the same operation the forward pass
already performs on activations. `dOut^T x activations` quantizes both sides, so gradient noise
enters twice and is accumulated over the token block before the latent fp32 weight sees it.

## Task I6 (integer dW) - pre-registered acceptance

- [ ] **Step 1:** `tests/test_gemm_dw.py` - the transposed GEMM must reproduce an exact int32
      reference for a (tokens x d) x (d x d) shape, including a token block that is not a multiple
      of the tile, the same standard I3 met.
- [ ] **Step 2:** screen at **30M tokens** (12 min on the integer path, 31 min on the mixed path),
      two arms: int8xint8 dW vs bf16 dW, everything else identical.
- [ ] **Step 3:** adopt int8 dW only if held-out loss is within **0.02** of the bf16 arm and no
      divergence in the first 2M tokens. Otherwise bf16 dW stands and the epoch costs 8.1 h.
- [ ] **Step 4:** record both losses and the measured step time in this log, win or lose.

Because the box is noisy, the *decision* uses loss (deterministic given a seed) and the MAC counts
above; the measured step time is recorded as advisory only.

## What this means for TinyStories specifically

TinyStories is ~2.1M stories, roughly 400-500M tokens depending on tokenizer and split (not yet
measured here - Task U2 will count it with the real tokenizer). One epoch:

| tokens | all-integer | bf16 dW |
|---|---|---|
| 400M | 2.7 h | 6.9 h |
| 470M | 3.2 h | 8.1 h |
| 500M | 3.4 h | 8.6 h |

One epoch is almost exactly Chinchilla-optimal for 29.4M parameters (20 x 29.4M = 587M tokens),
so **one epoch at ~3 h is the principled target**, and a second epoch is already 1.7x over-trained.

## Task I6 - integer dW: measured

`trainer/csrc/gemm_dw.cu` computes `dW = dOut^T * act`, the weight gradient, on the
dp4a pipe. Both operands are token-major, so staging reads coalesced along the output
dimension and writes transposed into shared memory; four consecutive tokens are packed
into one word because the dp4a lanes *are* the reduction axis here.

    ffn_up  dW (2048x512, T=4096)   int32 exact: OK (0/1048576) | scaled: OK (max rel 0.00e+00)
    qkv     dW (1536x512, T=4096)   int32 exact: OK (0/786432)  | scaled: OK (max rel 0.00e+00)
    tail    dW (517x259, T=400)     int32 exact: OK (0/133903)  | scaled: OK (max rel 0.00e+00)
    throughput (median of 5): 3.42 T-MAC/s (forward GEMM: 4.13)
    VERIFY OK

Bit-exact, no spills, 128 registers. **3.42 T-MAC/s, i.e. 83% of the forward GEMM rate** -
the 17% is the price of the transposed staging, and it is the whole cost of doing the
weight gradient in integer instead of bf16.

| dW engine | fwd | bwd dX | bwd dW | step | 470M tokens |
|---|---:|---:|---:|---:|---:|
| integer (measured) | 8.1 us | 8.1 us | 9.8 us | 26.1 us | **3.40 h** |
| bf16 | 8.1 us | 8.1 us | 45.9 us | 62.1 us | 8.11 h |

So the integer weight gradient is worth **4.7 h per epoch**, and the kernel that buys it
is 180 lines of dp4a with no tensor cores.

**What is proven and what is not.** This proves the *throughput* premise of I6: integer dW
runs at 83% of the forward rate rather than 18% (the bf16 rate). It proves nothing about
*quality*: quantising both operands of the gradient to int8 is still the risk, and the
pre-registered quality screen stands - 30M tokens, int8 arm adopted only if held-out loss
is within 0.02 of the bf16 arm. Throughput was measured first because it is noise-immune
and decides whether the quality screen is worth running at all; it is, by 4.7 hours.

## Task I4 - integer dX: measured

`trainer/csrc/gemm_dx.cu` computes `dX = dOut * W` with W read through the ternary LUT.

    ffn_down dX (4096x2048, K=512)   int32 exact: OK (0/8388608) | scaled: OK (max rel 0.00e+00)
    qkv      dX (4096x512,  K=1536)  int32 exact: OK (0/2097152) | scaled: OK (max rel 0.00e+00)
    tail     dX (517x515,   K=388)   int32 exact: OK (0/266255)  | scaled: OK (max rel 0.00e+00)
    throughput (median of 5): 3.75 T-MAC/s
    VERIFY OK

**3.75 T-MAC/s = 91% of the forward rate**, no spills. Integer dX is almost free.

### Two structural facts that are easy to get wrong

1. **The scale axis moves.** The forward applies `gamma` per output channel in the epilogue.
   For dX the output axis is the *input* width and the scale varies along the *reduction* axis,
   so it cannot be factored out of the integer sum. The caller folds `gamma` into the fp `dOut`
   before quantising. Measured cost of that fold: **0.47% relative L2 error**.
2. **The codes must be the transpose of the SAME quantisation**, not a fresh quantisation of
   `W^T`. Quantising `W^T` independently gives per-column scales and therefore different signs,
   and the backward would train against weights the forward never used. `q158.pack_ternary_dx`
   now packs the transpose of the canonical `quantize_ternary` output, and a test asserts the
   un-transposed bytes equal the forward codes.

### On the 133.82% worst-element figure

The folding study reports relative L2 error 0.47% but a worst element of 133.82%. That is not a
contradiction and not a problem: dX is a sum of K=512 signed terms, so individual outputs land
arbitrarily close to zero by cancellation. A relative error on a near-zero output is unbounded
while contributing nothing to the loss. The meaningful statistic is the L2 ratio, and the test
asserts `< 2%` on it rather than on the worst element - asserting on the worst element would be
asserting on arithmetic noise.

### All three integer GEMMs, measured

| operator | rate | vs 9.66 register ceiling |
|---|---:|---:|
| forward `X * W^T` | 4.13 T-MAC/s | 42.7% |
| backward `dOut * W` (dX) | 3.75 T-MAC/s | 38.8% |
| backward `dOut^T * act` (dW) | 3.42 T-MAC/s | 35.4% |

Updated step: 8.1 + 8.9 + 9.8 = **26.9 us per token**, so one epoch of TinyStories
(470M tokens) is **3.51 h** fully integer, or 8.22 h if the weight gradient falls back to bf16.
The whole training step now has a measured integer implementation for every GEMM in it.

## What remains before a run

- **I5:** the step loop (optimiser, LR schedule, checkpointing, loss logging) - the only
  remaining piece with no measured component.
- **I6 quality screen:** 30M tokens, int8 dW vs bf16 dW, adopt only if held-out loss is within
  0.02. Throughput is proven; accuracy is not. This is the one open empirical question.
- **U2:** tokenizer and the real TinyStories token count (the 470M above is still an estimate
  from the story count, not a measured count).

## Task U2 - byte-level tokenizer and the unit screen (bench/tokenizer.py)

Built: `ByteTokenizer` (vocab 256, exact byte roundtrip, decode returns `bytes` because an
arbitrary id sequence is not valid utf-8), `WhitespaceTokenizer` (present only to expose the
unit trap), `token_stats`, `count_corpus`, `screen`, `find_tinystories`, and
`bits_per_byte_from_tokens` as the single legal conversion. 9 tests.

### The screen found a real error in this document

The ranking of two tokenizers **flips** between units. For a uniform model on the same text:

| unit | byte tokenizer | 8k-vocab word tokenizer | who looks better |
|---|---:|---:|---|
| bits per token | 8.0 | 13.0 | bytes |
| bits per byte | 8.0 | ~2.6 | words |

Both rows are correct. Only the second measures anything about the text, which is why every
score in this project is compared in bits/byte and `screen()` never reports bits/token.

### The tokenizer is a 4x schedule decision

Cost is fixed per token (26.9 us), so the tokenizer decides the epoch time. The 470M-token
estimate used throughout this document implies **0.21-0.25 tokens/byte**, i.e. a trained BPE.
With the byte-level tokenizer - the one that now exists and needs no training - the same corpus
is 4x more tokens:

| corpus | tokens/byte | tokens | epoch at 26.9 us/token |
|---|---:|---:|---:|
| 1.9 GB | 1.00 (byte-level) | 1.90B | 14.2 h |
| 1.9 GB | 0.25 (4-byte BPE) | 0.47B | 3.5 h |
| 2.2 GB | 1.00 (byte-level) | 2.20B | 16.4 h |
| 2.2 GB | 0.25 (4-byte BPE) | 0.55B | 4.1 h |
| 2.4 GB | 1.00 (byte-level) | 2.40B | 17.9 h |
| 2.4 GB | 0.25 (4-byte BPE) | 0.60B | 4.5 h |

**So the 3.5 h figure in the cost model silently assumes a tokenizer that does not exist yet,**
and the reference config's `vocab 8192` implies a BPE rather than bytes. This is the same class
of error as the `6ND`/`3ND` mistake: a number that is right in its own units and wrong where it
is used. Both are now encoded as tests (`test_tokenizer_choice_is_a_4x_schedule_decision`,
`test_the_470m_token_estimate_was_a_bpe_figure`) rather than as prose that can be misread.

### What is still unmeasured

The corpus size itself. 2.2 GB is inferred from ~2.1M stories at roughly 1 KB each, not counted.
`find_tinystories()` returns `None` and prints "not present locally" rather than substituting the
estimate for a measurement. When the data lands, `python -m bench.tokenizer data/tinystories`
prints the exact byte count, and the epoch time follows from one multiplication.

## Task U2b - train the 8k BPE (new, unblocked by U2)

- [ ] **Step 1:** train a BPE with `vocab_size=8192` on the TinyStories train split; save to
      `data/tokenizer/tinystories-8k.json`. One-time cost of minutes, not hours.
- [ ] **Step 2:** measure `tokens/byte` on a held-out shard (deterministic; no GPU).
- [ ] **Step 3:** only then is the epoch estimate in the cost model a prediction about the actual
      training run rather than about a hypothetical tokenizer.
- [ ] **Step 4:** record the measured tokens/byte in this log. If it comes out near 0.21 the
      3.5 h stands; if it is near 0.30 the epoch is 4.9 h and every downstream budget moves.

Pre-registered disposition: the byte-level tokenizer stays as the fallback and as the codec's unit
(U1 measures bits/byte, which is tokenizer-independent by construction). The BPE is worth
building because it buys back ~12 hours per epoch on this hardware.

## Task U2b - the real tokenizer and the real token count (measured)

Dataset downloaded and verified (not estimated):

| file | bytes |
|---|---:|
| `TinyStories-train.txt` | 1,924,281,556 (1.924 GB) |
| `TinyStories-valid.txt` | 19,447,282 |
| stories in train (counted `<|endoftext|>` separators) | **2,119,718** |

The 2.1M-story figure used in every earlier estimate is confirmed to 0.1%.

### Trained 8k BPE, measured

    parent: bench/train_bpe.py   (sentencepiece, model_type=bpe, byte_fallback=True)
    train sample: 200 MB head     vocab: 8192
    eval tail    20.0 MB  tokens/byte 0.2381
    eval valid   19.4 MB  tokens/byte 0.2358   <- fully held out
    tokens (whole file)  0.458 B
    epoch at 26.9 us/token  3.42 h

**The earlier 470M-token estimate was 2.6% high.** The 3.42 h epoch in the cost model is
now a prediction backed by a measured tokenizer on the actual corpus rather than an
extrapolation from story counts. And the trained vocab is exactly 8192, matching
`Cfg.vocab` - so the head size in the cost model and the tokenizer agree.

### The byte-level alternative, for comparison

Byte-level tokens are 1 token/byte by identity, so 1.924B tokens/epoch = **14.4 h**, 4.2x the
BPE. Building the BPE bought back **11 hours per epoch**. That is the whole value of U2b.

### Two traps recorded

1. **The `tokenizers` HF wheel segfaults on Python 3.14** - it imports cleanly and dies on the
   first training call with SIGSEGV (rc=139). Looks like a bug in your script; it is an ABI
   mismatch. sentencepiece 0.2.2 works.
2. **`byte_fallback=True` is mandatory.** Without it every typographic quote in TinyStories
   collapses into `<unk>` and the tokens/byte measurement is wrong in the flattering
   direction. A test now asserts exact roundtrip on `"` `"` and an emoji.

### Quietly important: tokens/byte is a corpus property, not a vocab property

Same model, same vocab: English 0.245 tokens/byte, near-random byte blob 0.925 - a 3.8x swing.
So the epoch time cannot be derived from the vocabulary size, only measured on the corpus that
will actually be trained on. `test_bpe_can_expand_on_adversarial_bytes` encodes this, and
`test_trained_bpe_reproduces_the_recorded_tokens_per_byte` fails if the artifact drifts.

## Task U3 - deduplication: measured, and whether a reference model is needed

Question asked: can the corpus be deduplicated without harming quality, or is a reference
model required first? Answer: **no reference model is needed for exact dedup, and one is the
wrong instrument for near-dup.** The measurements below are the reason.

### Exact duplicates: 15.11% of stories

    `bench/dedup.py`, md5 per document over the whole 1.924 GB file, 25 s:

    docs   2,119,489 -> 1,799,248   removed 320,241  (15.11%)
    bytes  1,889,606,389 -> 1,593,992,088            (15.64% removed)

An exact duplicate contributes an identical gradient, so keeping it is not extra signal -
it is a resampling weight. Nothing about model quality can be learned only after training:
the removed text is byte-identical to text that is still in the corpus.

**Effect on the schedule:** deduped tokens 381.1 M (tokens/byte 0.2391, +0.42% versus the
original, because removing repeats leaves denser text), so the epoch is **2.85 h instead of
3.39 h**. Deduplication pays for itself in compute before any quality argument is made.

### The duplicates are locally clustered, which matters for the mixture

A stride-20 subsample detects a duplicate pair only when both copies land in the sample, so
its rate should be about 15.11%/20 = 0.76% if copies are scattered. Measured: 0.8%. The
agreement says duplicates sit **near each other in the file** - bursts of near-identical
generations, which is what a generator with a low-temperature batch produces.

Measured duplicate rate by decile of the file: 0.05, 0.12, 0.53, 0.76, 0.64, 0.71, 1.20,
1.26, 1.07, 1.59 percent. The rate rises 30x from the first decile to the last, so dedup is
not a uniform thinning: it pulls the corpus toward the first-generation distribution. That is
a real (small) mixture change and is worth stating rather than assuming away.

### Valid-set leakage: 30.02% - this is the thing that would have made dedup look harmful

    valid docs 21,990, present verbatim in the train split: 6,601 (30.02%)
    decontaminated valid: 21,990 -> 15,389 docs  (`data/tinystories/TinyStories-valid-clean.txt`)

This is the mechanism of the classic false negative. Train on the **undeduplicated** corpus
and each of those 6,601 stories appears twice, so the model memorises them harder and scores
**better** on the leaky valid split. Deduplicate, and that arm loses its double exposure and
scores worse. The conclusion "dedup hurt quality" would be an artefact of the evaluation set,
not a property of the data. So decontaminate valid **before** any arm comparison, and never
compare two arms on a valid split that was not decontaminated against both.

### Near duplicates: a threshold decision, and a reference model cannot settle it

    `bench/dedup.py`, bottom-k Jaccard sketch (word 5-shingles), stride-21 sample:

    docs sampled                  100,929
    docs sharing any 5-shingle    93.8%
    largest buckets               2832, 1331, 1208, 1024, 816, 762, 674, 619
    buckets with >64 docs         254

Two facts about this corpus make thresholds behave differently than they do on web text:

1. **Short documents are Jaccard-sensitive.** Changing **one word** in a 31-word story costs
   5 of 27 shingles: J = 0.69. On 200-word stories a 0.8 threshold still means "same template,
   different content", and on this corpus 93.8% of documents share some shingle already.
2. **Template reuse is the signal, not noise.** TinyStories teaches grammar by repeating the
   same simple constructions with different nouns. Aggressive near-dup removal deletes exactly
   the redundancy that makes small models learn syntax fast.

A reference model trained on the original data cannot answer "did dedup hurt quality", because
the reference is one of the two arms being compared. What can answer it is a paired arm with a
decontaminated common evaluation set at an identical token budget - minutes on this hardware,
not a reference model.

### Pre-registered disposition

1. **Exact dedup: adopted now.** 2.85 h epochs on `TinyStories-train-dedup.txt`. No arm needed.
2. **Valid decontamination: mandatory before any quality screen.** 15,389 clean docs.
3. **Near-dup: not adopted.** J >= 0.8 on 5-shingles removes template reuse that this corpus
   needs. Revisit only if the paired arm shows held-out loss improving by more than the
   seed-to-seed spread at 30 M tokens.
4. **Threshold for revisiting:** if a near-dup pass at J >= 0.9 removes < 3% of tokens, it is
   below the noise floor at our scale and is not worth a run. Measure the removal fraction
   first; only pay for the arm above 3%.

## Task U4 - the "three vocabulary pages" idea, tested

Proposal: a zip-like codec with three alphabets - input page, mid page (the NN), output page.
The idea splits into two readings that have very different consequences, so both were checked.

### What must be true (the page tax)

For input -> mid -> output the total cost is `H(mid) + H(output|mid)`, which by the chain
rule is >= `H(output)` for any mid at all. A third page can never shorten the code in the
ideal limit. It can only win by changing how a *finite-capacity* model spends its parameters.
So every page must be justified by measurement at fixed capacity, never by the architecture
being elegant. Reading 3 as "output page" is only real if the compression is lossy; for
lossless text, page 3 is page 1 and the scheme is a two-page codec with a mid.

### Measured: does the alphabet change help at fixed order?

Same model family (mixed order-k / order-1 / unigram, prior mass held constant), 20 MB of
`TinyStories-train-dedup.txt` for counts, 1 MB of the decontaminated valid split for eval:

| alphabet | order | bits/byte | bits/symbol |
|---|---:|---:|---:|
| bytes | 1 | 3.579 | 3.579 |
| bytes | 2 | 2.594 | 2.594 |
| bytes | 3 | 1.954 | 1.954 |
| BPE-8k | 1 | **1.365** | 5.751 |
| BPE-8k | 2 | 1.162 | 4.896 |

**Changing the alphabet at equal order is worth 2.6x**, and BPE at order 1 beats bytes at
order 3 by 30%. That is the empirical case for a page: the right alphabet lets a cheap model
reach what a deeper model on the wrong alphabet needs two extra context orders to approach.
It is a capacity effect, and it is the version of the idea that is supported by data.

### Trap 16: add-alpha smoothing scales the prior with the vocabulary

The first run reported BPE order-1 at **6.425 bits/byte**, worse than bytes at 3.579 - which
would have been a clean refutation. It was an artefact: `add-alpha` with a fixed per-symbol
alpha puts `alpha*V` of prior mass in every context, i.e. 50 for bytes and **3,725** for an 8k
vocabulary. That buried the larger alphabet under its own uniform prior. Holding the prior
*mass* constant (`alpha = m/V`) turns the same measurement into 1.365. Any cross-vocabulary
comparison that fixes alpha instead of prior mass is measuring its own prior.

### Measured: three vocabulary pages as a factorized head

`trainer/head_factor.py` (8 tests). Tokens partition exactly: `t = page(t)*off_size + off(t)`.
The accounting is where this idea is usually overclaimed:

| variant | MACs/token for training NLL | MACs/token for a full distribution | params |
|---|---:|---:|---:|
| flat 8192x512 | 4,194,304 | 4,194,304 | 4,194,304 |
| 64x128, per-page offsets | **98,304** (42.7x) | 4,227,072  (**worse** than flat) | 4,227,072 |
| 64x128, shared offsets | 98,304 | **98,304** (42.7x) | **98,304** (capacity loss) |

- **Per-page offsets save 42.7x on training NLL and nothing on a full distribution.** An
  arithmetic coder needs every page offset, so this variant is 0.8% *more* expensive there.
  Claiming "43x cheaper everywhere" from this table would have been wrong.
- **Shared offsets save 42.7x everywhere but destroy capacity.** `P(offset|page)` becomes
  identical for every page, so pages differ only in their prior - a test asserts that
  structure numerically. It is a 98k-parameter head, not a free factorization.

### Consequence for the schedule

The training path needs NLL, so the per-page variant applies to training and not to coding:

    head      4,194,304 -> 98,304 MACs/token   (12.5% of forward, now 0.3%)
    forward  33,554,432 -> 29,458,432
    step    100,663,296 -> 88,375,296          (-12.2%)
    epoch          2.85 h -> 2.50 h            (proportional, at the cost model rates)

### Pre-registered gate

The factorized head removes 4.1M of 29.4M parameters (14%), so a small loss regression is
expected and acceptable in exchange for 0.35 h/epoch. Adopt only if, at 30M tokens on the
decontaminated valid split: (a) held-out loss degrades by less than 0.02 nats versus the flat
head, and (b) accuracy on the rarest 10% of tokens (by training frequency) degrades by less
than 10% relative - the tail is where a factorized head is known to fail first.

### Disposition

- Alphabet page (BPE vs bytes): **already adopted**, and it is where the 2.6x lives. Nothing
  to build; it is the tokenizer decision in U2.
- Factorized head: **build in the step loop (I5) behind a config flag**, gated above. It is
  arithmetic on MACs, measured, with a known capacity cost.
- Three-stage lossy codec: **not adopted.** Decode compute binds (8.1 s per KB of text at the
  measured 4.13 T-MAC/s, tripled by a mid stage), and the page tax means each mid must earn
  its bits stage by stage. Revisit only if a two-page codec beats brotli on prose, which is
  itself untested.

## Task I5 - the step loop (build)

`trainer/model.py` + `trainer/loop.py` + `tests/test_loop.py` (11 tests). Torch reference, not
the integer path: the integer GEMMs replace the GEMMs inside forward/backward, and the loop
around them is unchanged, so the loop is worth pinning by test first.

Pinned by tests:

| behaviour | test |
|---|---|
| linear warmup then cosine decay to `min_lr_frac`, monotone | `test_lr_schedule_warmup_then_cosine` |
| targets are inputs shifted by one | `test_sample_batch_targets_are_shifted_by_one` |
| one optimiser step on a fixed batch cuts loss below half in 60 steps | `test_one_optimizer_step_reduces_loss_on_a_fixed_batch` |
| same seed gives a bit-identical loss trajectory | `test_run_is_deterministic_given_the_seed` |
| accum=2 with B/2 equals accum=1 with B, in loss and in parameters | `test_gradient_accumulation_matches_one_full_batch` |
| checkpoint roundtrip reproduces logits exactly | `test_checkpoint_roundtrip_preserves_logits` |
| tied head shares embedding storage | `test_tied_head_shares_embedding_storage` |
| two-level NLL is NOT softmax(page+offset logits) | `test_two_level_loss_is_not_the_softmax_of_summed_logits` |
| factorized head trains | `test_factorized_head_trains` |

### Correction to the U4 head claim: the parameter saving was wrong

U4 claimed the factorized head "removes 4.1M of 29.4M parameters". Measured with a real
model, in tied mode the flat head costs **nothing** (it is the embedding), so a fresh
page+offset table is a pure addition:

| head | params | delta |
|---|---:|---:|
| flat, tied | 29,639,680 | - |
| 64 pages, tied offsets (offsets ARE the embeddings) | 29,672,448 | **+32,768 (+0.11%)** |
| 64 pages, fresh offsets | 33,866,752 | +4,227,072 (+14.26%) |

The 42.7x MAC saving stands. The parameter saving exists only if the offset rows for page p
are that page's embedding rows - which is also the version that keeps tying, and therefore the
version an integer kernel should implement. The untied variant is what most hierarchical-softmax
code does and it is strictly worse here.

### Second correction: the torch model is 29,639,680 params, not 29,360,128

The cost model counts neither learned position embeddings (512x512 = 262,144) nor LayerNorm
gains (8 x 2 x 2 x 512 + 1024 = 17,408). 29,360,128 + 262,144 + 17,408 = 29,639,680 exactly.
The MAC arithmetic is unaffected (neither term is a GEMM over the sequence), but the parameter
figure in the schedule tables should be read as the GEMM-relevant count.

### What the loop does not do yet

- It runs torch GEMMs, not the measured integer ones. The measured rates (4.13 / 3.75 / 3.42
  T-MAC/s) enter through `cost_model.py`, not through this loop, so nothing here contradicts
  the schedule - but nothing here confirms it either. A real timing check is a GPU run.
- The two-level head computes every page in torch (SDPA-style dense einsum). Only a kernel
  that gathers the true page realises the 42.7x; torch cannot, and that is expected.
- No data pipeline: it takes a flat token tensor. Sharding the 1.59 GB deduped corpus is the
  next mechanical piece before a run measured in hours.

## Task I6 - unblocked: the int8-dW quality screen

The loop exists, so the screen is now runnable: two arms (int8 dW vs bf16 dW), 30M tokens,
decontaminated valid split, adopt int8 dW only if held-out loss is within 0.02 nats and there
is no divergence in the first 2M tokens. Measured budget: 13.5 min integer / 31.5 min mixed.
Gate the arm comparison on the clean valid set (15,389 docs), never on the leaky one.

### Real-data smoke (GPU, 20 steps)

    corpus slice    2,000,000 bytes -> 475,031 tokens   (0.2375 tok/byte, matches the 0.2358
                                                         measured on the full valid split)
    model           29,639,680 params on cuda
    steps           20 x (batch 8, seq 256) = 40,960 tokens
    loss            9.110 -> 6.039
    time            6.52 s -> 6,281 tok/s

Effective arithmetic: 3 x 33,554,432 MACs/token x 6,281 tok/s = **0.63 T-MAC/s**, which is
67% of the 0.9390 T-MAC/s torch fp32 probe. The gap is attention + Python loop overhead on a
29M model, not a GEMM problem. Against the integer schedule (37,175 tok/s predicted) the torch
path is 5.9x slower - consistent with swapping only the GEMMs and leaving everything else
identical, which is the whole premise of this plan.

### Trap 17: the device came from the config instead of the parameters

Every loop test passed on CPU, then the first real GPU run died with `Expected all tensors to
be on the same device` - `train_step` built batches on CPU because it trusted a config field.
The fix is to read the device from `next(model.parameters()).device`; the regression test now
spies on the model input and asserts the device matches, and it runs on CPU as well as GPU.
A config value that disagrees with where the model actually lives is invisible to a CPU-only
test suite by construction.

## Task S1 - static analysis pass (ruff), and what it actually caught

`ruff 0.17.5` over `trainer`, `bench`, `tests`: **95 findings -> 0**, with the deliberate
ignores recorded in `ruff.toml` next to their reasons rather than left as background noise.

Real defects it found, not style:

| finding | what it was | why it mattered |
|---|---|---|
| `B023` in `bench/codec.py` | the decoder callback closed over the loop variable `sym` | correct only because `read()` calls it synchronously; one deferred call would have decoded the wrong symbol |
| `ARG001` in `bench/dedup.py` | `exact_dedup(path, compact=False)` had a dead parameter | a caller could pass it and silently get the same behaviour |
| `PLW2901` in `bench/tokenizer.py` | loop variable `p` reassigned to `pathlib.Path(p)` | the reassignment hid a `NameError` I then introduced while fixing it, which the linter caught immediately |
| `F401` x12 | unused imports (`json`, `math`, `subprocess`, `pytest`, ...) | two of them were left over from abandoned code paths |
| `PLC0415` / `E731` / `B905` | local imports, assigned lambdas, unchecked `zip` | tightened to `strict=True` where lengths must match, which is a real assertion |

Ignored on purpose, documented in the config: `UP031` (this codebase formats with `%`
uniformly, matching the C printf style of the kernels), `RUF059`, `PLR0402`, `RUF007`,
`PLR2004`, `PLR0913`, `PLR0917`. Blanket-fixing those would be churn, and converting half
the files to f-strings would make the style inconsistent rather than better.

### Trap 18: the linter found a bug I introduced while fixing the linter

Renaming `p` to `path` in `bench/tokenizer.py` left one `str(p)` behind, and `F821` caught it
immediately. A cleanup that is not followed by a re-run of the checker is a cleanup that may
have broken the file - the same failure mode as the stale-binary trap from the measurement
phase. Both are "the tool said OK before the edit".

## Task I7 - token shards and a deterministic sampler (`trainer/data.py`)

A multi-hour run needs the corpus tokenized once and memory-mapped, not re-tokenized per
experiment. 8 tests, no GPU.

Design points that are decisions rather than defaults:

- **uint16, and a hard refusal above it.** The vocabulary is 8192, so uint16 is enough. A
  vocabulary larger than the dtype is a `ValueError` at write time; silently wrapping token
  ids would be an unrecoverable data bug that only shows up as inexplicable loss.
- **The manifest carries what makes a run reproducible:** source bytes, token count,
  tokens/byte, vocab, dtype, shard list with offsets. `Shards` cross-checks the manifest total
  against the summed shard lengths and raises on disagreement.
- **Batches never cross a shard boundary.** Cross-shard crops are skipped rather than wrapped.
  The cost is at most `seq_len` tokens per boundary (under 0.001% at 100M-token shards); the
  benefit is that a batch always comes from one contiguous memmap.
- **The pipeline is for text, not arbitrary bytes.** It decodes UTF-8 before tokenizing, and
  the manifest says so. The first test corpus I wrote was non-UTF-8 and the roundtrip failed -
  correctly, because that corpus is not something a text model would ever be trained on.

Real-data check (5 MB slice, seconds, no GPU):

    shards 3  tokens 1,184,111  tokens/byte 0.2368  vocab 8192 (uint16)
    batch (4, 128), ids 259..8120, targets shifted by one: True

0.2368 agrees with the 0.2381 (train tail) and 0.2358 (valid split) measured earlier, so the
shard pipeline and the tokenizer measurement agree on the same corpus.

Full-corpus sharding is one command and has NOT been run (minutes of tokenization):

    python -m trainer.data --corpus data/tinystories/TinyStories-train-dedup.txt \
        --tokenizer data/tokenizer/ts8k.model --out data/shards

Expected 381.1M tokens in 4 shards of 100M, about 762 MB on disk as uint16.

---

## Task T: ladder configs, batch sources, resume, and a micro run

Order given: small isolated things first, then everything that touches most paths, then a micro
experiment. Followed exactly.

### T1. The ladder is one object (small, isolated)

`trainer/configs.py` holds `MICRO` / `SMALL` / `REFERENCE` as `Rung(name, model, cost, train,
trust)`. Nothing downstream repeats four numbers, and each rung carries a written statement of
what it may be believed about.

| rung | params (cost) | torch params | body:embed | embed share | epoch integer | epoch torch |
|---|---:|---:|---:|---:|---:|---:|
| micro | 5,242,880 | 5,313,024 | 1.50 | 40.0% | 0.49 h | 2.91 h |
| small | 13,762,560 | 13,832,704 | 3.38 | 22.9% | 1.37 h | 8.13 h |
| reference | 29,360,128 | 29,639,680 | 6.00 | 14.3% | 2.85 h | 16.92 h |

`test_cost_model_and_torch_model_agree_exactly` pins the only legal difference between the two
config families: `ctx*d` learned positions + `layers*4*d` + `2*d` LayerNorm gains. 262,144 +
17,408 at the reference, which is exactly the gap found earlier. Any other discrepancy now fails.

The body:embed ratio is the transfer argument in numbers. Micro's embedding is 40% of parameters
against 14% at the reference, so a micro result about the transformer body is measured in a
different regime, while a micro result about the tokenizer is measured in an amplified one.
`ffn = 4*d` is held constant across the ladder so depth is not confounded with width.

Cost of the whole ladder: 4.71 h of integer epochs, about 28 h in torch. An error caught at
micro costs 3 minutes; the same error at the reference costs 17 hours.

### T2. Batch sources, single loss path, resumable state (touches most paths)

Three seams were consolidated:

1. `trainer/sources.py` - `TensorSource` (flat tensor, torch generator) and `ShardSource`
   (memmap, numpy generator) behind one `next_batch(batch_size, seq_len)`. `as_source` accepts a
   tensor, a `Shards` set, or a source. The loop no longer knows where tokens live.
   `sample_batch` moved here from `loop.py`: it is a data concern, and moving it removed the
   import cycle.
2. `TinyLM.loss(out, targets)` is the single loss path. Choosing a loss by head type at the call
   site was a footgun: pairing a flat cross entropy with a factorized head trains a different
   distribution and raises nothing.
3. Checkpoints carry the source RNG state. A resumed run that re-seeds its data order is not the
   same run, and the loss curve will not reproduce.

Writing the resume test found three real defects in `run()`, none of which any existing test
could see:

| defect | consequence | fix |
|---|---|---|
| no `start_step` | resumed run restarted `lr_at(0)` | `start_step` advances the schedule |
| `total_steps` served as both horizon and count | a resumed run shortened the cosine curve | horizon is absolute, `steps` limits the call |
| `run()` built its own optimizer | caller's restored AdamW moments were discarded | `opt=` parameter |

Symptom that led to each: losses matched for the first resumed step and then drifted. The first
two were schedule bugs (0.9% loss error by eight steps), the third was silent state loss.

`test_resume_reproduces_the_remaining_steps_exactly` now asserts the property directly: 3 steps,
save, restore into a fresh model and optimizer, run 5 more, and the eight losses equal the eight
of an uninterrupted run to 1e-6.

### T3. Micro on real data, and what it exposed

Pipeline check on real corpus, 24 MB slice of the deduplicated train split:

```
shards 1, tokens 5,740,189, tokens/byte 0.2392, vocab 8192 (uint16)
```

0.2392 against the recorded 0.2391 for the deduped corpus. The tokenizer, sharding and batching
path agrees with the measurement to four digits.

Micro, 120 steps (b16 x s256 = 491,520 tokens), GPU, deterministic:

```
loss 9.0526 -> 4.2625      45,924 tok/s
```

`ln(8192) = 9.01`, so step 0 starts at chance, as it must. 45,924 tok/s against the reference
model's measured 6,281 tok/s.

### Trap 22: GPU float training is not reproducible, and the noise is bigger than the screen

The first attempt to verify resume by comparing a split run against an uninterrupted one failed
at step 40 - in the FIRST leg, before any checkpoint was involved. Two identical invocations of
the same command, same seed, same shards:

```
run 1: 5.6621   run 2: 5.6551      (step 40, printed to 4 dp)
```

CPU repeats are bit-identical; GPU repeats are not. Measured spread over three identical 60-step
runs, full precision:

```
5.1043214798
5.1035399437
5.0707769394      spread 0.0335 (0.66%)
```

Cause is reduction order in floating point, amplified by 60 steps of training. This is larger
than the 0.02 tolerance the I6 quality screen was going to use, so that screen would have been
deciding on cuBLAS scheduling rather than on dW precision.

Mitigation, measured:

```
torch.use_deterministic_algorithms(True) + CUBLAS_WORKSPACE_CONFIG=:4096:8
    run 1: 5.0952062607
    run 2: 5.0952062607      bit-identical
cost: 45,924 vs 47,980 tok/s = 4.3% slower
```

Determinism is now the default in `trainer/train.py`; `--no-deterministic` opts out. With it on,
the split-versus-full comparison on real shards is exact: 12/12 logged losses identical.

Consequence for the plan: any GPU comparison whose expected effect is below the measured noise
floor must run deterministic, and the noise floor must be re-measured per configuration, since it
grows with step count. The integer path has an unplanned advantage here: int32 accumulation is
associative, so the dp4a GEMMs are bit-exact by construction (I3/I4/I6 already assert this),
which makes integer training MORE reproducible than the float reference it replaces.

### T4. Entry point

`python -m trainer.train --rung micro|small|reference --shards DIR --steps N [--until M]
[--resume CK] [--save CK] [--no-deterministic]`. Device comes from `next(model.parameters())`
via `.to(dev)` on the model, not from config (Trap 17).

### State after T

112 tests, 0 lint findings. New files: `trainer/configs.py`, `trainer/sources.py`,
`trainer/train.py`, `tests/test_configs.py` (6), `tests/test_sources.py` (10).

Order of work still to follow: shared paths are now done, so the next step is the micro
experiment that this entry point makes cheap, and only then anything on the reference rung.

### T5. Correction to Trap 22: the noise is path-dependent, and the fix is library-level

Asking whether the fix was real exposed two things worth keeping.

First, the noise does not appear on every path. Measured on the same machine, same rung, same
step counts, with determinism OFF:

| path | steps | final losses | outcome |
|---|---:|---|---|
| memmapped shards | 60 | 5.0717 / 5.0448 / 5.0288 / 5.0947 | spread 0.066 |
| memmapped shards | 200 | 3.9926 / 3.9546 / 3.9608 | spread 0.038 |
| flat tensor | 60 | 4.4121022224 x3 | identical |

The first version of the determinism test used the flat-tensor path and therefore had NO POWER:
it passed with the bug present. A reproducibility test must run on the path that reproduces the
problem, which is the shard path (batches arrive through torch.from_numpy over memmaps). The
mechanism is most likely pointer alignment driving a different kernel or reduction order; that is
a hypothesis, not a measurement, and is not needed for the mitigation.

With determinism ON, on the shard path: 60 steps gave 5.0801 x4 and 200 steps 3.9846 x3, both
bit-identical. The deterministic value sits inside the noisy band, as it should.

Second, the fix was only in the CLI, so any library caller of run() kept the noise. It now lives
in trainer/determinism.py, sets CUBLAS_WORKSPACE_CONFIG at import time, and run() warns when it is
trained on CUDA with determinism off. Enabling late (CUDA context created first) was also
verified: 5.0952062607 x3.

Cost of the fix, measured: 45,924 vs 47,980 tok/s on the micro rung, 4.3%.

Tests: tests/test_determinism.py (4), the reproducibility one deliberately on the shard path,
plus a test that the warning fires.

## Task N: the noise floor, and why micro cannot settle quality

Measured with determinism on, so every repeat of one seed is bit-identical and what is left is
genuine seed spread. Micro rung, shard path, loss averaged over the last 50 steps.

### N1. Seed spread does not shrink with training, and the metric was not the problem

| steps | tokens | metric | mean | std | spread |
|---:|---:|---|---:|---:|---:|
| 500 | 2.05M | final batch | 3.4817 | 0.3186 | 0.8740 |
| 500 | 2.05M | last-50 mean | 3.4801 | 0.2651 | 0.6653 |
| 500 | 2.05M | held-out eval | 3.4904 | 0.2636 | 0.6446 |
| 2000 | 8.19M | final batch | 2.5848 | 0.3014 | 0.7046 |
| 2000 | 8.19M | last-50 mean | 2.5539 | 0.3128 | 0.7294 |

Held-out evaluation on the decontaminated valid split bought **1.0x** variance reduction. That
kills the hypothesis that the spread was batch noise: the seeds genuinely land at different model
qualities. The absence of a train/held-out gap (3.480 vs 3.490) is the one reassuring part - the
model is not memorising the probe slice.

Four times more training did not help either (0.2651 -> 0.3128). At this size and horizon the
seeds differ in how fast they descend, not in where they converge to.

### N2. Pairing seeds does not rescue the design

bench/sensitivity.py compares two arms that differ only in learning rate, with identical model
seed and identical data seed:

| perturbation | mean diff | paired std | unpaired std | paired/unpaired | MDD at 2 sigma, n=5 |
|---|---:|---:|---:|---:|---:|
| lr x0.90 | -0.1165 | 0.3762 | 0.2297 | 1.64 | 0.3365 |
| lr x0.99 | -0.1687 | 0.2702 | 0.2045 | 1.32 | 0.2416 |

Pairing made it WORSE both times, because the seed-by-treatment interaction dominates at this
horizon (one seed moved +0.471 where the others moved negative). Common random numbers only pay
when trajectories stay close, and 500 chaotic steps do not.

### N3. What this means for the ladder and for the I6 screen

A 10% learning-rate change, a large and real intervention, produces a mean difference of -0.117
against a 2-sigma resolution of 0.337. The design cannot see it. The 0.02 tolerance the I6 quality
screen was going to use is roughly one fifteenth of the resolvable effect at this rung.

Consequences, all of them changes to the plan rather than to the code:

1. Micro is now trusted for pipeline, checkpoints, resume, tokenizer/vocab, and gross errors above
   roughly 0.3 loss. It is NOT trusted for any fine quality comparison. The rung's trust string
   says exactly that, so the caveat travels with the config.
2. The I6 screen cannot be run at micro with 5 seeds. Either more seeds or a larger rung.
   Resolution scales as 1/sqrt(n): n=20 gives about 0.12 at micro, n=80 about 0.06. The small rung
   costs 4.2x more per token than micro but has more parameters to show a precision effect.
3. Any threshold for a screen has to be derived from a measured MDD on the same rung, step count
   and seed count. A threshold chosen before the measurement (0.02) was 15x too fine.

### N4. Reported cost, including a mistake

The sensitivity run took far longer than predicted because a previous measurement chain was still
running: two trainers on one 4 GB GPU. That is a scheduling error, not a property of the code.
Rule adopted: one GPU job at a time, tracked by log file, and the next job only starts when the
previous log ends.

Measured per-run cost at micro, 500 steps: about 45 s. Sensitivity as run (2 deltas x 5 seeds x
2 arms = 20 runs): about 15 min, doubled under contention.

New files: bench/noise_floor.py, bench/sensitivity.py, trainer/eval.py, logs/*.json.

## Task W: wiring the integer GEMMs into a callable path

### W1. One source of truth, not a copy

`trainer/csrc/intgemm.cu` includes the three standalone measurement programs with
`INTGEMM_NO_MAIN` defined. The library therefore runs the exact same kernel text that
tests/test_gemm_*.py verify against an exact CPU integer replay. Copying kernels into a library
file is how a verified path and a shipped path drift apart.

Refactor needed to make that legal:

| change | files | reason |
|---|---|---|
| `launch` renamed `launch_fwd` / `launch_dw` / `launch_dx`, made non-static | 3 | three identical `static launch` symbols in one translation unit |
| `decode_code` -> `decode_code_dx` | gemm_dx.cu | second identical static inline |
| `int main` wrapped in `#ifndef INTGEMM_NO_MAIN` | 3 | exclude the driver, keep the kernel |
| 5 call sites in the drivers updated | 3 | the rename broke them (caught by compiling) |

Build: `nvcc -O3 -std=c++17 -shared -o trainer/csrc/intgemm.dll trainer/csrc/intgemm.cu`

Note: `-Xcompiler "/MD"` cannot be passed through Git Bash (it rewrites the path), and it is not
needed. Dropping it is the whole fix.

### W2. C ABI and Python side

`trainer/intops.py` (ctypes) exposes forward, dw, dx. Each wrapper allocates, copies in, launches,
synchronises and copies out, and returns a nonzero code on failure so the Python side raises with
the CUDA error text. Host-pointer transfers are deliberate: the question here is whether the wired
path computes the same integers, not how fast it is. Pipelining is a later optimisation.

`tests/test_intops.py` (7 tests) compares every GEMM against a numpy int32 replay at three shapes
including odd sizes (37x91, K=388), with scales set to 1.0 so the float output is the exact
integer value. Result: bit-exact for all three.

### W3. A contract mismatch the bit-exact test caught

The first `dw` API took channel-major operands, `(M,T)` and `(N,T)`. The kernel's contract, stated
in its header, is token-major: `dOut (T,M)`, `act (T,N)`, reduction over T. My wrapper and my test
agreed with each other and both disagreed with the kernel, so the test failed with a large nonzero
difference rather than a subtle one. Fixed in the wrapper signature and the docstring.

This is the third time a wrong contract was caught by exact comparison rather than by reasoning
(see the dX transpose in I4). The pattern is worth keeping: compare integers, never trust an
argument about layout.

### W4. train/intlinear.py: the forward seam

`IntLinear(weight)` quantises the weight to ternary codes plus per-row gamma, then `forward(x)`
quantises activations per token, calls the integer GEMM and returns float32. `bits` reports the
2-bit storage.

Two measured error sources, deliberately separated by the tests:

| source | measurement | meaning |
|---|---|---|
| activation int8 only, weights exactly representable | relative L2 **0.0075** | the price of the forward pass on a ternary model |
| weight ternarisation of untrained Gaussian weights | relative L2 **0.51**, per-element reconstruction 0.33-0.51 | ternary does not approximate a random float matrix; this is why training must quantise from step 0 |

### W5. Finding: zeros deflate the derived scale

The canonical quantiser sets gamma = mean|w| per row. For a ternary row with a fraction z of
factor f = 1 - z of its weight norm. Measured with a third of the entries zero: gamma comes back at
mean|q| = 0.667 of the original, and reconstruction error equals 1 - 0.667 = 0.333. The codes
survive exactly; only the scale moves.

Consequence, and it is a plan change: **a sparse ternary export must carry the trained gamma, never
recompute it from the exported weights.** Recomputation silently scales such a row by
mean|q|. `test_zeros_deflate_the_derived_scale` pins the arithmetic.

### W6. Verification

- Standalone programs still bit-exact and still meet their throughput gates after the rename:
  tests/test_gemm_dp4a.py, test_gemm_dw.py, test_gemm_dx.py all pass (22 tests with intops).
- Library path bit-exact against numpy int32 replay for forward, dW and dX.
- `IntLinear` forward: deterministic bit-for-bit, 0.0075 relative L2 with exactly representable
  weights, and it refuses a mismatched input width.
- New: trainer/csrc/intgemm.cu, trainer/intops.py, trainer/intlinear.py, tests/test_intops.py (7),
  tests/test_intlinear.py (9).

Not done yet, and not implied by the above: dW and dX are callable but no training step uses them
yet. The next step is that step loop, then the I6 screen it unblocks.

## Task X: the integer training step

`trainer/intlayer.py`: a linear layer whose forward, dX and dW all run through the dp4a library.
The float32 matrix is a latent copy, re-quantised after every update, with the straight-through
estimator supplying the gradient (quantise-after-training is ruled out by the 0.51 measurement in
W4).

### X1. What the tests establish

| test | result |
|---|---|
| integer dW vs autograd dW, dense ternary weights | cosine > 0.9 (passes) |
| integer dX vs autograd dX, dense ternary weights | cosine > 0.9 (passes) |
| one STE step lowers that layer's loss | passes |
| 40 integer SGD steps fit a target | loss falls **6.1x** at lr 0.5 |
| codes and scales re-derived after each step | passes, and codes_t stays `pack(q.T)` of the same quantisation |
| latent weights stay finite over 30 steps | passes at lr 1.0 |

### X2. A test that looked like a bug and was not

The first dX comparison gave cosine **0.888** against autograd. Isolating the two effects:

```
dy @ W            vs (dy * gamma) @ q   ->  rel 0.510      (ternarisation of an untrained weight)
integer dX        vs (dy * gamma) @ q   ->  rel 0.0066     (dout quantisation)
dout quantisation error                 ->  rel 0.0065
```

The integer backward is accurate to 0.66%, which is exactly the quantisation error of dOut. The
0.888 came from comparing against a float matrix that ternary cannot represent. The tests now use
dense ternary weights for direction checks, and the untrained case stays documented separately in
tests/test_intlinear.py. Keeping these two questions apart is the difference between "the wiring is
wrong" and "the quantiser is lossy", and they have different fixes.

### X3. Recorded limit: raw SGD on this layer is not forgiving

40 steps, measured: lr 0.5 -> 6.1x loss reduction, lr 1.0 -> 5.6x, lr 2.0 -> 3.2x, lr 4.0 ->
diverges. The layer is the primitive; AdamW is the optimiser, and the step-size sensitivity belongs
to whoever drives it. `step()` now raises FloatingPointError when the latent weights go non-finite,
because quantising NaN produces garbage codes silently - a diverged run must stop, not continue
with meaningless ternary weights.

### X4. State

New: trainer/intlayer.py, tests/test_intlayer.py (7). Suite: 143 tests, 0 lint findings.

Not done: no multi-layer integer model yet, no attention on the integer path, no AdamW over an
integer model. The single layer is verified; stacking it is the next step, and the I6 screen is
what follows that.

## Task Y: a stacked integer model on real tokens

`trainer/intmlp.py`: embedding -> IntLinear -> ReLU -> IntLinear -> ReLU -> IntLinear -> softmax,
with AdamW over the latent float weights and `refresh()` after every step. Attention is absent; the
point of this task was gradients through several integer GEMMs, not a transformer claim.

Trainer: trainer/intmlp.py. Experiment: bench/int_train.py (both models see identical batches).

### Y1. It trains, on real data

200 steps, 8x64 tokens, lr 1e-3, vocab 8192, d 64, shards from the real deduped corpus:

| step | integer | float reference |
|---:|---:|---:|
| 0 | 9.0270 | 9.0013 |
| 40 | 8.8305 | 6.9687 |
| 80 | 7.5394 | 5.7065 |
| 120 | 6.4863 | 5.6207 |
| 160 | 6.1404 | 5.2113 |
| last-20 mean | **6.7138** | **5.3707** |

Gap at the end: +1.3431. Single seed each, against a measured seed spread larger than that gap, so
the number is an arithmetic check and NOT a quality result. It is not evidence that ternary costs
1.34 loss.

### Y2. Throughput on the wired path, and why it is not the schedule

| path | tok/s | ms/step |
|---|---:|---:|
| integer (numpy + DLL, host transfers) | 2,555 | 200 |
| torch float32 | 13,775 | 37 |

The integer path is **5.4x slower** than float here. This is expected and is not a contradiction of
the 2.85 h/epoch projection: that projection assumes kernels driven from device memory with no
per-GEMM host round trip, which is what this path deliberately does not do. It exists to prove the
arithmetic end to end on real data. Anyone quoting the schedule from this number would be wrong by
an order of magnitude in the wrong direction, so it is written down.

### Y3. The step size does not just need tuning, it is load-bearing

200 steps, integer path, four learning rates:

| lr | last-20 mean | first-5 mean |
|---:|---:|---:|
| 1e-3 | **6.7138** | 9.0223 |
| 3e-3 | 10.2108 | 9.0051 |
| 1e-2 | 9.8870 | 8.9358 |
| 3e-2 | 10.0396 | 8.4468 |

Larger steps do not merely converge less well: from 3e-3 upward the run ends ABOVE its starting
loss. The usable band on this implementation is narrow at the bottom end only.

Current explanation, labelled as a hypothesis because it is not isolated yet: `refresh()` recomputes
gamma = mean|w| after every update, so the quantised weights move discontinuously - a step that
changes w by a little can flip a code, and the same step changes gamma, which rescales an entire
output channel. Nothing clips gradients, and there is no warmup.

### Y4. Decision this forces: gamma is a parameter, not a derived quantity

Two independent measurements now say the derived gamma is the wrong choice:

1. W5: a sparse ternary row reconstructs at gamma * mean|q|, a 33% scale error, so an exported model
   must carry gamma rather than recompute it.
2. Y3: recomputing gamma inside the loop rescales a whole output channel each step, which is the
   most likely reason the stable learning-rate band is so narrow.

So the next change is to make gamma a learned per-channel parameter (BitNet-v1 style), updated by
its own gradient, with w -> codes only. That is a change to IntLinear, not to the training loop, and
it also removes the recomputation from `refresh()`.

### Y5. Verification

tests/test_intmlp.py (7):
- loss falls on a stacked integer model;
- every parameter receives a gradient (a layer that is never updated still lets the loss fall, so
  this has to be checked per parameter);
- embedding gradient direction vs torch on exactly-representable weights (cosine > 0.8);
- `after_step` rebuilds codes;
- Param aliases the layer buffer (a copy would silently freeze the model);
- divergence raises instead of quantising NaN;
- AdamW does not decay 1-D parameters.

Same lesson as W4 and X2, now for a third time: a comparison against a float reference must use
weights the quantiser reproduces exactly, or it measures the quantiser instead of the code under
test. The first version of the embedding-gradient test reported cosine 0.45 for that reason alone.

Suite: 150 tests, 0 lint findings. Files: trainer/intmlp.py, bench/int_train.py,
tests/test_intmlp.py.

## Task Z: the hybrid split, measured — and a drift corrected

The user asked whether hybrid training was settled. It was, and the implementation had drifted from
it: plan line 107 says `dgrad` is integer and `wgrad` runs on the float pipe, and line 174 adds a
test that asserts the pipe split. `IntLinear` had been computing dW with dp4a, which is the cheaper
alternative, not the design. Both modes now exist as `dw_mode="float"` (the design) and
`dw_mode="int"` (the alternative), so the difference is measured rather than argued.

### Z1. On real data, at stack scale (200 steps, 8x64 tokens, vocab 8192, d 64)

| wgrad mode | lr 1e-3 | lr 3e-3 | lr 1e-2 |
|---|---:|---:|---:|
| integer | **6.7138** | 10.2108 | 9.8870 |
| float (hybrid) | 5.6058 | 5.2930 | **5.2673** |

Torch float32 reference on the same batches at lr 1e-3: 5.3707.

Three things follow.

1. Integer wgrad is not rescued by tuning. Its best point is the smallest learning rate tried, and
   every larger step ends worse. The float-wgrad run improves monotonically and reaches 5.2673, i.e.
   below the float reference's own 5.3707 at its untuned lr.
2. The gap between the two modes at stack scale is 1.44 loss (6.71 vs 5.27), which is larger than
   the int-versus-torch gap measured earlier (1.34). So the earlier number was mostly wgrad
   precision, not the forward quantisation.
3. This confirms the settled design from the other direction: it is not that integer wgrad is 1.44
   worse in a floor sense, it is that an int8 gradient quantises the exact quantity the optimiser
   consumes, and AdamW amplifies that noise.

### Z2. Layer-level corroboration

On a single layer with a target (40 SGD steps), integer wgrad peaks at lr 0.5 with a 6.1x loss
reduction and diverges at 4.0, while float wgrad improves monotonically to 4.0 with 6.4x. And on
identical weights and inputs, dW cosine against autograd is > 0.99 for float wgrad versus > 0.9 for
integer wgrad. Both facts are pinned by tests.

### Z3. Throughput note that must not be over-read

In this prototype float wgrad is also FASTER (about 3,300 tok/s versus 1,800-2,500) because it goes
through numpy BLAS instead of a host round trip to the integer DLL. That is an artifact of the
prototype, not a GPU result. On the GPU the reason to put wgrad on the float pipe is precision; the
prototype's timing says nothing about the 9.31 T-MAC/s or 9.31 TFLOP/s rates.

### Z4. The schedule consequence, stated plainly

The plan's headline 2.85 h/epoch (26.9 us/token) assumed integer wgrad. With wgrad on the float
pipe, the arithmetic becomes:

| configuration | step time | epoch on 381M tokens |
|---|---:|---:|
| integer wgrad (quality now rejected) | 26.9 us | 2.85 h |
| float wgrad, sequential | 62.9 us | 6.66 h |
| both pipes co-resident (18.6 T-ops/s) | ~as projected by I8 | ~2.85 h if I8 wins |

So adopting the design that the quality measurement supports costs 6.66 h/epoch UNLESS co-residency
actually delivers. That makes Task I8 the load-bearing experiment in the whole plan, and its
pre-registered rule (adopt co-residency only if it beats fused by >= 25% and improves paired step
time by >= 10%) now decides between 6.66 h and roughly 2.85 h per epoch rather than between two
nice-to-haves.

18.6 T-ops/s stays labelled as the hardware ceiling, not as an adopted rate, until I8 runs.

### Z5. State

Suite: 152 tests, 0 lint findings. Changed: trainer/intlayer.py (dw_mode, float wgrad using the true
float activation, backward refuses to run without a forward), trainer/intmlp.py (dw_mode passed
through), tests/test_intlayer.py (mode-aware, plus a test that float wgrad tracks autograd better
than integer wgrad).

## Task I8: fused versus co-resident, measured — and the 18.6 figure resolved

Files: trainer/csrc/hybrid_sched.cu (both schedules, exact CPU replay before any rate is reported),
bench/hybrid.py (parse + accounting + the plan's decision rule in code), tests/test_hybrid.py (6).

### I8.1 Two schedules, one device

100000 iterations, 5 reps, every int32 stream replayed exactly on the CPU (`OK` for int-only, fused
and co-resident). Rates below are from a clock-independent comparison; absolute rates moved with the
clock, which is why they are quoted on the configuration that reached the recorded ceilings.

| config | int only | fp16 only | fused | co-resident | overlap |
|---|---:|---:|---:|---:|---:|
| 256 thr, 4 bps | 9.56 | 4.72 | 13.00 (12.6 MAC) | 12.95 | 1.87x |
| 512 thr, 2 bps | 9.41 | 4.72 | 13.05 (13.1 MAC) | 13.11 | 1.83x |
| 128 thr, 8 bps | 7.55 | 3.73 | 12.18 | 11.44 | 2.13x |
| 512 thr, 4 bps | 9.58 | 4.70 | 13.17 | 9.26 | 1.55x |

### I8.2 The 18.6 T-ops/s figure is a mixed-unit sum, not a MAC rate

`dp4a` is 4 MACs per instruction. `hfma2` is 2 MACs per instruction, which is 4 FLOPs under the
2-FLOPs-per-MAC convention used when the plan quotes "packed fp16, 9.45 TFLOP/s". So:

| quantity | plan's unit (fp as FLOPs) | MAC-only |
|---|---:|---:|
| int8 dp4a ceiling | 9.66 T-MAC/s | 9.66 |
| packed fp16 ceiling | 9.45 TFLOP/s | **4.72** |
| both pipes, fused | — | 13.1 |
| both pipes, co-resident | **18.63** (recorded) | **13.1** |
| both pipes, co-resident (this run) | 17.5 | 13.1 |

Measured fp16 alone is 4.72 T-MAC/s = 9.44 TFLOP/s, which reproduces the recorded 9.45 exactly and
therefore confirms the unit reading: the fp16 half of "18.6" was counted at twice the MAC
convention of the int half. Reproduced here in that same mixed unit, co-residency gives 17.4-17.5
T-ops/s, i.e. the 18.63 figure IS reproducible - as a mixed-unit sum, not as an arithmetic rate.
No schedule on this device exceeded **13.1 T-MAC/s**.

### I8.3 The two gates disagree, and the plan's gate grades the wrong quantity

| metric | measured | gate | result |
|---|---:|---:|---|
| combined ops, co-resident vs fused | +0.5% | >= +25% | **FAIL** |
| wall time for the same work | +85.6% (1.83x overlap) | >= +10% | **PASS** |

Co-residency does not create throughput: 13.05 versus 13.11 T-MAC/s is a tie within noise, because
both schedules draw on the same power budget (measured core clock fell to 458-930 MHz under
saturation and reached 1854 MHz only in the 512/2 configuration). What co-residency does give is
overlap in TIME: two half-occupancy kernels finish in 1.5-2.2x the time of one.

That is the effect a training step can use, and it is invisible to a "+25% combined ops" gate,
because combined ops is a hardware property that does not move. The gate as written would reject
the only real benefit and, taken literally, would also have been satisfiable only by a measurement
error.

**Decision, stated against the pre-registered rule:** the rule requires both gates, so co-residency
is NOT adopted on an arithmetic-throughput claim. It IS adopted for the training step on the
wall-time criterion (1.8x overlap clears the 10% gate by a wide margin), with the corrected
expectation that the machine's arithmetic ceiling is ~13.1 T-MAC/s rather than 18.6 T-ops/s. The
plan's I8 gate is superseded by a wall-time gate, and the ceiling table now carries both unit
conventions so the two cannot be added again.

### I8.4 What this does to the schedule

| configuration | step time | epoch on 381M tokens |
|---|---:|---:|
| integer wgrad, no overlap (rejected on quality) | 26.9 us | 2.85 h |
| float wgrad, strictly serial | 62.9 us | 6.66 h |
| float wgrad overlapped with int GEMMs, 1.8x | ~47 us | ~5.0 h |
| float wgrad fully hidden | ~36 us | ~3.8 h |

These are projections from the plan's rates, not measurements of a device-memory training loop, and
are labelled as such. They replace "18.6 T-ops/s, therefore 2.85 h" with a measured range of
**5.0 h/epoch**, bounded below by 3.8 h only if the float wgrad disappears entirely behind the
integer work.

### I8.5 Three bugs this task found in its own measurement code

1. **Rates 40% low** because the build lacked `-arch=native` (the verified tier binaries had it) and
   the loops were not unrolled. Symptom: fp16 reported 3.65 T-MAC/s instead of 4.72.
2. **A 27x "overlap factor"** from timing two streams with events recorded on the default stream,
   which captured no work at all. Fixed by per-stream events and taking the later of the two.
3. **A 374 MHz "measured clock"** from pairing cycles from one launch with the average milliseconds
   of five different launches. Fixed by timing the instrumented launch alone.

Each was caught by a check rather than by inspection: the replay lines, the serial-sum comparison
and the clock/rate consistency respectively. The first version of this task reported all three
numbers confidently.

### I8.6 Clock and noise, recorded so nobody quotes one run

Measured core clock across runs: 458, 764, 927, 934, 1528, 1854 MHz. The GPU throttles hard under
ALU saturation and the host is shared. Absolute rates vary by ~25% run to run; the fp16/int pipe
ratio stays at 0.48-0.50, which is why the live test gates on the ratio and uses a median of three.

Suite: 158 tests, 0 lint findings. `ruff` now excludes trainer/csrc, where the .cu files are not
Python.

## Task I8b: the float wgrad kernel, and the overlap that is not there

Task Z said wgrad must run on the float pipe. That kernel did not exist. It does now, and the step
cost is measured rather than projected.

Files: trainer/csrc/gemm_dw_f32.cu (fp32 wgrad GEMM, token-major operands, stream-aware),
trainer/csrc/intgemm.cu (`intgemm_bench_pair`: both GEMMs device-resident, serial or two streams),
trainer/intops.py (`bench_pair`), bench/step_overlap.py, tests/test_intops.py (+1).

### I8b.1 The kernel

Verified against a direct CPU dot product: worst relative error 1.2e-05 over 64 sampled elements,
0 spills, 64 registers.

| attempt | change | rate |
|---|---|---:|
| 1 | 64x64 tile, column-major shared | 0.76 T-MAC/s |
| 2 | 128x128 tile, 8x8 register block | 0.59 (236 B spills) |
| 3 | 128x64, k-major shared, float4 loads | 0.70 |
| 4 | 64x64, k-major, float4 loads | **0.98** |

The 1/sqrt(tile) pattern is not a tiling defect: torch's own fp32 training loop measures 0.939
T-MAC/s on this device, i.e. the same rate from an unrelated implementation. fp32 GEMM on this GPU
tops out near 1 T-MAC/s for these shapes, against a 4.35 T-MAC/s instruction-issue ceiling. The
gap belongs to the workload, not to this kernel.

### I8b.2 Real kernels overlap 1.06x, not the 1.8x the synthetic test showed

| pair | serial | two streams | gain | upper bound from work split |
|---|---:|---:|---:|---:|
| int 536.9M vs f32 536.9M MACs | 0.725 ms | 0.684 ms | +6.0% | +50% |
| int 536.9M vs f32 2147.5M MACs | 2.289 ms | 2.248 ms | +1.8% | +20% |

The synthetic microbenchmark reached 1.8x only by capping each kernel at half occupancy. At their
own occupancy the f32 kernel's blocks fill every SM and the integer kernel waits behind them. So
the 1.8x is a property of the capped experiment, not of the real kernels, and the earlier projection
of "~5.0 h/epoch via overlap" was wrong in the optimistic direction. Measured overlap recovers
about 6% of a balanced pair.

### I8b.3 The step cost, now measured end to end

| dW engine | step | epoch on 381.1M tokens |
|---|---:|---:|
| integer dp4a (quality rejected, 1.44 loss worse) | 26.9 us | 2.85 h |
| **float-pipe wgrad (the design)** | **51.3 us** | **5.43 h** |
| float wgrad, measured 1.06x overlap | 48.4 us | 5.12 h |
| bf16 through torch (previous projection) | 62.9 us | 6.66 h |

The float kernel also beats the bf16 projection on throughput (0.98 vs 0.73 T-MAC/s) while being
more precise than int8, so the hybrid split costs 5.4 h/epoch against 6.66 h, not the 2.85 h the
integer-wgrad design promised. The price of the 1.44-loss quality difference is roughly +90% epoch
time.

`trainer/cost_model.py` carries `RATES["dw_f32"] = 0.98e12` and `DW_RATES["dw_f32"]`, so this is
arithmetic in code with tests, not a paragraph.

### I8b.4 What this rules out

Co-residency as a schedule win is now dead twice over: it adds no arithmetic throughput (I8.3) and
the real kernels barely overlap (I8b.2). The remaining path to a shorter epoch is making the float
wgrad kernel itself faster, or accepting 5.4 h. Making it faster is bounded by the same ~1 T-MAC/s
fp32 wall that torch hits.

Suite: 159 tests, 0 lint findings.

## Task Y6: external check of the Y3 claim (correction)

Read the reference recipes instead of trusting my own reading of a 200-step run.

Sources: pytorch/ao PR #930 (BitNet b1.58 training); Microsoft, "The Era of 1-bit LLMs: Training
Tips, Code and FAQ"; microsoft/bitnet-b1.58-2B-4T model card.

1. **The reference training loop keeps the gradient path in float.** torchao fake-quantises weights
   and activations and applies the straight-through estimator to float master weights; weights use
   per-tensor absmean scaling, activations per-token absmax. So Task Z's float-wgrad decision was the
   reference recipe, and the integer-wgrad variant was the deviation I had drifted into. That part of
   Y stands and is now corroborated rather than merely measured.

2. **Y3's explanation is contradicted.** The BitNet authors report that 1-bit models are MORE stable
   than full-precision ones and tolerate a substantially HIGHER learning rate, with a two-stage
   schedule that is decayed midway through training. My "the usable learning-rate band is narrow at
   the bottom only" therefore describes this 200-step loop with no warmup, no clipping and a gamma
   recomputed every step - not the method. Y3's measurements stand as measurements of that loop; its
   conclusion about ternary training does not, and is withdrawn.

3. **The loss curve is S-shaped, and intermediate checkpoints do not predict the final loss.** A
   large part of the drop arrives late, often when the learning rate is decayed. Any screen that
   compares early checkpoints is measuring the flat part of the S. The I6 screen therefore has to
   compare at matched token counts past the decay point, or it will rank arms by noise.

4. BitNet 2B4T's architecture adds ReLU^2 in the FFN and a normalisation before each linear (SubLN),
   and uses no biases. Not adopted here; noted because it is the difference between my block and the
   reference one.

Consequence: before spending 3.3 h on the I6 screen, the training loop should be brought to the
reference recipe (warmup, clipping, higher peak learning rate, mid-run decay). Until then a measured
gap would be attributable to my optimiser rather than to quantisation.

## Task Y7: the gap survives the reference recipe, and grows

Prompted by Y6: if the 1.44-loss gap was my untuned loop, tuning it should shrink the gap. It did
not. 600 steps, 8x64 tokens, warmup 40, global-norm clip at 1.0, decay x0.1 at step 400. Each arm at
its own best peak LR (comparing at one shared LR would measure tuning, not precision).

| dw mode | peak lr | pre-decay | last-50 |
|---|---:|---:|---:|
| integer | 3e-3 | 10.91 | 9.73 |
| integer | 1e-2 | 9.46 | 8.44 |
| integer | 3e-2 | 8.48 | **7.69** |
| integer | 6e-2 | 8.05 | 7.92 |
| integer | 1e-1 | 7.75 | 8.11 |
| integer | 3e-1 | 7.98 | 8.64 |
| float | 3e-3 | 4.81 | 4.72 |
| float | 1e-2 | 4.73 | **4.58** |
| float | 3e-2 | 4.98 | 4.75 |
| float | 1e-1 | 6.35 | 6.10 |

Gap at each arm's best: **+3.11** (7.69 vs 4.58), against +1.44 measured under the flat schedule.
The recipe helped float (5.27 -> 4.58) more than integer (6.71 -> 7.69), so the earlier number
understated the cost of an int8 wgrad rather than overstating it.

### Y7.1 The reasoning that was wrong

I assumed a gap measured through an untuned loop was mostly the loop, and that tuning would shrink
it. Evidence against: both arms improved, and the gap widened. Replacement rule, now in AGENTS.md:
when comparing quantisation schemes, tune each arm independently and re-measure; a gap that widens
under better tuning is a property of the scheme, not of the optimiser.

### Y7.2 What it settles

The float-wgrad hybrid is not a marginal preference. Integer wgrad peaks 3.11 loss higher and its
usable learning-rate band sits an order of magnitude below the float one (3e-2 versus 1e-2 with a
different curvature), so it is also harder to drive. The 5.43 h/epoch cost of the float-pipe wgrad
stands, and the cheap 2.85 h integer alternative is rejected on quality with a wider margin than
before.

Also settled: the lr band is not narrow by nature. With warmup and clipping the integer arm was
still improving until 3e-2, an order of magnitude above the flat-schedule result. Y3's instability
was the missing schedule. Y3's numbers remain valid as measurements of a flat 200-step run.

Files: trainer/intmlp.py (`lr_schedule`, `clip_grad`, `AdamW.set_lr`), bench/recipe_ab.py,
tests/test_intmlp.py (+2). Suite: 161 tests, 0 lint findings.

## Task H2: the handle API, and why 180x was really two copies

`intgemm_bench_pair` measured one forward GEMM at 512 x 8192, K=64 as 11.65 ms against 0.065 ms of
compute. That is 0.55% efficiency, and it came from three things, in order: a `cudaMalloc`/`cudaFree`
pair per call, pageable PCIe transfers of the 16 MB float output, and a second host-to-host copy of
that output into a numpy array at 1.9 GB/s (8.3 ms on its own).

Files: trainer/csrc/inttrain.cu (handle, page-locked staging, device-side quantisation),
trainer/intdev.py (`DeviceLayer`), bench/step_v2.py, tests/test_intdev.py (6).

### H2.1 What each change bought

| stage | forward | backward |
|---|---:|---:|
| per-call entry points | 16.72 ms | 40.63 ms |
| handle, persistent buffers + pinned staging | 10.77 ms | 40.63 ms |
| + zero-copy view of the pinned output | **1.96 ms** | 40.63 ms |
| + on-device quantisation of dOut | 1.96 ms | **5.57 ms** |

Result unchanged bit-for-bit against the per-call path: `max rel 0.00e+00`.

The zero-copy change and the device quantiser were both found by measuring a component, not by
reasoning: 8.3 ms for a numpy-to-numpy copy of 16 MB, and 37.7 ms for `quantize_acts` on the same
matrix, against 0.15 ms of GEMM behind it.

### H2.2 The step, measured end to end

512 tokens per step, d=64, vocab 8192, three projection layers:

| component | ms |
|---|---:|
| forward | 3.20 |
| backward (dX + dW) | 6.76 |
| optimiser + weight refresh | 60.52 |
| host softmax over the 16 MB logits | 29.46 |
| **step** | **99.94** -> **5,123 tok/s** |

Baseline was 178 ms and 2,555 tok/s, so this is 2.0x. The GEMMs are now 10 ms of the 100 ms: the
bottleneck moved, it did not disappear.

### H2.3 What is now the bottleneck, with numbers

1. **numpy AdamW plus a full weight re-upload each step: 60.5 ms.** ~1.05M parameters, updated in
   numpy and then re-packed into ternary codes with `pack_ternary_dx` before being uploaded again.
2. **Host softmax over the logits: 29.5 ms**, and that is only the `exp`/sum part of cross-entropy.

Both are host-side numeric work on large matrices, the same class of problem as the quantiser that
H2 removed. Next: device-side softmax/CE returning a scalar loss, then a vectorised or device AdamW.

### H2.4 A bug the API found

`il_backward_f32` staged M per-token scales into the gamma buffer, which is sized for N floats. With
M > N that overran a pinned host allocation and returned `invalid argument`. It surfaced because
every exported function returns a code and `DeviceLayer` raises on it. Also added: `il_forward`
refuses to run before `il_set_weights` (`rc=7`), because `cudaMalloc` does not promise zeros and an
unweighted handle had been producing a plausible-looking array.

Suite: 167 tests, 0 lint findings.

## Task H3: the whole step on the device, and the verdict reverses

H2 left the step at 99.9 ms with the GEMMs at 10 ms of it: cross-entropy on the host (29.5 ms) and
numpy AdamW plus a ternary re-pack (60.5 ms). H3 moves every one of those onto the device.

Files: trainer/csrc/intchain.cu (ReLU, ternary pack from fp32, AdamW, softmax+NLL), the device chain
entry points in trainer/csrc/inttrain.cu, trainer/devmlp.py, bench/mlp_device.py,
tests/test_devchain.py (8).

Only the batch of activations goes in and one float loss comes out. Weights, codes, both code
layouts, AdamW moments, activations, masks and gradients stay resident.

### H3.1 Correctness before speed

| check | result |
|---|---|
| device ternary pack vs `q158`, both layouts, 4 shapes | bit-exact |
| entries flipped by the kernel's gamma vs numpy's | 0.000% |
| softmax + NLL loss vs numpy | rel 9.9e-08 |
| dLogits vs `softmax - onehot` | 1.1e-08 |
| 150 steps on a fixed batch, lr 1e-2 | 4.173 -> 0.824 |

### H3.2 Four bugs, all of which would have looked like "the model just trains slowly"

1. **The transposed pack invented its own row scale.** `pack_ternary_dx` reuses gamma of the
   ORIGINAL row; a fresh mean over the transposed row quantises to different signs, so dX would use
   different weights than the forward pass.
2. **Reading a block's own global write back for the scale** produced wrong codes for K=512 from
   thread 8 onward, while K=64 was fine. Staging through shared memory fixed it, which is why the
   transposed kernel had been correct at every size.
3. **`DeviceMLP` initialised through the host `set_weights`**, leaving the fp32 master buffer
   uninitialised; `il_apply` then repacked the codes from that memory and destroyed the weights. The
   loss sat at ln(vocab) and moved 0.4% in 40 steps. Fixed with `il_load_f32`, which packs on device.
4. **`close()` freed scratch without nulling it**, so `__del__` freed it again and left a CUDA error
   that made later transfers fail with `invalid argument`.

### H3.3 The measurement that reverses the earlier verdict

512 tokens, d=512, 2 hidden layers, vocab 8192, 7.25 G-MAC per step (forward + dX + dW):

| | ms/step | tok/s | T-MAC/s |
|---|---:|---:|---:|
| integer, device-resident | **5.56** | **92,000** | **1.29** |
| torch fp32 | 8.88-9.39 | 55,000 | 0.82 |
| torch fp32 single GEMM reference | 2.10 for one head GEMM | | 1.02 |

So the device loop is **1.57x faster than torch fp32** on identical shapes. The prototype's 26x
deficit at the toy shape was entirely host plumbing: at the same shapes the integer arithmetic was
never the problem. Note the shape dependence - the toy rung (d=64) still favours torch, because there
every GEMM is microseconds and torch's launch path is leaner than a ctypes call plus a transfer.

The earlier "0.48 T-MAC/s at best" figure came from a bench whose timer was not synchronised: the
last call's kernels were still queued, which also produced a torch rate of 2.579 T-MAC/s, above this
card's fp32 peak of ~2.4. Draining the device on both ends moved torch to 0.82 and the integer loop
to 1.29.

### H3.4 Where the remaining time is

| component | ms |
|---|---:|
| forward + CE | 1.69 |
| backward | 2.11 |
| AdamW + repack | 1.82 |
| step | 5.56 |
| GEMM-limited floor at 4.13 T-MAC/s | 1.76 |

The optimiser is now as expensive as a GEMM pass because `ter_pack` runs twice per layer per step
(forward layout and transposed). Next candidates, in measured order: repack only the rows whose codes
actually changed, then a wider GEMM tile.

Suite: 175 tests, 0 lint findings. The full C++ trainer stays on the backburner; this MLP loop answers
the speed question it was meant to answer.

## Task H4: further speed, and a race that made the same run disagree with itself

### H4.1 Two structural costs removed

1. **The transposed code layout was built from the weights.** `ter_pack_t` read `w` with stride K, one
   float per 2 KB, so it cost 0.552 ms against 0.171 ms for the row-major pack. It is now gathered
   from the packed row-major codes instead: 1 MB of input rather than 16 MB, and bit-exact by
   construction rather than by re-deriving the quantisation. 0.552 -> 0.362 ms.
2. **Both chain entry points staged their input before quantising.** `il_bwd_dev` copied the entire
   (M, N) dOut matrix, 16 MB on the head, on every layer of every step. `q_acts_kernel` reduces and
   quantises in one pass, so it reads the caller's pointer directly. The 16 MB staging buffer is gone.

Measured step, median of three runs: **5.56 -> 4.85 ms**, 1.50 T-MAC/s, **1.85x torch fp32**
(was 1.57x). Per-run spread 4.79-4.99 ms; torch 8.88-9.63.

### H4.2 The race: same seed, same data, two different outcomes

The learning test failed only inside the full suite (final loss 2.827) and passed alone (0.029). Not
noise: the **first update** already differed (step-2 loss 4.164296 alone vs 4.159533 in the suite).

Cause: `q_acts_kernel` wrote each row's scale to global memory, then, after the barrier, read it back
from global to compute the reciprocal. A block is not guaranteed to observe its own global write
that way, and the compiler is free to hoist the load. This is the third instance of the same pattern
in this project (two ternary-pack variants had it, fixed by staging through shared memory), and here
it made the quantised activations depend on timing. Staging the reciprocal through shared memory made
the trace bit-identical across processes: 4.173145 / 4.159101 / ... / 1.382833 every time.

The test was also asserting the wrong thing. With no warmup, clipping or decay the run reaches a
minimum of 0.236 and then diverges (1.383 at step 150, 7.40 at step 300). Because ternary codes make
the trajectory discrete, the final value is not a stable quantity to assert on; the test now checks
the minimum and that the run is finite. It had passed before only because the race shifted the path.

### H4.3 What is left, in measured order

| item | ms | ceiling |
|---|---:|---|
| AdamW + repack, head layer | 1.222 | adamw 0.509, pack 0.171, transpose 0.362 |
| backward pass | 2.11-2.56 | dX + dW GEMMs 1.40 |
| forward + CE | 1.69-1.77 | GEMMs 0.58, CE 0.476 |
| upload of the batch | 0.224 | 1 MB at 11.8 GB/s = 0.085 |
| **step** | **4.85** | GEMM floor at 4.13 T-MAC/s = 1.76 |

Ranked, with expected sizes:

1. **AdamW reads and writes six (N, K) arrays**, so it is at memory bandwidth and cannot be made much
   faster except by touching less: fusing it with the pack removes one 16 MB read (~0.1 ms).
2. **0.00% of codes change per step** at lr 3e-2. Repacking every step is wasted work: gamma is the
   only quantity that must be fresh for the GEMM epilogue, and computing gamma alone is a reduction
   with no packing (~0.1 ms against 0.53 for pack + transpose).
3. **Fuse the dLogits quantisation into the CE kernel**, which currently writes 16 MB of float
   gradients that the next kernel immediately reads back (~0.2 ms).
4. **The GEMMs are at 42.7% of the dp4a register ceiling.** This is the largest remaining lever:
   4.13 -> 5.5-6 T-MAC/s would drop the floor from 1.76 to ~1.3 ms, and everything else scales with it.

Realistic: ~3.5-4 ms without touching the GEMM, ~2.5-3 ms with a better one. Both are projections from
measured component costs, not measurements.

Suite: 175 tests, 0 lint findings.

## Task H5: the loop now runs the ADOPTED split, and the earlier ratio was flattering

H4 measured 1.85x against torch, but with integer wgrad - the variant this project rejected on
quality (1.44 loss worse flat, 3.11 worse under the reference recipe). A speed number for a
configuration that will never be used is not a result.

`il_bwd_dev_f32w` adds the adopted split to the device loop: dgrad integer via dp4a, wgrad on the
float pipe through the verified `gemm_dw_f32`, using the true float activation rather than the
dequantised int8. `DeviceMLP(wgrad="float"|"int")` selects it, defaulting to the adopted one.

Median of three runs, 512 tokens, d=512, 2 hidden, vocab 8192, 7.25 G-MAC per step:

| config | ms/step | tok/s | T-MAC/s | vs torch |
|---|---:|---:|---:|---:|
| torch fp32 | 8.73 | 58,623 | 0.830 | - |
| integer wgrad (rejected) | 4.68 | 109,329 | 1.548 | 1.86x |
| **float wgrad (adopted)** | **6.15** | **83,199** | **1.178** | **1.42x** |

So the honest figure for the design this project adopts is **1.35-1.42x faster than torch fp32**, not
1.85x. The learning check still passes with the float path: 4.173 -> min 0.815 over 150 steps on the
fixed batch.

### Where the adopted step's time goes

| component | ms |
|---|---:|
| forward + CE | ~1.7 |
| dX (integer) | ~0.7 |
| **wgrad (fp32 GEMM at 0.98 T-MAC/s)** | **~2.5** |
| AdamW + repack | ~1.7 |
| step | 6.15 |

The wgrad is now the largest single item at ~40% of the step, because fp32 runs at 0.98 T-MAC/s while
packed fp16 measured 4.72 T-MAC/s. That is the next lever that is both big and local: 2.45 -> ~0.9 ms
would put the step near 4.6 ms and the ratio near 1.9x. Any such change must be gated on dW accuracy
against the fp32 reference before it is adopted, since the whole reason wgrad moved off the integer
pipe was quality.

## Task H6: fp16 is the stored format; ternary keeps its measured cost attached

### H6.1 Does ternary's weight error fall as training proceeds?

No. Measured on a 4.72M-parameter MLP at three checkpoints, mean relative weight error against the
fp32 masters:

| step | loss | ternary | int8 | fp16 |
|---:|---:|---:|---:|---:|
| 0 | - | 44.7% | 1.20% | 0.0176% |
| 50 | 0.565 | 43.3% | 1.09% | 0.0176% |
| 200 | 0.0017 | 42.2% | 1.09% | 0.0176% |

The error moves 2.5 points over 200 steps. It is set by the quantisation rule (gamma = mean|w|, values
snapped to {-gamma, 0, +gamma}), not by training progress. Training changes the model's tolerance to
the error; it does not shrink the error.

An earlier report presented 44.5% as though it were an initial value that might improve. That was
wrong: any measurement of it, before or after training, lands in the same band.

### H6.2 Stored sizes and errors, 4.72M parameters

| format | MB | bytes/param | weight error | vs fp32 |
|---|---:|---:|---:|---:|
| fp32 | 18.87 | 4.000 | 0.00% | 1.0x |
| **fp16 (default)** | **9.44** | **2.000** | **0.02%** | **2.0x** |
| int8 | 4.72 | 1.000 | 1.09% | 4.0x |
| ternary | 1.22 | 0.258 | 42.2% | 15.5x |
| ternary + entropy coding | 0.93 | 0.197 | 42.2% | 20.3x |

fp16 stores at 0.02% error. Ternary stores 15.5x smaller at 2400x the error.

### H6.3 What is adopted

`trainer/export.py` with fp16 as the default store: `save`, `load`, `decode`, `verify`, plus
tests/test_export.py (6). `verify` is the provable part - the file must decode back to the trained
model within the format's own rounding (exact for fp32, fp16 rounding for fp16, and ternary must carry
its per-channel gamma, since codes without scales decode to a random model). Ternary stays available
as an experimental path with its cost printed next to it.

**Weight error does not predict loss.** fp16 at 0.02% and ternary at 42% both can, in principle, train
to the same quality - small weight differences can compound, large ones can be tolerated. Only a
training run settles it, which is why the quality screen remains the open item it was.

### H6.4 One more speed result

The fp32 wgrad kernel measured 0.954 T-MAC/s with its 4x4 per-thread tile, against a 2.4 T-MAC/s fp32
pipe (1280 cores x 1877 MHz) and 0.784 for torch on the same GEMM. The file's comment claiming a
4.35 T-MAC/s fp32 ceiling was wrong; it had counted 2 FLOPs per FMA as a MAC. An 8x8 tile halves the
bytes per MAC: 1.030 T-MAC/s, bit-identical output (the reduction order over T is unchanged), adopted.
The adopted-split step is now 6.50-6.63 ms -> 1.40-1.47x torch. Packed fp16 would not have helped
there: 4.72 T-MAC/s is exactly twice the fp32 pipe, i.e. the same per-lane rate, packed two wide.

Suite: 181 tests, 0 lint findings.

## Task H7: is 44% ternary weight error a bug? Measured against the best case

The claim under test: well-quantised networks reach "2-10% relative error", so 44% indicates a
representational collapse or a bug. That is checkable, because a ternary format has a computable floor.

### H7.1 The floor, measured on trained weights

| scheme | MRE | MAE | RMSE |
|---|---:|---:|---:|
| project rule, alpha = mean\|w\| | 40.3-43.8% | 0.025 | 0.033 |
| **L2-optimal alpha** (best possible for this rule) | **38.3-42.3%** | 0.023 | 0.028 |
| int8 symmetric | 0.9-1.2% | 0.0005 | 0.0006 |

Chosen the best possible scale per matrix, three-level ternary still sits at 38-42%. Tuning the scale
is worth 2-4 points, not 40. So 44% is the format's arithmetic on these weight distributions, not a
training artefact. The "2-10%" figure is not weight MRE for a ternary model; it can only refer to
output or perplexity degradation, which is a different quantity.

The metric was also checked for the artefact the advice mentions: it is sum|err| / sum|w|, a ratio of
sums, not a mean of ratios, so near-zero weights cannot inflate it. MAE 0.020 against a weight std of
0.047 agrees with the 43%.

### H7.2 The advice that does apply, and what it measured

| suggestion | status |
|---|---|
| learn per-channel alpha instead of recomputing mean\|w\| | implemented (`il_apply_gamma`, `dgamma_kernel`), measured below |
| QAT with STE, not PTQ | already the case since task Y |
| keep first/last layer in higher precision | priced below; the head is the expensive one |
| check MRE against MAE/RMSE | done, no artefact |

**Learned scale**: the gradient is dgamma[n] = sum_k dW[n,k] * code[n,k], the projection of dW onto
the codes, so it needs no extra GEMM. Over 40 steps at lr 1e-3 the measured effect was nothing:
MRE 44.8% with the learned scale against 44.4% for the mean rule on the same layer, and the step cost
was unchanged (6.31 against 6.29 ms). The reason is visible in the table above - the scale accounts for
2-4 points of a 40-point floor, and 40 steps move gamma by only a few percent. It stays available and
default-off: theoretically the right thing (BitNet-v1 style), unproven at this scale.

**Mixed precision layers**, for the 29.64M reference model at 0.258 bytes/param:

| variant | MB | change |
|---|---:|---:|
| all ternary | 7.65 | - |
| first layer fp16 | 8.17 | +7% |
| head/embedding fp16 | 16.04 | +110% |
| both | 16.56 | +117% |

The head is 14% of parameters but half the storage decision: keeping the *first* layer in fp16 is
nearly free (+0.52 MB), keeping the head doubles the model.

### H7.3 What none of this settles

Whether any of it improves quality. Weight error, scale choice and precision policy are diagnostics;
loss on a real corpus is the verdict, and every quality measurement in this project still comes from
the torch ladder. The device loop can now express all three configurations, so the comparison is
available whenever that run happens.

Suite: 181 tests, 0 lint findings.

## Task H8: does ternary weight quantisation cost quality? Screen on the torch ladder

The integer path measured a +1.44 flat / +3.11 scheduled gap against float. Those numbers came from a
stack that ternarised weights AND quantised activations AND ran a host optimiser AND repacked every
step. This screen isolates the first of those: the same quantiser (trainer.q158.quantize_ternary, not a
copy) applied to nn.Linear weights with a straight-through estimator, in the torch reference model, on
real shard tokens, full cosine schedule so the run passes mid-run decay.

### H8.1 Setup

micro rung (d 256, 4 layers, vocab 8192), 1200 steps, batch 16 x 256 = 2.4M tokens per arm, 6 seeds,
identical data order and init per seed, held-out loss on data/shards_valid over a fixed batch set.
Embeddings, LayerNorms and biases stay fp32.

### H8.2 Result, paired per seed

| seed | fp32 | ternary-QAT | difference |
|---|---:|---:|---:|
| 0 | 2.7070 | 2.7341 | +0.0271 |
| 1 | **3.3833** | 2.7410 | -0.6423 |
| 2 | 2.6933 | 2.7239 | +0.0306 |
| 3 | 2.7990 | 2.7354 | -0.0636 |
| 4 | 2.6636 | 2.7337 | +0.0701 |
| 5 | 2.7121 | 2.7447 | +0.0326 |

All six: mean -0.0909, median +0.0289, sd 0.2737, standard error 0.1118.
Five seeds exclude one fp32 arm that did not converge (3.3833, 13.2 sd above the other five): mean
+0.0194, median +0.0306, se 0.0222. The gap is 0.9 standard errors from zero, so the 95% upper bound
is +0.064.

Ternary's spread across seeds is 0.0208 (sd 0.0071) against fp32's 0.135 among the arms that
converged. Ternary is markedly more seed-stable.

### H8.3 What this establishes and what it does not

Established: ternary weights alone cost between +0.02 and +0.06 held-out loss at this rung, which is
40-150x smaller than the +1.44-3.11 gaps measured on the integer prototype. The large gap was
therefore NOT caused by ternarising weights. Candidates that remain, in order of suspicion: int8
activation quantisation (the prototype quantised activations per tensor and the torch arm does not),
the host-side optimiser and per-step repack, and the prototype's layered refresh discipline. The
first of those is directly testable with the same harness by quantising activations in the forward
pass as well; that is the next screen.

Not established: anything about the reference rung. 2.4M tokens at d 256 is the rung this project has
already recorded as unable to answer body questions, and the seed spread (0.135 even among converged
arms) is three times the effect being measured. The honest statement is a bound, not a value.

Two harness facts that must not be quoted as performance: the QAT arm runs at 24-29k tok/s against
47-51k for fp32, but that is the numpy quantiser running on the host every forward pass, not the cost
of ternary weights on any real implementation. And `codes_agreement` (re-quantising an already
quantised matrix) returns exactly 1.000 by construction and says nothing about training: measured
between snapshots, 31% of entries change codes per 100 steps early and 10.5% at step 1200 when the
schedule has not reached its minimum, and 0.1% over the last 50 steps once cosine decay arrives.

Suite: 187 tests, 0 lint findings.

## Task H9: attributing the +1.44 gap - activations, not weights

Task H8 excluded ternary weights as the cause of the integer prototype's +1.44 flat gap. The next
suspect was int8 activation quantisation, which the device path does per token and the torch arm did
not. Same harness, one more arm, all three arms in a single run because GPU float training is not
bit-reproducible on this box (trap 22): the same fp32 seed gave 2.7070 in one run and 2.7064 in
another, so arms are only paired within a run.

### H9.1 Result, micro rung, 1200 steps, 4 seeds, paired

| seed | fp32 | ternary | ternary+int8 |
|---|---:|---:|---:|
| 0 | 2.7064 | 2.7423 | 2.7362 |
| 1 | **3.4226** | 2.7363 | 2.7551 |
| 2 | 2.6786 | 2.7339 | 2.7266 |
| 3 | 2.8007 | 2.7382 | 2.7382 |

| comparison | mean | median | se | verdict |
|---|---:|---:|---:|---|
| int8 activations on top of ternary | +0.0013 | -0.0030 | 0.0060 | indistinguishable from zero |
| ternary vs fp32, 3 seeds that converged | +0.0096 | +0.0359 | 0.0365 | inside 2 se |
| ternary+int8 vs fp32, same 3 seeds | +0.0051 | +0.0298 | 0.0342 | inside 2 se |

int8 activation quantisation costs at most 0.02 held-out loss and probably nothing. Its four paired
differences span 0.019, which is the measurement's own resolution.

The ternary+int8 arm's spread over 4 seeds is 0.0285 against fp32's 0.744. Seed 1 diverged in both
runs (3.3833 then 3.4226), so that is a property of the seed, not of the run.

### H9.2 What the +1.44 could not have been

Not the weights (H8: +0.02). Not activation quantisation (H9: +0.001). Both were measured with the
project's own quantisers, at the rung's tuned LR with warmup, clipping and cosine decay.

What remains, and is now the only candidate class: the prototype's configuration and host machinery.
The prototype ran the integer and float arms at one flat LR of 1e-3 with no warmup, no decay and no
clipping, and task Y3 already showed that the integer path's peak LR is not the float one, and the
recipe A/B showed the integer peak moved from 1e-3 to 3e-2. A gap that appears only under one arm's
mistuned LR is a tuning result, not an arithmetic result.

### H9.3 Consequence for the project

The adopted hybrid split was chosen because integer wgrad cost "1.44 flat, 3.11 scheduled". Those
numbers are now attributed to configuration rather than arithmetic, which removes the case against
integer wgrad: it was rejected on quality for a difference the torch screen does not reproduce.

CORRECTION to how this decision was recorded. Integer wgrad is the FASTER variant, not the slower one:
4.68 ms against 6.15 ms per step on the device MLP, 1.86x torch against 1.42x, because dp4a wgrad runs
at 3.42 T-MAC/s and the fp32 pipe at 1.03. An earlier revision of this section said the rejected
variant was "slower anyway", which contradicted the measured table three sections earlier. The float
wgrad split was adopted on quality alone, and it pays ~30% step time for that.

So the position is: the rejection rests entirely on a quality gap that did not survive re-examination at
micro scale, and the faster path is the rejected one. The decision should be re-made on the device loop
under a matched tuned recipe, comparing held-out loss past mid-run decay - not by replaying the
prototype's mistuned flat-LR conditions, which would only demonstrate that a mistuned LR is mistuned.

Suite: 189 tests, 0 lint findings.

### H9.4 Status: the wgrad decision is PARKED, not pending a run

Checked before scheduling anything: `DeviceMLP.step(x, targets)` takes a float matrix and integer
labels. `trainer/devmlp.py` contains no tokeniser, no shards, no embedding and no sequence handling -
it is a three-layer MLP with a linear head over `vocab` classes. A held-out loss from it measures a toy
classifier on synthetic vectors, not the model whose quality is in dispute.

So there is no cheap run that decides integer vs float wgrad. Reaching a decision requires the pieces
already on the backburner: embeddings, attention (its backward pass is the one untested risk), a shard
reader, and a held-out evaluation path. That is the full-trainer item, 6-12 sessions, and it is the
prerequisite for this question, not a follow-up to it.

Recorded state of the decision:

| | value |
|---|---|
| speed | integer wgrad is 1.31x faster (4.68 vs 6.15 ms/step) |
| quality evidence for the rejection | +1.44 flat / +3.11 scheduled, on the prototype |
| status of that evidence | does not reproduce: +0.02 weights, +0.001 activations, at micro |
| default in the code | float wgrad (`wgrad="float"`) |

The default stays float wgrad because it is the conservative choice and because no measurement now
justifies switching. It is NOT justified by the +1.44 - that number is withdrawn, not overturned by a
better one. The faster path is unexplored rather than refuted, and this section exists so that a later
reader does not cite a gap that does not reproduce.

## Task U5: the full corpus shard build, and a record that did not match the file

Built from data/tinystories/TinyStories-train-dedup.txt with data/tokenizer/ts8k.model:

| | value |
|---|---:|
| corpus bytes | 1,618,649,765 |
| corpus lines | 7,804,140 (7,792,818 non-empty) |
| tokens | **387,251,010** |
| tokens/byte | 0.2392 |
| shards | 4 (100M, 100M, 100M, 87.25M tokens) |
| size on disk | 774.5 MB (uint16) |
| first shard decodes to | real TinyStories text, max token id 8105 of 8192 |

Checks run: manifest tokens equal the sum of per-shard tokens; offsets are contiguous at
0/100M/200M/300M; shard file sizes divided by two equal the declared token counts; the stream decodes
back to readable text through the same tokeniser.

**Record correction.** The plan recorded the deduped corpus as 1,593,992,088 bytes and 2,119,718
stories. The file on disk is 1,618,649,765 bytes, 1.55% larger, with 7.8M lines. The dedup log from that
run was not kept, so the difference cannot be attributed from available evidence, and the 2.1M "stories"
count does not reconcile with 7.8M lines. The shard build is now the authoritative measurement of the
corpus, and every derived number (tokens per epoch, epoch wall time) is taken from it.

Consequence for the schedule: an epoch is 387.25M tokens, not 381.1M. At the measured 10,302 tok/s on
this GPU that is **10.44 h/epoch** (was quoted as 10.3), and at an estimated 2.2x on a Kaggle P100 it is
**~4.75 h/epoch**. Two epochs therefore fit inside one 9-hour session's worth of quota with little
margin, and comfortably inside the 30 h weekly quota.

**Build bug fixed on the way.** The first attempt raised MemoryError: write_shards read the whole corpus
and called encode() once, so the decoded string, a 387M-element python list and its numpy copy did not
fit in 15.8 GB. It now streams at line boundaries in 32 MB chunks, and a test asserts chunked and
whole-file tokenisation agree on a 24 MB sample (stress-tested at 4 KB chunks) so the fix cannot change
the token stream silently.
