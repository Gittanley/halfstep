# TinyStories Training on a 4 GB Edge GPU — Implementation Plan

> **SUPERSEDED for the model core by `2026-11-19-bitnet-integer-training.md` (v2).** v1's data pipeline (Task 0.1), meter (0.3) and soak (0.6) are carried over by reference; its float-first model and fp16 GEMM are kept only as the baseline that v2 must beat.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a language model on TinyStories on a GTX 1650 SUPER (4 GB VRAM) at measured-saturating speed (Stage 0), then compress weights/gradients/optimizer state on the fly without losing that speed (Stage 1), then use those techniques to train a 1B+ parameter model on the same card (Stage 2).

**Architecture:** PyTorch owns the training loop, data pipeline, autograd graph and optimizer; one custom CUDA `half2` SIMT GEMM replaces the cuBLAS matmul on the model's hot path because cuBLAS on this card tops out at 2.5 TFLOP/s while the FMA units can do 9.5. Compression enters at exactly two seams — a fused dequant epilogue inside that GEMM (weights in / activations out) and an 8-bit blockwise encode/decode around the PCIe hop (gradients out / master weights in) — because the roofline allows ~16 FLOP per byte at cuBLAS rates and ~46 at custom-GEMM rates, and cheap uniform dequant fits under both.

**Tech Stack:** CUDA 13.4 / nvcc, C++17, PyTorch 2.14.1+cu130 (Python 3.14), bf16 for the torch path, fp16 packed (`__hfma2`) for the custom GEMM, Windows/WDDM + MSVC for the extension build, pytest for tests, `torch.utils.cpp_extension`.

**Spec:** this document, Part 0 (measured ground truth) — every later number is derived from it.

## Global Constraints

- Hardware: GTX 1650 SUPER, cc 7.5, **20 SMs, 1280 FP32 lanes, no tensor cores (TU116), no RT cores**.
- VRAM budget: **4.00 GB hard**, target ≤ 3.5 GB peak during training.
- Host RAM: 15.8 GB total, **5.5 GB currently free** — any plan step that needs more RAM states how it frees it first.
- Measured ceilings (never assume nominal): fp32 FLOPs 4.8 TFLOP/s, packed fp16 FMA 9.5 TFLOP/s, VRAM bandwidth 151 GB/s, PCIe H2D 11.2 GB/s, D2H 11.8 GB/s.
- Measured library reality: cuBLAS GEMM fp32 2.51 / bf16 2.40 / **fp16 0.47** TFLOP/s. **Never use fp16 through cuBLAS/torch** — fp16 autocast training measured 0.435 TFLOP/s, 4x slower than fp32.
- Every benchmark in this project must verify its own output and compare against a stated ceiling, in the style of `flops_tier*.cu` / `ints_tier*.cu`. A number without a verification line is not a result.
- Windows/WDDM: kernels shorter than ~8 ms are launch-overhead-dominated; all throughput claims use runs ≥ 8 ms.
- No emoji, no unverified performance claims in docs or code comments.

## Review Focus

The failure modes a reasonable person would not expect, most likely first:

1. **fp16 autocast silently selected** — the model trains but at 4x lower throughput; a user of this code expects "fp16 = fast" because that is true on every RTX card. Pinned by Task 0.2's dtype-guard test.
2. **A GEMM that is correct but 3x slower than cuBLAS** on shapes the model actually uses, because tiling was tuned on a square 2048³ benchmark instead of the model's `(tokens×384)·384·384` GEMMs. Pinned by Task 0.4's per-shape A/B test.
3. **VRAM creep on step ~300** from a retained graph, uncached dataloader pin, or an un-freed checkpoint — surfaces only after a long run. Pinned by Task 0.6's 2-hour soak with peak-memory assertion.
4. **WDDM stall from PCIe copies issued on the compute stream**, which makes Stage 1 look like a compression cost when it is a synchronisation cost. Pinned by Task 1.6's "compress-nothing baseline" (same copy schedule, no compression, must be within 3% of the uncompressed run).
5. **Compression that silently changes numerics** (per-tensor vs per-block scales, scale in fp16 overflowing at 65504) causing divergence blamed on hyperparameters. Pinned by Task 1.3's scale-overflow test.

---

# Part 0 — Ground truth (this is the spec)

Measured on this machine, 2026-11-19, OC off:

| quantity | value | how |
|---|---:|---|
| fp32 training throughput, 5.33M GPT, AdamW | 1.878 TFLOP/s | `torch_probe.py`, 20 steps, warm |
| bf16 autocast training, same | 1.463 TFLOP/s | same |
| fp16 autocast training, same | 0.435 TFLOP/s | same |
| cuBLAS 2048³ GEMM fp32 / bf16 / fp16 | 2.507 / 2.399 / 0.473 TFLOP/s | same |
| FP32 FMA peak | 4.80 TFLOP/s | `flops_tier1.cu` |
| packed fp16 FMA peak | 9.45 TFLOP/s | `flops_tier3.cu` |
| VRAM copy bandwidth | 151 GB/s | `bw_probe.py`, 256 MB and 1 GB |
| PCIe H2D / D2H | 11.2 / 11.8 GB/s | pinned buffers, 256 MB |
| VRAM / RAM | 4.00 GB / 15.8 GB (5.5 free) | nvidia-smi, GlobalMemoryStatusEx |

**Three laws this plan obeys.**

1. **The compression budget law.** FLOP/s ÷ GB/s = FLOPs affordable per byte moved.
   At cuBLAS rates: 2.5e12 / 151e9 = **16 FLOP/byte**. At custom-GEMM rates: 9.5e12 / 151e9 = **63 FLOP/byte**.
   Uniform blockwise dequant costs 2-6 ops/element, so it is free. Entropy coding costs 10-50 ops/element with data-dependent branches and destroys coalescing: **banned**, see Stage 1 kill list.
2. **The streaming law.** PCIe is 13x slower than VRAM. Streaming is affordable only when work per byte is large: at 1B params a step that moves 1.5 GB over PCIe costs 136 ms against ~20 s of compute — 0.7%. At 15M params it costs the same 136 ms against 0.3 s — **45%**, unacceptable. Streaming is a 1B-parameter technique, not a POC technique.
3. **The no-tensor-core law.** Nothing here can rely on WMMA/mma. All speedups come from packing more work into FMA instructions (`half2`, `__dp4a`) and from not moving bytes.

---

# Part 1 — Stage 0: proof of concept, saturating the card

Definition of "100% utilization" used here, because raw "100% GPU" is a marketing number: a step is **saturated** when (a) achieved TFLOP/s ≥ 70% of the measured ceiling for its dtype path, (b) VRAM traffic ≥ 70% of 151 GB/s on memory-bound kernels or compute ≥ 70% on compute-bound ones, (c) the gap between kernels is < 5% of step time, and (d) peak VRAM stays under 3.5 GB. The meter prints all four per step; a run is accepted only if ≥ 95% of steps are saturated.

Model config locked for Stage 0 (fits comfortably, amortises launch overhead, ~15M params):
`vocab 8192, ctx 512, d_model 384, 8 layers, 6 heads, ffn 1536, micro-batch 8, grad-accum 2, bf16, AdamW lr 3e-4 cosine`.

## Task 0.1: Corpus and tokenizer shards

**Files:**
- Create: `trainer/data.py`, `tests/test_data.py`, `trainer/prepare_tinystories.py`
- Create (generated): `data/tinystories/{train,val}.bin`, `data/tinystories/tok8192.json`

**Interfaces:**
- Produces: `load_tokens(split: str) -> np.memmap` (dtype `uint16`, shape `(n_tokens,)`); `iter_batches(tokens, ctx: int, batch: int, seed: int) -> Iterator[tuple[Tensor, Tensor]]` yielding `int64` `(B, ctx)` input and target on CPU; `SHARD_DTYPE = np.uint16`, `VOCAB = 8192`.

- [ ] **Step 1: Write the failing test** — `tests/test_data.py::test_shards_are_uint16_and_roundtrip`
  Assert `load_tokens("train").dtype == np.uint16`, that `train + val` token counts equal the sum the prepare step reported in `data/tinystories/meta.json`, and that decoding tokens `[0:64]` with the tokenizer returns the exact string stored in `meta.json["first_64_tokens_text"]`.
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_data.py -k uint16 -v` → `FileNotFoundError`.
- [ ] **Step 3: Implement `trainer/prepare_tinystories.py`** — stream the TinyStories `TinyStoriesV2-GPT4-train.txt`/`valid.txt`, train an 8192-entry BPE with `tokenizers` (byte-level, `[UNK]` disallowed), write `uint16` memmaps plus `meta.json` (counts, sha256, first-64-text). Reject any token id ≥ 8192 with an assertion rather than truncating.
- [ ] **Step 4: Run the prepare script, then the test** — `python trainer/prepare_tinystories.py && pytest tests/test_data.py -v` → PASS.
- [ ] **Step 5: Write and run the throughput test** — `tests/test_data.py::test_dataloader_feeds_10x_training` asserts `iter_batches` delivers ≥ 210_000 tokens/s (10x the 20_900 tok/s the GPU consumes at 1.88 TFLOP/s with 15M params). Run: `pytest tests/test_data.py -k 10x -v` → PASS.
- [ ] **Step 6: Commit** — `git add trainer/data.py trainer/prepare_tinystories.py tests/test_data.py && git commit -m "feat(data): TinyStories shards + 8k BPE, uint16 memmap"`

## Task 0.2: Model and training loop with a dtype guard

**Files:**
- Create: `trainer/model.py`, `trainer/train.py`, `tests/test_model.py`

**Interfaces:**
- Produces: `GPT(vocab: int, ctx: int, d_model: int, n_layer: int, n_head: int) -> nn.Module` with `forward(idx: LongTensor[B,T]) -> FloatTensor[B,T,vocab]`; `TrainCfg` dataclass with the locked config above; `train(cfg: TrainCfg) -> dict` returning `{"tokens_per_s": float, "tflops": float, "peak_vram_gb": float, "step_ms": float}`; `assert_fast_dtype(dtype: torch.dtype) -> None`.
- Consumes: `iter_batches` from Task 0.1.

- [ ] **Step 1: Write the failing test** — `tests/test_model.py::test_rejects_fp16_autocast`
  `assert_fast_dtype(torch.float16)` must raise `ValueError` mentioning "0.435 TFLOP/s"; `assert_fast_dtype(torch.bfloat16)` and `float32` must return `None`.
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_model.py -k fp16 -v` → `ImportError`.
- [ ] **Step 3: Implement** `GPT` (pre-LN blocks, causal `scaled_dot_product_attention`, untied head), `TrainCfg`, `assert_fast_dtype`, and `train()` which selects bf16 autocast, calls `assert_fast_dtype` at entry, logs `step_ms/tflops/peak_vram_gb` every 10 steps, and computes `tflops = 6 * n_params * tokens / step_seconds / 1e12`.
- [ ] **Step 4: Run the test and a 100-step smoke run** — `pytest tests/test_model.py -v` → PASS; `python trainer/train.py --steps 100` → loss strictly decreasing over the last 50 steps, `tflops` in `[1.0, 2.0]`, `peak_vram_gb < 1.5`.
- [ ] **Step 5: Commit** — `git commit -am "feat: GPT + train loop, bf16, fp16 dtype guard"`

## Task 0.3: The utilization meter

**Files:**
- Create: `trainer/meter.py`, `tests/test_meter.py`

**Interfaces:**
- Produces: `class Meter` with `step_begin()`, `step_end()`, `report() -> dict` exposing `flops_util` (achieved/2.5e12), `mem_util`, `launch_gap_frac`, `peak_vram_gb`, `saturated: bool` (all four Part-1 conditions); `Meter` must also expose `wrap(fn)` used to time individual kernels.
- Consumes: `TrainCfg`, `train()` from Task 0.2.

- [ ] **Step 1: Write the failing test** — `tests/test_meter.py::test_meter_flags_launch_gaps`
  Feed the meter a synthetic schedule of 10 kernels of 1 ms separated by 2 ms of sleep; assert `launch_gap_frac > 0.5` and `saturated is False`.
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_meter.py -v` → `ImportError`.
- [ ] **Step 3: Implement `Meter`** using `torch.cuda.Event(enable_timing=True)` pairs around each step and per-kernel `wrap`, deriving `launch_gap_frac = 1 - busy/total`; `flops_util = achieved_tflops / 2.5`.
- [ ] **Step 4: Run test** — `pytest tests/test_meter.py -v` → PASS.
- [ ] **Step 5: Wire into `train.py` and run 200 steps** — print the 4 utilisation lines; record baseline in `docs/superpowers/plans/2026-11-19-baseline.md` (fp32 vs bf16, both measured, with the fp16 number included as the cautionary row).
- [ ] **Step 6: Commit** — `git commit -am "feat(meter): per-step saturation meter with 4 conditions"`

## Task 0.4: Custom packed-fp16 GEMM (forward), shape-aware

**Files:**
- Create: `trainer/csrc/gemm_h2.cu`, `trainer/csrc/gemm_bind.cpp`, `trainer/gemm.py`, `tests/test_gemm.py`

**Interfaces:**
- Produces: `h2_gemm(a: Tensor, b: Tensor) -> Tensor` for `a (M,K)` fp16 row-major, `b (K,N)` fp16 row-major, returning `(M,N)` fp16 with fp32 accumulate; registered as `torch.ops.flops_ops.h2_gemm`; `pick_gemm(M,K,N) -> Callable` that returns cuBLAS below `M*K*N < 2^24` and `h2_gemm` above (measured crossover recorded in the test).
- Consumes: nothing from earlier tasks.

- [ ] **Step 1: Write the failing test** — `tests/test_gemm.py::test_matches_fp32_reference`
  Random `(512,384)x(384,384)`: `torch.allclose(h2_gemm(a,b).float(), (a.float() @ b.float()), atol=2e-2, rtol=2e-2)` and squared error sum below `1e-3` relative.
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_gemm.py -v` → `AttributeError: flops_ops`.
- [ ] **Step 3: Implement** — 128x128 output tile per block, 32x32 per warp, `__hfma2` with two `half2` accumulators per output pair, staged `__shared__` A/B tiles with double buffering, `__restrict__`, `#pragma unroll`, boundary padding via predicated stores. Accumulate in fp32 (`__half2float` every 8 k-steps) to keep Stage 1 numerics usable.
- [ ] **Step 4: Run the test** — `pytest tests/test_gemm.py -v` → PASS.
- [ ] **Step 5: Write and run the speed test** — `tests/test_gemm.py::test_beats_cublas_on_model_shapes`
  For each of `(8*512, 384, 384)`, `(4096, 384, 1536)`, `(4096, 1536, 384)`: time 20 reps of `h2_gemm` and of `torch.matmul`, assert `h2 >= 1.5 * cublas` on at least two of three, and print all six numbers. Expect `>= 4 TFLOP/s` on the largest.
- [ ] **Step 6: Commit** — `git commit -am "feat(cuda): packed-fp16 SIMT GEMM, beats cuBLAS on model shapes"`

## Task 0.5: GEMM backward + autograd wiring, A/B against cuBLAS

**Files:**
- Modify: `trainer/csrc/gemm_h2.cu`, `trainer/gemm.py`
- Create: `tests/test_gemm_backward.py`

**Interfaces:**
- Produces: `h2_gemm_backward(grad_out, a, b) -> (grad_a, grad_b)` computing `grad_a = grad_out @ b.T`, `grad_b = a.T @ grad_out`; `class H2Matmul(torch.autograd.Function)` with `pick_gemm` dispatch preserved inside both directions.
- Consumes: `h2_gemm` (Task 0.4).

- [ ] **Step 1: Write the failing test** — `tests/test_gemm_backward.py::test_gradcheck_bf16_path`
  Compare `H2Matmul` gradients against `torch.autograd.gradcheck` on a `(64,32)x(32,16)` fp32 case (with `h2_gemm` internally casting), `atol=1e-2`.
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_gemm_backward.py -v` → `NotImplementedError` from the missing `backward`.
- [ ] **Step 3: Implement** `h2_gemm_backward` reusing the forward tile with transposed index maps, plus `H2Matmul.forward/backward`.
- [ ] **Step 4: Run the test** — `pytest tests/test_gemm_backward.py -v` → PASS.
- [ ] **Step 5: Wire into the model and A/B** — replace `nn.Linear` in `model.py` with a `H2Linear` that calls `H2Matmul`; run 200 steps with `--matmul cublas` and `--matmul h2`; **accept only if** `--matmul h2` reaches `tflops >= 3.0` and `peak_vram_gb < 2.0`; record both in `2026-11-19-baseline.md`.
- [ ] **Step 6: Commit** — `git commit -am "feat: GEMM backward + autograd, model A/B shows Nx"`

## Task 0.6: Soak test and Stage 0 acceptance

**Files:**
- Create: `trainer/soak.py`, `docs/superpowers/plans/2026-11-19-stage0-report.md`

**Interfaces:**
- Produces: `soak(hours: float, cfg: TrainCfg) -> dict` returning per-hour throughput, `saturated_frac` (fraction of steps passing all four conditions), `peak_vram_gb`, and a resume-check digest.
- Consumes: `train`, `Meter`, `H2Linear`.

- [ ] **Step 1: Write the failing test** — `tests/test_soak.py::test_checkpoint_resume_bitwise`
  Train 20 steps, checkpoint, resume from it, assert the next 5 losses match the uninterrupted run within `1e-6`.
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_soak.py -v` → `FileNotFoundError`.
- [ ] **Step 3: Implement** `soak` with checkpoint every 500 steps (weights + AdamW state + RNG), crash-safe atomic writes, and the digest comparison.
- [ ] **Step 4: Run the resume test** — `pytest tests/test_soak.py -v` → PASS.
- [ ] **Step 5: Run the 2-hour soak** — `python trainer/soak.py --hours 2`, then assert from its output: `saturated_frac >= 0.95`, `peak_vram_gb <= 3.5`, loss still declining, no throughput decay between hour 1 and hour 2 (within 5%). Write all numbers into `2026-11-19-stage0-report.md`.
- [ ] **Step 6: Commit** — `git commit -am "feat: soak test; Stage 0 accepted at X TFLOP/s, Y% saturated"`

**Stage 0 exit criteria:** ≥ 3.0 TFLOP/s sustained (1.5x the cuBLAS path), ≥ 95% of steps saturated, ≤ 3.5 GB VRAM, 2-hour soak with bitwise-clean resume. If the custom GEMM cannot beat cuBLAS by 1.5x on model shapes, stop and re-scope Stage 1 against the 2.5 TFLOP/s ceiling instead — the compression budget law halves (16 FLOP/byte) but does not collapse.
---

# Part 2 — Stage 1: compress in, compress out, compress in the middle

Rules for every rung of this ladder, so "maintaining speed" is a measurement and not a hope:

- **Gate is a paired A/B, never a standalone number.** Each rung reports step time with the rung on and off, same seed, same data order, best of 5, and must land within its stated overhead budget.
- **Overhead budget** = the FLOP/byte law applied to that rung. Weight-stream dequant has a 16 FLOP/byte budget (2.5 TFLOP/s path) or 46 (custom-GEMM path measured in Task 0.5). If a rung needs more arithmetic per byte saved than the budget, it is rejected on the math, before coding.
- **Numeric gate is a loss curve, not a single tensor.** Each lossy rung continues from a shared 200-step checkpoint for 200 steps and must stay within `0.02` of the uncompressed curve's final loss and within `2e-3` of its final gradient norm.
- Every rung lands as its own file plus its own test, and is switchable at runtime by name, because Stage 2 mixes rungs.

The ladder, in dependency order:

| rung | what it compresses | bytes | expected cost | budget verdict |
|---|---|---|---|---|
| W1 | fp32 → bf16 weights/acts | 2.0x | ~0 | free |
| A1 | activations → recompute | 2-4x | +33% FLOPs | accepted, falls outside the byte budget (trades compute for capacity, not bandwidth) |
| W2 | weights → int8 blockwise | 2.0x | 2-3 ops/elem | free (16 FLOP/byte allows ~32 ops/elem) |
| W3 | weights → int4 blockwise | 3.9x | 3-5 ops/elem | free at custom-GEMM rates, tight at cuBLAS rates |
| O1 | AdamW m,v → int8 + offload | 4.0x on 12 B/param | ~1 op/param/step | free |
| G1 | gradients → int8 before PCIe | 2.0x on the hop | 2 ops/elem | free |
| — | **entropy/Huffman/ANS, unstructured sparsity, fp8** | — | serial, branchy | **banned** — see the kill list |

## Task 1.1: The compress-nothing baseline

**Files:**
- Create: `trainer/compress/schedule.py`, `tests/test_schedule.py`

**Interfaces:**
- Produces: `CopySchedule` with `add_h2d(tensor, ring_slots: int)`, `add_d2h(tensor, ring_slots: int)`, `run() -> float` (seconds), all transfers on a non-default stream with pinned ring buffers of `ring_slots` slots; `TimeAttribution` reporting `copy_s`, `compute_s`, `stall_s`.
- Consumes: `TrainCfg`, `Meter`.

- [ ] **Step 1: Write the failing test** — `tests/test_schedule.py::test_no_wddm_stall` runs 100 iterations moving 16 MB each way with `ring_slots=4` and asserts `stall_s < 0.05 * (copy_s + compute_s)`.
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_schedule.py -v` → `ImportError`.
- [ ] **Step 3: Implement** — dedicated copy stream, event-based fan-in/fan-out with the compute stream, pinned ring buffers sized from measured 11.2/11.8 GB/s, no `torch.cuda.synchronize()` inside the loop.
- [ ] **Step 4: Run the test, record the stall baseline** — PASS plus the measured `stall_s` fraction, which becomes the reference every later rung is compared against.
- [ ] **Step 5: Commit** — `git commit -am "feat(compress): stall-free copy schedule + attribution"`

## Task 1.2 (W1): bf16 storage, fp32 accumulate

**Files:** Modify `trainer/model.py`, `trainer/csrc/gemm_h2.cu`; Create `tests/test_w1_bf16.py`

**Interfaces:**
- Produces: `cfg.store_dtype = "bf16"`; `h2_gemm` accepts `bf16` inputs and converts to `half2` in the tile loader; `MixedLinear` keeping an fp32 master copy.

- [ ] **Step 1: Write the failing test** — `tests/test_w1_bf16.py::test_bf16_forward_matches_fp32` on `(512,384)x(384,384)`, `atol=1e-2`, plus `test_bf16_does_not_route_through_cublas` asserting the profiler-free path count check (`assert_fast_dtype` still guards).
- [ ] **Step 2: Run it, expect failure** — `pytest tests/test_w1_bf16.py -v` → FAIL.
- [ ] **Step 3: Implement** the bf16 tile loader and flag.
- [ ] **Step 4: Run the paired A/B** — `python trainer/train.py --steps 200 --store fp32` vs `--store bf16`; gate: step time within 2%, loss within `0.02`.
- [ ] **Step 5: Commit** — `git commit -am "feat(w1): bf16 storage, measured X% faster and Y GB saved"`

## Task 1.3 (W2): int8 blockwise weights with fused dequant epilogue

**Files:**
- Create: `trainer/compress/int8.py`, `trainer/csrc/gemm_i8w.cu`, `tests/test_w2_int8.py`

**Interfaces:**
- Produces: `quantize_int8(w: Tensor, block: int = 128) -> tuple[Tensor uint8, Tensor scale]` with **fp32 scales per block of 128 elements along K**; `dequant_int8(q, s, block) -> Tensor`; `h2_gemm_i8w(x_bf16, q_uint8, scale, M, K, N) -> Tensor` performing dequant inside the tile load so no dequantised weight ever hits VRAM; `INT8_BLOCK = 128`.
- Consumes: `h2_gemm` (Task 0.4/1.2), `CopySchedule` (Task 1.1).

- [ ] **Step 1: Write the failing tests** — `tests/test_w2_int8.py`:
  `test_scale_overflow_rejected` — a block containing `1e5` must raise `ValueError` naming the 65504 fp16 ceiling if scales are ever stored as fp16 (guards Review Focus 5);
  `test_roundtrip_matches_fp32` — per-block dequant of a random weight reproduces it within `absmax/127`;
  `test_gemm_matches_dequant_reference` — fused path equals `dequant(q,s) @ x` within `1e-2`.
- [ ] **Step 2: Run them, expect failure** — `pytest tests/test_w2_int8.py -v` → `ImportError`.
- [ ] **Step 3: Implement** quantization as `s = absmax/127` in **fp32**, `q = round(w/s)`; the kernel converts `int8x4 -> half2` pairs with `__byte_perm` + `__hmul2` against a broadcast `half2(s)`.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Paired A/B and numeric gate** — 200 steps on/off from a shared checkpoint; gates: step time within 5%, VRAM −50% of weight bytes, loss within `0.02`, grad-norm within `2e-3`.
- [ ] **Step 6: Commit** — `git commit -am "feat(w2): int8 blockwise weights, fused dequant, X% VRAM for Y% time"`

## Task 1.4 (W3): int4 weights, power-of-two scales

**Files:**
- Create: `trainer/compress/int4.py`, `trainer/csrc/gemm_i4w.cu`, `tests/test_w3_int4.py`

**Interfaces:**
- Produces: `quantize_int4(w, block=64) -> tuple[Tensor uint8 packed (2/byte), Tensor float32 scale]` restricted to **power-of-two scales** (`2^-k`) so dequant is a shift in the kernel and an `ldexp` on the host; `h2_gemm_i4w(...)` with the same signature contract as `h2_gemm_i8w`; `INT4_BLOCK = 64`.
- Consumes: Task 1.3's kernel structure.

- [ ] **Step 1: Write the failing tests** — `test_pow2_scales_only` (every scale is exactly `2**k`), `test_roundtrip_int4_pow2` (relative error < 12% vs absmax/127 for the same tensor — int4 with pow2 scales is coarser on purpose), `test_fused_gemm_matches_reference`.
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** packed nibbles, `__byte_perm`-based unpack to `half2`, scale applied by `__hmul2` with a precomputed `half2`.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Paired A/B and numeric gate** — gates: step time within 8%, weight VRAM −75%, loss within `0.02` over 200 steps from the shared checkpoint. **If loss exceeds the gate, record the failure and keep int8 as the default** — int4 is an option for Stage 2, not a Stage 1 requirement.
- [ ] **Step 6: Commit** — `git commit -am "feat(w3): int4 pow2 weights, measured X% VRAM, Y% time, loss delta Z"`

## Task 1.5 (O1): 8-bit optimizer state with offload

**Files:**
- Create: `trainer/compress/optim8.py`, `tests/test_o1_optim8.py`

**Interfaces:**
- Produces: `AdamW8bitOffload(params, lr, betas, eps, offload_to="cpu")` with `state_bytes() -> int` returning the exact resident + offloaded byte count; `step()` performing the update on CPU from int8 `m,v`, blockwise-scaled; `load_state_dict`/`state_dict` compatible with the fp32 class within the stated tolerance.
- Consumes: `CopySchedule`.

- [ ] **Step 1: Write the failing test** — `tests/test_o1_optim8.py::test_matches_fp32_adamw_100_steps`
  Drive both optimizers with identical synthetic gradients for 100 steps on a 1024-parameter tensor; assert cosine similarity of resulting weights `> 0.999` and `state_bytes() <= 0.3 * fp32_state_bytes`.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** int8 blockwise `m` and `v` with fp32 block scales, updates applied in fp32 on the CPU side over the pinned ring, and `state_bytes()` as the single source of truth for the Stage 2 budget.
- [ ] **Step 4: Run the test** — PASS.
- [ ] **Step 5: Paired A/B in the trainer** — gates: step time within 3% (the optimizer is off the critical path thanks to Task 1.1's schedule), VRAM freed as reported by `state_bytes()`.
- [ ] **Step 6: Commit** — `git commit -am "feat(o1): int8 AdamW state offload, X GB saved at Y% time"`

## Task 1.6 (G1): int8 gradients across PCIe

**Files:**
- Create: `trainer/compress/grad8.py`, `tests/test_g1_grad8.py`

**Interfaces:**
- Produces: `encode_grads(grads, block=256) -> list[(uint8, fp32_scale)]`, `decode_grads(...) -> list[Tensor]`, `GRAD_BLOCK = 256`; both integrated into `CopySchedule` so encode happens on-device immediately after `backward()` and decode on the host side of the ring.
- Consumes: Tasks 1.1, 1.5.

- [ ] **Step 1: Write the failing test** — `test_grad_roundtrip_relative_error` (< 1% per block) and `test_optimizer_step_identical_to_fp32_within_tol` (one step from identical checkpoints, weights within `1e-5`).
- [ ] **Step 2: Run them, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** encode/decode with fp32 scales; assert payload length equals `ceil(n/block)*(block + 4)`.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Paired A/B** — gates: PCIe bytes halved, step time within 3% of the Task 1.1 compress-nothing schedule (this is Review Focus 4's test in anger).
- [ ] **Step 6: Commit** — `git commit -am "feat(g1): int8 gradient hop, 2x fewer bytes at Z% overhead"`

## Task 1.7 (A1): activation checkpointing, measured not assumed

**Files:** Modify `trainer/model.py`; Create `tests/test_a1_ckpt.py`

**Interfaces:**
- Produces: `cfg.ckpt = "none" | "block" | "every2"`; `CkptBlock` wrapper recomputing activations in backward; `activation_bytes()` via a graph hook summing tensor sizes touched.

- [ ] **Step 1: Write the failing test** — `test_ckpt_grads_match_no_ckpt` (`atol=1e-3` for `"block"`), `test_ckpt_reduces_activation_bytes` (asserts `>= 2x` reduction).
- [ ] **Step 2: Run them, expect failure** — `AttributeError`.
- [ ] **Step 3: Implement** the three modes with `torch.utils.checkpoint` for `every2` and a hand-rolled block wrapper for `block`.
- [ ] **Step 4: Run the tests** — PASS.
- [ ] **Step 5: Paired A/B, three-way** — record step time and peak VRAM for `none`/`block`/`every2`; gate: the chosen mode frees ≥ 2x activation bytes for ≤ 40% step-time cost.
- [ ] **Step 6: Commit** — `git commit -am "feat(a1): activation checkpointing, X GB freed for Y% time"`

## Task 1.8: Ladder summary and the kill list, with numbers

**Files:**
- Create: `docs/superpowers/plans/2026-11-19-stage1-report.md`, `trainer/compress/bench_banned.py`, `tests/test_banned.py`

**Interfaces:**
- Produces: `bench_entropy_decode(n_bytes) -> tuple[throughput_GiB_s, FLOPs_per_byte]` demonstrating the banned-rung verdict numerically; the report lists every rung with measured bytes saved, time cost, and loss delta.

- [ ] **Step 1: Write the failing test** — `tests/test_banned.py::test_entropy_decoding_exceeds_budget` asserts the measured decode cost is **above** 16 FLOP/byte, i.e. the ban is justified by measurement, not taste.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** an ANS/Huffman-style serial decode over the same byte counts as W2, count the resulting bandwidth and op cost.
- [ ] **Step 4: Run it and write the report** — every rung in one table with the four columns the gates used, plus the explicit banned list and its measured reason.
- [ ] **Step 5: Commit** — `git commit -am "docs: Stage 1 ladder results + measured kill list"`

**Stage 1 exit criteria:** a runtime-switchable set of rungs where the sum of accepted rungs gives ≥ 3x reduction in bytes for weights + optimizer state + gradient hop, at ≤ 10% step-time cost, with loss within `0.02` of the uncompressed baseline over 500 steps. **Nothing is accepted on a number that was not paired.**

---

# Part 3 — Stage 2: 1B+ parameters on 4 GB + 5.5 GB free RAM

## The arithmetic, before any code

Training cost is `6 * N * D` FLOPs. At the rates this machine actually achieves:

| tokens | 1.9 TFLOP/s (torch bf16) | 2.5 TFLOP/s (cuBLAS path) | 5.0 TFLOP/s (custom GEMM, half of it) | 7.0 TFLOP/s (custom GEMM, well tuned) |
|---:|---:|---:|---:|---:|
| 0.5 B (TinyStories-scale) | 18.3 d | 13.9 d | 6.9 d | 5.0 d |
| 1 B | 36.6 d | 27.8 d | 13.9 d | 9.9 d |
| 20 B (Chinchilla for 1B) | **731 d** | **556 d** | **278 d** | **198 d** |

So the honest answer to "1B+ in reasonable time" is: **yes as a systems demonstration at TinyStories token counts (5-18 days), no for a Chinchilla-optimal 1B (200-730 days)**. The second is a hardware wall, not a compression-ratio wall — 20B tokens at 9.5 TFLOP/s of peak FMA is 146 days even at 100% of peak.

State budget for 1B parameters, every byte counted:

| item | fp32 everything | this plan | note |
|---|---:|---:|---|
| weights resident (VRAM) | 4.0 GB | 0.5 GB | int4 (W3) |
| gradients (VRAM, one micro-batch) | — | 1.0 GB | int8 (G1) |
| master weights (RAM) | 4.0 GB | 4.0 GB | fp32, must stay exact |
| AdamW m,v (RAM) | 8.0 GB | 2.0 GB | int8 (O1) |
| activations (VRAM, ctx 512, mb 1) | > 4 GB | ~1.5 GB | checkpointing (A1) |
| **total** | **> 20 GB** | **~9 GB** | 4 GB VRAM + 5.5 GB RAM — fits, barely |

`9 GB` against `9.5 GB` of available memory is not a margin, it is a coincidence. Task 2.1 exists to make that assertion a test rather than a hope.

Streaming cost per step at 1B, micro-batch of 8192 tokens: 0.5 GB (int4 up) + 1.0 GB (int8 gradients down) = 1.5 GB at 11.2-11.8 GB/s = **136 ms**, against `6 * 1e9 * 8192 / 2.5e12` = **19.6 s** of compute. That is 0.7% — the one scale band where PCIe offload is free, which is why Stage 2 is plausible at all.

## Task 2.1: The budget assertion

**Files:** Create `trainer/budget.py`, `tests/test_budget.py`

**Interfaces:**
- Produces: `BudgetPlan(n_params, store_bits, grad_bits, optim_bits, ckpt_mode, ctx, micro_batch)` with `.vram_bytes()`, `.ram_bytes()`, `.pcie_bytes_per_step()`, `.feasible() -> tuple[bool, str]` checked against measured 4.00 GB VRAM and a **runtime-queried** free-RAM figure; `REQUIRED_MARGIN = 0.9`.

- [ ] **Step 1: Write the failing test** — `tests/test_budget.py::test_1b_config_fits_or_says_why` constructs the plan above for `n_params=1e9` and asserts `feasible()[0] is True` **or** that the returned string names the specific overrun in GB (never a bare `False`); plus `test_fp32_baseline_is_infeasible` asserting the fp32 composition returns `False` naming RAM and VRAM.
- [ ] **Step 2: Run it, expect failure** — `ImportError`.
- [ ] **Step 3: Implement** the byte accounting using `AdamW8bitOffload.state_bytes()` (Task 1.5) and `activation_bytes()` (Task 1.7) rather than hard-coded per-param constants.
- [ ] **Step 4: Run it** — PASS, with the printed table matching Part 3's numbers within 10%.
- [ ] **Step 5: Commit** — `git commit -am "feat(budget): 1B state budget asserted against live VRAM/RAM"`

## Task 2.2: One correct 1B optimizer step

**Files:** Create `trainer/train1b.py`, `tests/test_1b_step.py`

**Interfaces:**
- Produces: `one_step(cfg) -> dict` with `loss`, `grad_norm`, `step_ms`, `pcie_gb`, `peak_vram_gb`; `assert_shapes` validating that every parameter is either resident-int4 or offloaded-fp32, never both.
- Consumes: Tasks 1.3/1.4/1.5/1.6/1.7/2.1.

- [ ] **Step 1: Write the failing test** — `tests/test_1b_step.py::test_single_step_completes_and_is_finite` (micro-batch 1, ctx 512, `loss.isfinite()`, `grad_norm > 0`, `peak_vram_gb <= 3.5`, `pcie_gb <= 1.6`).
- [ ] **Step 2: Run it, expect failure** — `AttributeError`/OOM.
- [ ] **Step 3: Implement** the streaming loop: fetch int4 shards → forward (ckpt) → backward → encode grads → host optimizer step → write back.
- [ ] **Step 4: Run the test** — PASS. If it OOMs, the failure must be resolved by Task 2.1's numbers, not by shrinking the model silently.
- [ ] **Step 5: Measure sustained throughput** — 20 steps, report tokens/s and TFLOP/s; gate: ≥ 60% of the Stage 0 TFLOP/s figure, else the streaming path is stalling and must be profiled before proceeding.
- [ ] **Step 6: Commit** — `git commit -am "feat: one 1B step at X tok/s, Y GB VRAM, Z GB/hop"`

## Task 2.3: Pick the target, write the wall-clock estimate

**Files:** Create `docs/superpowers/plans/2026-11-19-stage2-target.md`

- [ ] **Step 1: Fill the estimate from measurement** — plug Task 2.2's measured tokens/s into the Part 3 table; no nominal rates allowed in this document.
- [ ] **Step 2: Choose one of three targets and record why** — (a) 1B × 0.5-1B tokens, 5-18 days: systems demo, ~1 token/param, quality will be poor; (b) 100-350M × 2-4B tokens, 1-4 days: the best model this hardware can actually produce; (c) 1B base + LoRA adapters: minutes-hours per adapter, quality bounded by the base.
- [ ] **Step 3: Write the go/no-go** — the target, the measured tokens/s, the projected wall clock, the checkpoint cadence, and the exact condition under which the run is abandoned (e.g. "if projected time exceeds 21 days at the 10% checkpoint, stop").
- [ ] **Step 4: Commit** — `git commit -am "docs: Stage 2 target chosen, projected Y days from measured Z tok/s"`

**Stage 2 exit criteria (systems, not quality):** one 1B-class configuration trains stably for ≥ 1B tokens with all rungs on, no OOM, no PCIe stall regression, and the wall clock matching the pre-run estimate within 20%. Model quality is explicitly out of scope for Stage 2; target (b) is the answer if quality matters.

---

# What would make Stage 2 impossible (kill criteria)

- **RAM.** 5.5 GB free today; the plan needs 6.0 GB for master + int8 optimizer. If that cannot be freed, int4 master weights (2 GB, with periodic fp32 refresh) are the fallback, and they require re-running Task 1.5's numeric gate.
- **Streaming stall.** If Task 2.2's step time exceeds the compute-only estimate by > 20%, the copy schedule is the problem, not compression, and Stage 2 waits on fixing it.
- **Loss divergence under W3+O1+G1.** The numeric gates were tuned at 15M params. If they do not hold at 1B, fall back to int8 weights + int8 optimizer: that needs 13 GB and no longer fits 9.5 GB, so it becomes a 350M-parameter plan. That is a scope change to state out loud, not to hide.
- **Thermals.** 1B training is a multi-day 100%-load run on a 100 W card. Task 0.6's soak is the thermal proof; if hour-2 throughput drops more than 5%, Stage 2 estimates must be recomputed at the sustained rate.

# Review Focus mapping

| risk | pinned by |
|---|---|
| fp16 autocast silently chosen | Task 0.2 `test_rejects_fp16_autocast` |
| GEMM tuned on wrong shapes | Task 0.4 `test_beats_cublas_on_model_shapes` |
| VRAM creep over long runs | Task 0.6 2-hour soak assertion |
| PCIe stall misread as compression cost | Task 1.1 `test_no_wddm_stall` + Task 1.6 paired A/B |
| compression changing numerics silently | Task 1.3 `test_scale_overflow_rejected` + every rung's loss/grad-norm gate |
