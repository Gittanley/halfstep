# Throughput: what each tier reaches, five tiers each way

Part of [halfstep](../README.md). Ten standalone CUDA/C++ programs, what each unit reaches on one consumer card.

**Continuing this work:** start with [RUNBOOK.md](RUNBOOK.md) and `python -m tools.jobs list` - every pending experiment is one command with a quoted cost
and a numeric gate.

Measured results for the integer training stack (rates, VRAM, compression, quality
screens, and what is still open) are collected in [MEASURED.md](MEASURED.md); the working paper
on the distilled ternary update law is [PAPER.md](PAPER.md). The single ordered work list is
[PLAN.md](PLAN.md); everything already closed, with the number that closed it, is
[GRAVEYARD.md](GRAVEYARD.md).

Ten standalone programs that answer: **how much arithmetic per second can this
GPU do?** Five tiers measure floating point, five measure integer. Each tier
attacks a different unit, and each is honest about what it measures (which unit,
which precision, spec peak vs really achieved).

Floating point:

| file | tier | unit used |
|---|---|---|
| `flops.cu` | 0 | FP32 SIMT, naive (`a = a*b + c`, 4 accumulators) |
| `flops_tier1.cu` | 1 | FP32 SIMT, tuned (16 accumulators, unroll, grid-stride) |
| `flops_tier2.cu` | 2 | tensor cores (WMMA `m16n16k16`) |
| `flops_tier3.cu` | 3 | packed FP16 SIMT (`half2` + `__hfma2`, 2 FMAs per instruction) |
| `flops_tier4.cu` | 4 | packed FP16 **and** int8 `__dp4a` in the same loop — two pipes at once |

Integer:

| file | tier | unit used |
|---|---|---|
| `ints.cu` | 0 | int32 IMAD, naive — and it shows the compiler folding trap |
| `ints_tier1.cu` | 1 | int32 IMAD, non-foldable (runtime addend) |
| `ints_tier2.cu` | 2 | int8 tensor cores — **not available in CUDA 13**, measured against fp16 tensor instead |
| `ints_tier3.cu` | 3 | int8 `__dp4a` (4 MACs per instruction) — the integer peak |
| `ints_tier4.cu` | 4 | do two integer streams stack? (IMAD vs dp4a vs dp4a+fp16) |
| `cpu_ops.cpp` | — | the same question for the **CPU**: scalar build vs AVX2 build |

## Build & run

```
nvcc -O3 -o flops.exe flops.cu
nvcc -O3 -use_fast_math -arch=native -o flops_tier1.exe flops_tier1.cu
nvcc -O3 -use_fast_math -arch=native -o flops_tier2.exe flops_tier2.cu
nvcc -O3 -use_fast_math -arch=native -o flops_tier3.exe flops_tier3.cu
nvcc -O3 -use_fast_math -arch=native -o flops_tier4.exe flops_tier4.cu
nvcc -O3 -use_fast_math -arch=native -o ints.exe ints.cu
nvcc -O3 -use_fast_math -arch=native -o ints_tier1.exe ints_tier1.cu
nvcc -O3 -use_fast_math -arch=native -o ints_tier2.exe ints_tier2.cu
nvcc -O3 -use_fast_math -arch=native -o ints_tier3.exe ints_tier3.cu
nvcc -O3 -use_fast_math -arch=native -o ints_tier4.exe ints_tier4.cu
```

`build.bat` builds and runs all ten. Every knob is a `-D` override, e.g.

```
nvcc -O3 -use_fast_math -arch=native -DACC=8 -DUNROLL=16 -DITER=400000 -o t4.exe flops_tier4.cu
```

## Results on this machine (GTX 1650 SUPER, cc 7.5, 20 SMs, 1280 cores)

Real clock under load: **~1875 MHz** (measured in-kernel with `clock64()` +
`%globaltimer`, and nvidia-smi agrees).

Clock-bound, so the numbers follow the clock almost exactly (stock vs +7% OC):

| what | stock (~1875 MHz) | overclocked (~2010 MHz) | % of its own peak |
|---|---:|---:|---:|
| tier 0 — FP32 SIMT naive | 4.77 TFLOP/s | 5.06 TFLOP/s | ~99% |
| tier 1 — FP32 SIMT tuned | 4.80 TFLOP/s | 5.12 TFLOP/s | ~99% |
| tier 2 — tensor cores FP16 acc | 1.03 TFLOP/s | 1.11 TFLOP/s | 3% (hardware) |
| tier 2 — tensor cores FP32 acc | 0.87 TFLOP/s | 0.93 TFLOP/s | 3% |
| tier 3 — packed FP16 | 9.45–9.51 TFLOP/s | **10.05–10.11 TFLOP/s** | ~99% |
| tier 4 — int8 dp4a alone | 9.55 TMAC/s | 10.19 TMAC/s (20.4 TOPS) | ~100% |
| **tier 4 — FP16 + int8 together** | **18.6 T-ops/s** | **19.8 T-ops/s** | **98% of issue capacity** |

With the overclock the card sits at 2010 MHz under load (measured in-kernel, and
nvidia-smi agrees), and throughput moved by the same ~6-7%: still clock-bound,
still ~98% of issue capacity, so the overclock buys exactly the clock ratio and
nothing broke (the dp4a stream stays bit-exact, 0 mismatches, which is the
cleanest canary for an unstable overclock).

Only caveat: sustained mixed fp16+int8 load runs at ~55-67 C and draw is well
under the 100 W limit, so the clock holds at 2010 MHz while loading - but it
drops to 1530 MHz when idle, so give the first launch of a session a warm-up
round before trusting the number.

Peaks at 1875 MHz: FP32 = 1280 x 2 x 1.875 GHz = 4.80 TFLOP/s, packed FP16 and
int8 dp4a = 2x and 4x MACs per instruction = 9.6 of each.

## Integer results (same machine, OC off, ~1877 MHz)

| tier | what | result | % of its own peak |
|---|---|---:|---:|
| 0 | int32 IMAD, naive | *7.55 T-MAC/s* — **invalid, loop folded away** | fake 341% |
| 1 | int32 IMAD, non-foldable | 2.36 T-MAC/s | 98% of 2.40 |
| 2 | int8 tensor cores | **not expressible in CUDA 13** (see below) | — |
| 3 | int8 `dp4a` | **9.48 T-MAC/s** = 19.0 TOPS | 99% of 9.61 |
| 4 | int32 + int8 together | 5.96 T-MAC/s | do **not** stack |
| 4 | int8 `dp4a` + packed fp16 | 9.32 T-MAC/s **+** 9.32 TFLOP/s = 18.6 T-ops/s | two pipes |

Integer peaks at 1877 MHz: 1280 cores x 1 IMAD = 2.4 T-MAC/s, x 4 int8 MACs
per `dp4a` = 9.6 T-MAC/s.

### It is an issue limit, not an ILP or register limit

Sweep of the accumulator count with the work held constant (`ITER` scaled so each
kernel runs the same ~55 ms, real clock 1877-1887 MHz in every row):

| accumulators per thread | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| int32 IMAD (tier 1), T-MAC/s | 2.39 | 2.39 | 2.40 | 2.40 | 2.40 |
| int8 `dp4a` (tier 3), T-MAC/s | 9.40 | 9.59 | 9.47 | 9.59 | 9.57 |

Two accumulators already saturate the pipe; more ILP buys nothing, which is what
"one instruction per core per clock" predicts. No spills at ACC=32 either
(64 registers, 0 bytes spill stores). Note the trap this sweep hid at first:
with `ITER` held fixed instead, ACC=2 looked 20% slower — but that kernel is
short, the boost clock had not ramped yet (1878 -> ~1830 MHz), and the % of
clock-scaled peak was 99% in every single case.

### Which tier 2 exists and which does not

For floats, tier 2 is the tensor core. For integers the equivalent is int8
`mma.sync ... satfinite.s8.s8.s32`, and CUDA 13.4 cannot express it:

1. `crt/mma.h` no longer has a `fragment<>` for s8 (f16/bf16/tf32/double only).
2. Hand-written `mma.sync` s8 PTX is rejected by ptxas 13.4 — *"Unexpected
   instruction types specified for 'mma'"* — for every shape and type order
   tried (`m16n8k32`, `m16n8k16`, with and without `.satfinite`, sm_75 through
   sm_90).
3. Nothing in the CUDA include tree mentions `m16n8k32`; `satfinite` survives
   only in the fp4/fp6/fp8 headers.

So `ints_tier2.cu` measures the tensor path that does work (fp16 WMMA,
1.04 TFLOP/s) and the integer ALU path (9.64 T-MAC/s) side by side: the tensor
cores are **9.3x slower than dp4a** here. Given that fp16 tensor runs at 3% of
the Turing spec rate on this card, int8 tensor would not have been the fast path
even if it were reachable.

## Same question, but for the CPU (`cpu_ops.cpp`)

How many integer MACs, float ops, and combined ops per second can the **CPU**
itself do? Same honesty rules: runtime LCG constants so nothing folds, verified
checksums, and a **measured** clock rather than a nominal one.

```
g++ -O3 -mfma -ffp-contract=fast -fno-tree-vectorize -fno-tree-slp-vectorize \
    -DSCALAR -o cpu_scalar.exe cpu_ops.cpp
g++ -O3 -mavx2 -mfma -ffp-contract=fast -o cpu_vec.exe cpu_ops.cpp
```

The scalar build measures the narrow units; the AVX2 build measures the 256-bit
ones. Auto-vectorization would blur the two together, hence the flags.

This box: **Intel Xeon E5-2620 v3 (Haswell), 6 cores / 12 threads, no AVX-512,
no VNNI**. Measured clock 2.55-2.65 GHz under load, from a scalar int32 IMAD
chain (Haswell issues exactly 1 IMAD/clk/core, so MACs/s per core *is* the
clock).

| unit | 1 thread | all threads | % of architectural peak |
|---|---:|---:|---:|
| int32 IMAD, scalar | 2.56 G-MAC/s | 12.8 G-MAC/s | ~83% of 15.5 (1/clk/core) |
| int32, AVX2 (`vpmulld`, 8 lanes) | 10.4 G-MAC/s | **50.2 G-MAC/s** | ~81% of 62 (8 lanes / 2 clk) |
| float FMA, scalar | 4.02 GFMA/s | 20.6 GFMA/s | ~66% of 31 (2/clk/core) |
| float FMA, AVX2 (8 lanes) | 27.0 GFMA/s | **147.5 GFMA/s** | ~59% of 249 (2 x 8 lanes/clk) |
| float FLOPS, AVX2 | 54.1 GFLOP/s | **295 GFLOP/s** | |
| int + float mixed, AVX2 | 14.3 G-ops/s | **84.5 G-ops/s** | |
| int + float mixed, scalar | 4.95 G-ops/s | 20.2 G-ops/s | |

### Answer for the CPU

* **integer: ~50 G-MAC/s** (int32, AVX2) — 12.8 G-MAC/s scalar
* **float: ~295 GFLOP/s** = 147.5 G-FMA/s (AVX2) — 41 GFLOP/s scalar
* **combined: ~84 G-ops/s**, integer and float at the same time

The GPU in this folder (18.6 T-ops/s) is therefore about **220x** the CPU. The
CPU's one conceptual win is that integer and float really do stack (separate
ports); on the GPU, int32 work and dp4a share one pipe and mixing *lowers* the
MAC rate.

Notes that changed the numbers:

1. **AVX2 needs independent chains.** With 4 YMM registers per stream the FMA
   loop ran at 0.68 instr/clk instead of 2/clk (latency 5 x 2 ports needs ~10
   chains). At 8 registers per stream AVX2 float went 13.9 -> 27.0 GFMA/s. The
   mixed kernel is capped at 4+4 because AVX2 has only 16 architectural YMM
   registers.
2. **This host is noisy.** 6-thread int32 swung between 9.0 and 13.5 G/s across
   identical runs (other tenants). Numbers above are best-of-N: the program
   takes best-of-9 internally, and it is worth running it a few times.
3. **Do not pin threads to cores here.** Pinning 6 workers to cores 0-5 gave
   7.4 G-MAC/s; letting the scheduler spread them over all 12 logical CPUs gave
   up to 13.5. Keeping both SMT siblings busy is faster on this box.
4. **AVX2 float does not reach its nominal-clock ceiling** (59%): sustained
   256-bit FMA drops the Haswell core clock (AVX licence), which a
   nominal-clock ceiling cannot see. The integer path is unaffected (81-84%).

## CPU vs GPU: which is for what (`latency.cu`, `chase.cu`, `cpu_latency.cpp`, `cpu_chase.cpp`)

Throughput tiers hide latency behind parallelism. These four measure the
**dependent** cases instead — one chain, nothing to hide behind — because that
is what "the CPU should do the sequential work" actually claims.

Per thread / per core, dependent chain:

| dependent op | CPU (1 core) | GPU (1 thread) | winner |
|---|---:|---:|---|
| int add | 0.38 ns (2.6 G/s) | not measurable, folds | CPU |
| int multiply | 1.15 ns (0.87 G/s) | — | CPU |
| fp32 FMA | 1.95 ns (0.51 G/s) | 2.2-2.4 ns (4.1-4.4 cyc) | CPU, 1.1x |
| packed fp16 FMA | — | 3.4 ns (6.2-6.4 cyc) | — |
| random dependent load, 64 MB table | **11.6 ns** | **105.2 ns** (197 cyc) | **CPU, 9x** |

Aggregate, all units busy:

| | CPU (6C/12T) | GPU (20 SM) | GPU/CPU |
|---|---:|---:|---:|
| int32 MAC | 50 G-MAC/s | 2.4 T-MAC/s | 48x |
| int8 MAC (`dp4a`) | none (no VNNI) | 9.5 T-MAC/s | — |
| float FLOPS | 295 GFLOP/s | 9.5 TFLOP/s | 32x |
| int + float together | 84 G-ops/s | 18.6 T-ops/s | 221x |

So the short answer is **yes for dependency-bound and irregular work, no for
feeding**: a CPU core has better per-thread latency than a GPU thread (1.1x on
FMA, 9x on dependent random loads, and it has branch prediction and OoO that a
warp does not), but it has only 12 threads to spend, while the GPU has ~20,000.
Anything uniform and parallel is 32-221x cheaper on the GPU; anything with a
serial dependency, branches, or pointer chasing is CPU work. And the CPU should
not be *feeding* the GPU data it could keep resident: PCIe gives ~12 GB/s here
against ~192 GB/s of GPU memory, so stage once and stay resident.

## The headline: 18.6 T-ops/s by using two pipes at once

Turing's integer units are a **separate pipe** from the FP32/FP16 units. So
`__hfma2` (FP32 pipe) and `__dp4a` (INT pipe) in the same loop run
simultaneously:

```
packed fp16 only   : 27.6 ms  ->  9.51 TFLOP/s
int8 dp4a only     : 27.4 ms  ->  9.55 TMAC/s
both, same loop    : 28.1 ms  ->  9.31 TFLOP/s + 9.31 TMAC/s  = 18.63 T-ops/s
```

Running both costs ~3% over running either alone, and delivers 98% of their sum.
The kernel is then limited by **instruction issue**, not by any pipe:

```
warp-instructions issued/s    : 1.455e+11
issue capacity (SMs x 4 x clk): 1.498e+11   -> 97% used
```

Since nothing on the CUDA cores does more than 4 ops per instruction (HFMA2) or
4 MACs per instruction (dp4a), and issue is saturated, **~18.6 T-ops/s is this
GPU's arithmetic ceiling**. There is no further trick available in CUDA C++ here.

## Per-tier notes

### Tier 1 does not beat tier 0
Tier 0 already runs 32 warps/SM, which hides FMA latency and keeps the FP32 pipes
fed even with the loop branch in the way. Loop overhead was never the bottleneck.
Config sweep (short kernels): ACC 4/8/8/16 x ITER 25000/12500/12500/6250, UNROLL
4/8/16/16 → 3748, 3812, 3778, 3814 GFLOP/s.

### Tier 2: tensor cores on this GPU are 5x SLOWER than plain FP32
WMMA FP16 gets 1.03 TFLOP/s, 3% of the ~35 TFLOP/s 20 Turing SMs should manage.
Checked before concluding:

* SASS is dense back-to-back `HMMA.1688`, 8 independent accumulators, no spills,
  no local memory in the loop.
* Scaling probe: 1 warp alone on an SM matches 32 warps on that SM, so it is
  neither latency nor occupancy bound.
* **cuBLAS `GemmEx` FP16 4096³ on this machine: 0.5 TFLOP/s** — slower than this
  kernel.

Hardware/driver, not code. Tensor cores here are a dead end.

### Tier 3: packed FP16 is the best single-pipe option
`__hfma2` does two fp16 FMAs in one instruction on the ordinary CUDA cores, so it
gets double FP32 issue rate. 8 `half2` accumulators = 16 chains, enough to keep
the pipe full. 9.5 TFLOP/s = ~99% of the packed-fp16 peak.

### fp16 facts the verifications caught (all real fp16 behaviour)
* Accumulating a tiny increment stalls: once the accumulator is ~0.03, a 1.6e-5
  step is below the fp16 ulp and the sum stops growing (tier 2 lands on exactly
  0.03125 = 2⁻⁵).
* A converging recurrence stops a few ulps *short* of its fixed point (tier 3/4
  land on 63 instead of 64, 196 instead of 192).
* The same loop with an FP32 accumulator matches the exact answer to 0.03%.
* int8 dp4a is exact — 0 mismatches over every sampled accumulator.

## Measurement gotchas that changed the numbers

1. **Launch overhead.** The same kernel reports 27% less at 1 ms than at 10 ms,
   because Windows/WDDM charges a fixed per-launch cost inside the timed window.
   Everything now does ≥ 8 ms of work per launch, and tier 4 uses ~28 ms.
2. **Clock drift between measurements.** Timing three kernels one after another
   let the clock drift and flattered one over another (fp16 measured 7.75 then
   9.10 TFLOP/s for identical code). Tier 4 times all three kernels
   **round-robin in the same rounds** and keeps the best.
3. **The driver's clock is not the real clock.** `cudaDevAttrClockRate` says
   1725 MHz; the card actually runs ~1875 MHz, which made honest kernels report
   "107% of peak". Tier 4 measures the real clock in-kernel and computes peaks
   from it.

## Answer to the original question

In one second, on this GPU, without any exotic tricks:

* **~18.6 T-ops/s** total arithmetic, by feeding the FP16 and INT pipes at once
  (9.3 TFLOP/s float + 9.3 TMAC/s int8)
* **~9.5 TFLOP/s** of actual floating point, with packed FP16
* ~4.8 TFLOP/s with plain FP32
* ~1.0 TFLOP/s with WMMA tensor cores (broken/cut on this GPU)
* 0.5 TFLOP/s with cuBLAS fp16 GEMM, for reference

Integers, same card:

* **~9.5 T-MAC/s** = **19 TOPS** with int8 `dp4a` (4 MACs per instruction)
* ~2.4 T-MAC/s with plain int32 (one IMAD, 1 MAC)
* both integer streams together: **5.96 T-MAC/s** — worse than `dp4a` alone,
  because IMAD and `dp4a` share one pipe
* int8 tensor cores: unreachable in CUDA 13, and the working fp16 tensor path is
  9x slower than `dp4a` anyway

Strictly "FLOPS" (float only): **9.5 TFLOP/s**. Strictly "integer MACs":
**9.5 T-MAC/s**, and you get both at the same time (18.6 T-ops/s total) because
packed fp16 rides the FP pipe while `dp4a` rides the INT pipe. Any bigger number
requires counting integer work as "flops", which is why vendors qualify their
peak numbers by precision and by what they count.

## What would be needed to go higher

Not code — hardware. On this GPU the issue width is the wall (tier 4 runs at
97-98% of it) and the tensor cores do not work. Real options: an RTX-class card
(10-50x tensor throughput), or Blackwell/Ada's higher per-SM issue rates. On the
software side the only remaining levers are micro: interleave the two streams
more evenly (measured 3% overhead vs. each alone, so < 3% to win) or shave the
loop counter further.
