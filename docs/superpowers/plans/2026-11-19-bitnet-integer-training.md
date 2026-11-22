# BitNet-Style Integer Training on a 4 GB Edge GPU -- Decision Record

**Status: closed.** Written 2026-11-19 as the implementation plan, executed to a shipped artifact, and
compressed to this record on 2026-11-21. What this file still answers: what was asked, what the answer
turned out to be, and what is left unbuilt. It no longer carries the per-task working log.

Where everything else lives:

- **Numbers:** `docs/MEASURED.md` is authoritative. Every rate below is repeated there with its
  verification line, and this file does not override it.
- **Code findings:** `docs/AUDIT.md`. **Current state:** `NOTES.md`.
- **The 2,895-line narrative** (per-task logs, the corrections to my own reasoning, the traps found by
  running rather than reading) is one git command away:
  `git show 2be80b2:docs/superpowers/plans/2026-11-19-bitnet-integer-training.md`

## Binding constraints

- GTX 1650 SUPER, cc 7.5, 20 SMs, 1280 FP32 cores, 4.00 GB VRAM, **no tensor cores (TU116)**.
- Every multiply in the forward and backward matmuls is an integer multiply-add: ternary (2-bit)
  weights, int8 activations, `__dp4a`. The float pipe carries only what is structurally float
  (norm, softmax, and -- after measurement -- wgrad).
- All measured, never assumed: integer rates from `ints_tier{1,3,4}.cu`, ternary from
  `probe_ternary.cu`, float from `flops_tier{1,3,4}.cu`. Throughput claims need kernels of >= 8 ms
  with an in-kernel clock and a verification line; a number without one is not a result.
- The host is shared and noisy, so gates are on deterministic quantities wherever one exists
  (bit-exact integers, coder lengths, parameter counts, SASS instruction presence). Absolute rates
  are advisory; a duplicated run is the unit of truth.
- Integer MACs are reported as T-MAC/s and never as TFLOP/s. The two conventions were once summed
  and produced a fake 18.6 T-ops/s ceiling.

## Measured ceilings this was built on

| engine | rate | note |
|---|---:|---|
| int32 IMAD | 2.40 T-MAC/s | baseline integer |
| packed fp16 `__hfma2` | 9.45 TFLOP/s | float pipe |
| **int8 `__dp4a`** | **9.66 T-MAC/s** | the plan's engine |
| dp4a, 2-bit packed ternary via LUT | 9.52-9.60 T-MAC/s | unpack is free (LDS is a different port) |
| dp4a + hfma2 fused, one kernel | 12.19 T-ops/s | each pipe drops to 6.09 |
| dp4a + hfma2 co-resident, two kernels | 18.6 T-ops/s | **mixed-unit sum; not a MAC rate** |
| fp32 through torch (cuBLAS) | 1.88 TFLOP/s | the thing to beat |
| int8 tensor cores | **not expressible** | TU116 has none |

Consistent MAC ceiling for this machine: **13.1 T-MAC/s** (dp4a 9.66 + hfma2 4.72 both saturated).
Co-residency measured +0.5%, so the 18.6 figure was retired as a hardware ceiling.

## What shipped, and what it cost

| item | value |
|---|---|
| reference config | vocab 8192, ctx 512, d 512, L 8, heads 8, ffn 2048, tied = **29,639,680 params** |
| reference run | val **1.4888** (ppl 4.43) at step 94,000 on 387M TinyStories tokens, ~9,500 tok/s, 2.08 GB, ~12 h |
| shipped artifact | `model_ref_codes.npz`, **8.86 MiB**, as-trained ternary weights + int8 activations, **val 1.5042** (2.1M held-out tokens; 1.4596 was the 16-batch sample) |
| 4-bit embedding variant | 6.82 MiB, val 1.4715, rejected on coherence (distinct-3 0.872, 5-gram loops) |
| compression floor | ternary entropy 1.583 bits/param = 5.5 MB, so entropy coding of ternary is dead |

The plan's time budget was **5x optimistic** (it forecast 2.5 h for an epoch and the epoch took 12 h).
The cause is instructive and general: the budget multiplied tokens by the kernel's peak MAC rate, while
the real rung is bound by host-side launch and Python overhead at ~0.8-1.2 T-MAC/s effective. A perf
plan that starts from kernel peak has to be discounted before it becomes a schedule.

## How each part resolved

**Part 0 -- why integer wins here.** Confirmed: dp4a is 4x int32 IMAD and 2x packed fp16 on the same
issue slot. The 1B-parameter scale-out was rejected with arithmetic: 72 days at this card's integer
peak, and 16 GB of optimizer state before activations even on a T4 (ceiling 150-300M params).

**Part 1 -- numerics.** Locked as planned: `gamma = mean(|W|)` per output channel, per-token int8
absmax activations, int32 accumulation, scales applied only in the epilogue. The overflow bound
`K <= 2^31/127` held with a deliberate `K <= 16384` guard. One correction from measurement: `gamma` is
a **parameter to be learned**, not a derived constant -- deriving it from the current weights makes
the step size load-bearing and the ternary codes unstable early in training.

**Part 2 -- integer GEMMs.** All three built and bit-exact against numpy int arithmetic:
`gemm_dp4a.cu` 4.13 T-MAC/s (42.7% of ceiling, 4x8 tile optimal), `gemm_dx.cu` 3.75 (91%),
`gemm_dw.cu` 3.42 (83%, operands token-major), `gemm_dw_f32.cu` 1.030. Integer attention was
deliberately **not** built: at ctx 512 attention is a small fraction of MACs, so it could not clear the
noise floor, and the rung existed to have the answer rather than the code.

**Part 3 -- the rest of the compression.** Checkpointing measured: 429 ms / 9,544 tok/s / 2,078 MiB
becomes 565 ms / 7,244 tok/s / **952 MiB**, a 54% capacity win that costs 24% speed. It is a capacity
lever, not a speed lever. int8 optimizer states were not needed at 30M and were not built.

**Part 4 -- scale plan.** Ran the reference configuration rather than a 60M scale-up: the rung reached
0.83-1.18 T-MAC/s effective, below the 80%-of-ceiling gate the plan set for scaling, and scaling a
low-efficiency kernel is how five hours becomes fifteen.

**Part 5 -- quality per parameter.** The two big levers held up: 8k vocabulary with tied embedding is a
1.7x parameter cut at ~zero quality cost (and 16k was measured and rejected: -0.6% tokens, -26%
throughput), and **depth sharing is real**: 4 unique blocks applied twice is -42.5% block parameters
for +0.0191 nats at reference scale, +0.049 at small scale on WikiText-2, flat across horizons, and 11%
faster steps. Distillation at equal size transferred nothing (+0.0355 soft-student, which is noise
territory). Structured factorisation and multi-token prediction were never built.

**Part 6 -- compression beyond ternary.** The bit-width frontier was measured and it **reversed** the
intuition: at equal bytes, ternary (5.0040) beats 4 levels (5.3476) and 8 levels (5.3659). Post-hoc
int8/4-bit quantisation of the *embedding* is valid where post-hoc int8 on the ternary masters is not
(gamma damping breaks it). Error-compensating rounding (OBQ) and the low-rank sweep were never built.

**Part 7 -- the experimental lab.** All four probes stayed unbuilt, and one premise was already
measured away: table lookups are free (LDS), so the LUT path runs at 99% of dp4a -- that was the
cheapest of the four to verify and it is the one that mattered.

**Part 8 -- smarter at fixed parameters.** AdamW stands (Lion lost at every learning rate, including
its retuned ones; SGD+Nesterov far behind; Muon gained -0.1877 nats and lost 23% step time, a tie on
quality-per-second). RMSNorm was a +0.0107 null. QK-norm cost +0.104. Attention ablation confirmed
the architecture is load-bearing (mean-pooled attention +3.0144, zeroed positions +2.2555).

**Part 9 -- the model as a codec.** `bench/codec.py` was built and the identity holds in the honest
direction (bits/token = loss/ln2), but the model-vs-brotli measurement was not run. Corpus work did
happen: exact duplicate removal found 15.11% of stories duplicated and **30.02% of the valid set leaked
into train**, which had to be fixed before any val number meant anything. Near-duplicate removal was
then measured dead: under 0.03% remain after exact dedup.

**Part 10 -- compression-as-intelligence.** Kept as reasoning, not built. The one actionable item,
selective backprop, remains the only local-learning idea with a real compute win, and it was not
implemented.

## Rejected, and the measurement that did it

| lever | measured | verdict |
|---|---|---|
| integer wgrad | +1.44 flat, +3.11 under the schedule (torch); 1.86x faster device step | rejected on quality; the device loop runs the float wgrad split, ~30% step time for a difference that did not reproduce |
| Lion optimizer | +1.2553 at lr 1, +0.3955 retuned up | rejected |
| Muon | -0.1877 nats, 23% slower steps | rejected: no gain per second |
| 16k vocabulary | -0.6% tokens, -26% throughput | rejected |
| ternary embedding QAT | +0.547 micro, +0.360 small | rejected |
| rank-96 factorised embedding | +0.614 | rejected |
| QK-norm | +0.104 base, +0.311 at 2x LR | rejected |
| RMSNorm | +0.0107 | null |
| post-hoc int8 on ternary masters | 7.04-7.64 val | invalid arm, not a lever |
| near-duplicate removal | <0.03% remaining | dead |
| KV cache for decode speed | 9.5e-07 correctness, 0 speed gain | kept for batching/kv quantisation only |
| 4-bit embedding | 6.82 MiB but distinct-3 0.872, repeats 5-grams | rejected on coherence; 8-bit ships |
| MoE, unstructured sparsity, fp8, entropy coding in the loop | no instruction-level gain on TU116 | rejected by arithmetic before any GPU time |

## Unbuilt, with the gate each would have to pass

- **OBQ error-compensating rounding** (Part 6): must recover half the RTN-vs-fp16 loss gap, or record
  the failure. Largest unexplored quality lever; no GPU hours spent yet.
- **Low-rank SVD sweep on the trained model** (Part 6): rank 0.7-0.85, keep what stays within +0.02.
- **Structured pruning (whole heads/neurons) with 2,000 steps of retrain** (Part 6): 10% expected.
- **Selective backprop** (Part 10): counted MAC saving of 33% at 50% backward, gated at +0.01 loss.
- **The model-as-codec comparison against brotli** (Part 9): the falsifiable prediction is
  ~0.45-0.55 bits/byte in domain and *worse than brotli* out of domain. Cheap and still unmeasured.
- **Byte-level tokenizer at equal parameters** (Part 9): hands back 4M parameters, costs ~1.3x
  sequence length. Never screened.
- **Reference retrain with depth sharing** (Part 5, the one decision pending): projected ~6.6 MiB
  artifact at ~1.48, or ~4.5 MiB with a 4-bit embedding. 12 h local.

## Rules this project earned

1. Gate on deterministic quantities; treat timing as advisory and a duplicated run as the truth.
2. Report integer MACs as T-MAC/s, floating point as TFLOP/s, and never sum the two.
3. A test that passes only against a stub is not a test.
4. Verify a detector can see a known positive before trusting its null.
5. One GPU job at a time: two trainers on one 4 GB card slow both 2-3x and the numbers still look
   plausible.
6. Check the expected effect against the noise floor before paying for a run, and quote the cost in
   minutes first.
7. A perf estimate built on kernel peak must be discounted by the measured end-to-end efficiency
   before it becomes a schedule.
8. Every exported C entry returns a status code and every Python wrapper raises on non-zero.
