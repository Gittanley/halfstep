# FLOAT_OPS: a measured small-LLM stack on a 4 GB edge GPU

One machine, one 4 GB card, no tensor cores. The question was never "can a small model be trained"
but "which of the levers people claim matter actually move the numbers here, and by how much". Every
figure below was measured on this box; the full protocol, harness and per-arm tables live in
`docs/MEASURED.md`, and the dead ends are in `docs/GRAVEYARD.md` under the lever that was refused.

**Hardware.** GTX 1650 SUPER (TU116, sm 7.5, 20 SMs, 1280 FP32 lanes, **no tensor cores**), 4.00 GB
VRAM, CUDA 13.4, Windows WDDM. Xeon E5-2620 v3 (6c/12t, AVX2), 15.8 GB RAM. Python 3.14.8,
torch 2.14.1+cu130.

## 1. What the arithmetic can do

| pipe | measured | note |
|---|---:|---|
| fp32 FMA | 1.878 TFLOP/s | cuBLAS, the practical ceiling |
| packed fp16 | 0.435 TFLOP/s | 0.48-0.50 of the int pipe across runs |
| `__dp4a` int8 | 9.48 T-MAC/s | 99% of the 9.66 integer peak |
| 2-bit ternary MAD | 9.60 T-MAC/s | 99.4% of peak |
| int8 tensor cores | **not expressible** | TU116 has none; an emulated `mma.sync` on a T4 measured 1.1% of peak |

Consequence that shaped everything: integer MACs with `dp4a` are ~5x fp32 FMA, so a ternary/int8
model trained in torch is limited by the fp32 matmuls, not by the quantisation.

## 2. The stack that shipped

| item | value |
|---|---|
| architecture | GPT-2-shaped body, 8 blocks, d 512, ctx 512, tied embedding, vocab 8192 |
| params | 29,639,680 |
| weights | ternary {-1,0,+1}, per-row gamma, trained by QAT in torch (`--qat acts`) |
| activations | int8 per token, absmax |
| projections at inference | `dp4a` GEMMs (bit-exact against the torch reference) |
| artifact | `model_ref_codes.npz`, **7.45 MiB**, mixed embedding (30% of rows at 8 bits, rest at 4) |
| quality | **1.5050 nats / 0.5159 BPB**, ppl 4.50, top-1 60.93%, distinct-3 0.979 (`sha256_16 78943033c09321ed`) |
| training | 94,000 steps, 385.25M tokens, ~12 h, 2.08 GB allocator |

Protocol note that matters: the recorded 1.4888 / 1.4596 figures come from a 16-batch (65,536-token)
evaluation with a 0.05-nat half-width. On 2,097,152 held-out tokens (batch s.e. 0.0002) the same
weights score **1.5050** (0.5159 BPB). The larger number is the honest one, and `bench/score.py`
now prints the protocol and the artifact hash with every row so a stale number cannot be quoted.

## 3. Compression frontier (what a byte costs)

Ternary blocks sit at the entropy floor: 5.86 MB for the body, 0.207 bytes/param, against a measured
entropy bound of 0.20. The remaining bytes are the tied embedding, and it is the only place where a
byte has a price:

| table | MiB | nats | saved |
|---|---:|---:|---:|
| fp32 projection of the same model | 104.77 | - | - |
| int8 embedding, all rows | 8.86 | 1.5042 | baseline |
| 4-bit embedding (nibble packed) | 6.82 | 1.5169 | 2.04 |
| 15% of rows at 8 bits | 7.14 | 1.5061 | 1.72 |
| **30% of rows at 8 bits (shipped)** | **7.45** | **1.5050** | 1.41 |

Marginal cost of the mask: 0.005 nats/MiB at 10-15%, 0.0025 nats/MiB at 20-30%. Blocks cost 0.00049
nats/MiB, so embedding bytes are 5-10x more expensive per byte and the allocation is already at the
corner. Corollary measured this session: pricing the low rows at 3 bits instead of 4 buys 0.35 MiB
for +0.0064 nats (0.018 nats/MiB), which is worse than simply keeping more rows at 8 bits -- so the
mask, not the bit depth of the low rows, is the instrument.

Coherence is the hard floor, not the loss: the 4-bit table reads as coherent prose by loss
(+0.0127) but its distinct-3 collapses from 0.979 to 0.877 with 5-gram repeats. 8.86 MiB was
rejected for that reason and the mask exists so that fewer rows pay it.

## 4. What moved quality, and by how much

Gates: paired micro screen on wt2, s.d. 0.16-0.20, so n=3 resolves ~0.2 nats; reference rung on
TinyStories, ~0.01 nats.

| lever | delta | verdict |
|---|---:|---|
| repetition, 1 -> 3 epochs on wt2 | **-0.52 nats** | the largest cheap lever on a small corpus |
| more tokens at reference (24M fresh vs 12M twice) | **tie, +0.0026** | repetition does not overfit at this range |
| depth sharing (loop4, 4 unique blocks of 8) | +0.0191 | **-42.5% params, -11% step time**; penalty shrinks with scale |
| SwiGLU at micro / small | -0.052 / -0.055 | but 2-15% slower and half the gain under the int path |
| wider batch at equal wall clock | -0.0661 | at equal tokens it costs +0.188 |
| capacity 4.7 / 13 / 29.6 / 66M | 5.94 / 5.65 / 5.63 / 5.80 | more params stopped paying by 30M on wt2 |
| ternary vs 4-level vs 8-level at equal bytes | 5.0040 / 5.3476 / 5.3659 | ternary wins outright |
| int8 embedding / int8 position | +0.0187 (small), +0.0001 (reference) | free bytes |
| ternary embedding QAT | +0.547 | rejected |
| rank-96 factorised embedding | +0.614 | rejected |
| share_attn (one qkv+proj for all depths) | -0.073 +/- 0.087 | null at -24.8% block params |
| share_mlp | +0.367 | rejected; capacity lives in the FFN |
| RMSNorm, QK-norm, MTP-2, Lion, Muon, SGD | +0.011, +0.104, +2.05, +0.36..+1.26, -0.188 but 23% slower, +2.22 | all rejected |

## 5. What did not move quality

Measured and closed this session in the offline testbed (`bench/mathlab.py`, pinned to the real
forward by a test): per-channel activation scales, block/group scales on already-ternary weights,
error feedback and stochastic rounding, Hadamard rotation as a quality lever (it is an outlier fix
only), linear attention / FAVOR+ (its error is set by the norm of the feature argument: 0.44 at the
trained model's scale 77.4, against 0.017 at 0.64), power-of-two activation scales, folding norm
gains, fp8/bf16 formats, asymmetric ternary (+0.0028, under the reference gate).

The pattern: architecture and format choices moved the loss by <= 0.05 nats at this size, while
tokens and repetition moved it 0.3-0.5. Anything that needs a retrain to show 0.01 is not worth a
12-hour run on this corpus.

## 6. The loss law, and why it did not transfer

Fitted on the ladder (4.7/13/29.6/66M at 2.15M tokens), rms 0.0008:

    L(N, D) = E + A*N^-alpha + S*N*(Dref/D) + B*(D/1e9)^-beta
    alpha = 0.805, A = 2.1857, S = 0.006733/M, Dref = 2.15e6

Two falsifiers were run. The repetition term (beta 0.35 predicts -0.066 nats for 12M tokens twice)
was **falsified**: measured -0.2964, and a fresh 24M pass ties it at +0.0026, so the regime is a
compute law with no repetition penalty in this range. The whole form was then falsified out of
sample: it predicts loop4's reference penalty at +0.0649 against a measured +0.0191, and no alpha in
-0.40..0.80 reconciles that, because every ladder arm saw the same starved 2.15M-token budget.

What survives is the shape (a saturating N term plus a data term), the 29.6M ceiling from two
full-scale points (1.1791 nats at beta 0.35, 1.3317 at 0.50), and the rule that a param-per-quality
decision must be confirmed at the token budget it will be trained at.

## 7. Where the step goes

Reference rung, batch 8x512: 470 ms/step eager, 9,538 tok/s (11,016 with `torch.compile`,
faithful to 7.6e-05). Forward+backward is 430 ms of it, i.e. 1.69 TFLOP/s = 90% of what cuBLAS fp32
reaches on this card. Attention is 251 ms of the step (fused bwd 183); torch already skips the causal
triangle. Checkpointing trades 54% of the VRAM for 32% of the step time. The integer path, batch 32
with checkpointing, reaches 991 ms for 16,527 tok/s (1.48x) at 2,761 MiB.

A hand-written dp4a attention kernel is priced but not built: the forward is a settled loss in fp32
(3.028 ms against SDPA's 1.370), and the backward needs 0.45+ T-MAC/s before it can train.

## 8. What is open

- **combo retrain** (4 unique blocks of 8, shared attention: 13,902,848 params, projected 5.81 MiB at
  8-bit embedding). Dry-run verified end to end: 380 ms/step, 812 MiB, export round trip exact. This
  is the only change that alters what ships.
- **8-bit Adam state** (`trainer/opt8.py`): fp8 e4m3 for m plus 8-bit log2 for v, 2.19 bytes/param
  against 8, final excess loss 0.99 of fp32 Adam on curvature spanning 14 decades. Takes the state
  from 2.0 GB to 1.09 GB; arms not yet run.
- tensor cores (T4: 1.1% of peak with hand PTX, needs cutlass-grade pipelining), MoE (3.6-12x cost
  per active FLOP, needs grouped GEMM), RoPE for context past 512, doc-boundary masking (needs a
  shard rebuild), `lm_eval` on the artifact.
