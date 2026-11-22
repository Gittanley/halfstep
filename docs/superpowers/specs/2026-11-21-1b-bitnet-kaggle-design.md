# 1B BitNet-alike English model, trained on Kaggle -- design (draft, awaiting pick)

Status: **C approved** (2026-11-21). Corpus: FineWeb-Edu sample-10BT (English, deduplicated,
ODC-By) with WikiText-103 held out for the probe. Objective: **capability per parameter**, which is
why sharing levers win ties over FLOP-saving levers. The measured inputs are in `docs/MEASURED.md`; the numbers below
labelled **(measured)** come from this repo, **(est)** are arithmetic from known rates, and **(lit)**
is literature range.

## Intent

One 1B-parameter, English-only, BitNet-alike language model that punches above its parameter count,
trained on Kaggle's free T4 (16 GB, ~30 GPU-hours/week). Local machine only runs tests up to ~25 min.

## The two hard constraints, stated plainly

**(1) A dense 1B cannot fit a 16 GB card with fp32 Adam.** Params 4.0 GB + grads 4.0 GB + Adam m/v
8.0 GB = 16.0 GB before a single activation. Every viable path therefore changes one of those terms:
8-bit optimizer states, CPU offload, or sparse updates that touch only active experts.

**(2) Compute, not memory, is what kills dense 1B on Kaggle.**

| model | FLOPs/token | T4 at 20 TFLOP/s (est, 30% MFU) | 30 h/week | Chinchilla 20B tokens |
|---|---:|---:|---:|---:|
| dense 1B | 6.0e9 | 3,300 tok/s | **360M tokens** | **55 weeks of full quota** |
| 1B total, 180M active (MoE) | 1.1e9 | 18,200 tok/s | **2.0B tokens** | 10 weeks, and 2-4B tokens is a usable model in 1-2 weeks |

Dense 1B is not "slow" on Kaggle; it is outside the free tier by an order of magnitude. A sparse 1B is
inside it. That single line decides the architecture.

## Is BitNet-alike reasonable at 1B? Yes, for storage and quality; and it does not change the verdict

- **Storage:** 1B ternary = 250 MB of codes + scales, ~300 MB artifact **(est)**. That is the whole
  point of a BitNet-alike and it holds at any scale.
- **Quality:** (lit) BitNet b1.58 trains 700M-3.9B at fp16/bf16-equivalent quality; **(measured here)**
  ternary at 29M cost +0.0096 nats and the shipped artifact is ternary at val 1.5042. No red flag at
  1B, and none of the 4-bit embedding style damage applies to weights.
- **Training compute does not shrink.** BitNet's own recipe trains with fp16/bf16 matmuls and
  straight-through estimation; the ternary kernels are an *inference* story. On T4 that means fp16
  tensor cores, which T4 has and our local TU116 does not. So BitNet-alike is compatible with the
  plan, and it is *not* a way around the compute table above.
- **Local consequence (measured today):** fp16 autocast on TU116 is 4.4x slower (10,031 -> 2,279
  tok/s) for a 26% VRAM saving (1,962 -> 1,445 MiB). fp16 is a Kaggle-only choice; local runs stay fp32.

## Three approaches

**A. Dense 1B BitNet, many weeks.** D1024? No: a 1B dense in this family is D=2048, L=24, ffn 8192,
V=32768 (1.07B). Memory needs 8-bit Adam + gradient checkpointing + activation offload to fit 16 GB.
Quality ceiling is the highest. Cost: 40-70 weeks of full quota for 10-20B tokens. **Verdict: honest but
not deliverable.**

**B. Sparse 1B BitNet: 1B total, ~180M active (recommended).** 16 FFN experts of 64M, top-2 routing,
plus one always-on shared expert; attention dense; ternary weights + int8 activations; fp16 STE on T4.
Memory: masters 4.0 GB (fp32, needed for STE), grads streamed per expert 0.5 GB, 8-bit Adam 2.0 GB,
activations with checkpointing 2-3 GB -> ~9-10 GB, fits 16 GB. Compute is the 18,200 tok/s row:
**2-4B tokens in 1-3 weeks of quota**, which is a genuinely useful small English model, and it is
literally 1B parameters on disk. Gate: must beat a 180M dense model at equal tokens by >= 0.02 nats,
otherwise the sparsity is decoration and we ship the dense 180M instead.

**C. Two-stage: dense 300M BitNet now, grow to 1B later.** A 300M dense BitNet at 6.6e8 FLOP/token is
~30,000 tok/s (est) -> 3.2B tokens/week: a complete, strong English model in 1-2 weeks. Growth to 1B by
expert replication (MoE-ify the FFN) reuses the checkpoint as the sparse model's initialisation. This
gives a shippable artifact early and the 1B path afterwards, with the same code.

## Memory budget for B (16 GB T4, ~15 GB usable)

| item | bytes | note |
|---|---:|---|
| fp32 masters (STE needs them) | 4.0 GB | unavoidable for ternary QAT |
| gradients, fp16, streamed per expert | 0.5 GB | only active experts materialise |
| 8-bit AdamW m/v + block scales | 2.0 GB | (lit) lossless enough at this size |
| ternary code copy for the forward | 0.25 GB | regenerated each step, cheap |
| activations, batch 4 x 1024, checkpointed | 2-3 GB | (est) from the measured 952 MiB at 29M |
| CUDA context + workspace | 1.0 GB | measured 311 MiB desktop plus allocator slack |
| **total** | **~9.8 GB** | leaves headroom for kernel autotune |

## What is BitNet-alike here, precisely

- Ternary {-1,0,+1} weights, per-output-row absmean gamma, int8 per-token absmax activations, scales
  applied in the epilogue, STE -- the b1.58 recipe already implemented and measured in this repo.
- Body: pre-RMSNorm, RoPE, SwiGLU, GQA (all standard 2025-26 practice), no biases.
- Novel/borrowed levers to test, each gated: per-depth gamma under depth sharing; rank-8 fp16 residual
  delta on the idle float pipe (unbuilt, planned as S3); MTP k=2 head; selective backprop; EMA;
  curriculum seq length; expert-choice routing as an alternative to top-2.

## Staged plan and where each stage runs

| stage | where | cost | gate |
|---|---|---|---|
| 1. MoE + BitNet plumbing at small scale (param equality, router collapse detection, 8-bit Adam) | local | tests, minutes | 200 tests stay green |
| 2. Dense 300M BitNet arm (C) | Kaggle | 1-2 weeks quota | val loss and coherence vs the 29M reference |
| 3. MoE-ify, 1B total / 180M active, 20-step dry run | Kaggle | 40 min | fits 16 GB, loss finite, MFU printed |
| 4. Full B run, 2-4B tokens with resume | Kaggle | 1-3 weeks quota | beats dense 180M at equal tokens by 0.02 nats |
| 5. Export + coherence + throughput table | local | 1 h | artifact size, tok/s, distinct-n |

## Measured before any large run: torch MoE is not the sparse path (2026-11-21)

The reference rung, 20 steps, same shards and seeds, `--experts N`:

| arm | total params | tok/s | peak VRAM |
|---|---:|---:|---:|
| dense MLP | 29,639,680 | **10,249** | 1,962 MiB |
| 4 experts, top-1 | 96,764,928 | 2,847 | 3,402 MiB |
| 2 experts, top-2 | 63,202,304 | 2,172 | 3,638 MiB |
| 4 experts, top-2 | 96,764,928 | **839** | **4,045 MiB (at the 4 GB cap)** |

Per active FLOP, routed experts cost 3.6-12x more than dense in torch: a per-expert gather issues small
matrix multiplies, and at 96.8M fp32 the optimizer state alone puts the run at the VRAM ceiling. So:

1. **A grouped-GEMM kernel is a prerequisite** for stage 3-4 of this plan (2-4 sessions of CUDA work),
   not an optimisation to add later.
2. Local runs cannot host a 1B model at all, even sparsely: 96.8M fp32 already peaks at 4.0 GB.
3. This does not change the compute arithmetic, which is what the C-vs-B decision rested on.

## Open choices for you

1. **B (sparse 1B first)** or **C (dense 300M first, grow into 1B)**? B is the literal request; C ships
   a usable model sooner and still reaches 1B.
2. Corpus: English-only general means something like a 2-10B token mix (FineWeb-Edu / Dolma / Pile
   subset). Kaggle quotas make dataset choice a download-size decision too.
3. Does "punches above its weight" mean capability per parameter, or capability per GPU-hour? They pick
   different winners when the quota is the budget.
