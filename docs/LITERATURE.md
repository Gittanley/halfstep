# Literature: what was read, what it changed

Written 2026-11-28 after a reading pass over the 25-paper list that motivated it. Two honesty rules
apply here: a paper is listed as **read** only if its abstract or body was actually fetched in this
session, and every "changes here" line names the `docs/MATH.md` row, the `docs/OPERATORS.md` row or the
plan item it touches. Papers not fetched are listed at the end as **not verified** — do not quote them.

---

## 1. What the exporter actually is (and is not)

**BitNet b1.58** (Ma et al., 2024) — fetched. Convention: `gamma = mean|W|` per tensor and the dead zone
is `|W_ij| <= gamma`, i.e. the threshold IS the cell value.
**TTQ** (Zhu et al., 2016) — fetched (blog derivation of eqs. 1-3). Two learned asymmetric cells
`W^p, W^n`, a separate learned threshold `delta`, and a **piecewise-scaled STE**: the master-weight
gradient is multiplied by `W^p` / `1` / `W^n` depending on the region the weight is in.

What this repo does: `trainer/qat.py::ternary_ste` uses fixed cells `{0, +-gamma}` with a dead zone at
`t * gamma` and **t = 0.5**, which is neither BitNet's `t = 1` nor TTQ's learned `delta`. So:

- **MATH 1.36 is correct but narrow.** "t = 0.5 is the MSE optimum" holds *for fixed cells at +-gamma*,
  which is this exporter's design. Under BitNet's rule the cell value equals the threshold, and under
  TTQ both are trained, so the optimum moves. The caveat already recorded in 1.36 is exactly the TTQ
  setting; TTQ is the literature form of "learn the cell value", not a different question.
- **Our kernel is TTQ's scaled STE, continuous and row-normalised.** TTQ scales by a per-region constant;
  we scale by `k = (1 + a(2g-1)) / mean_row(k)` where `g = |w|/gamma`. Same idea, one parameter `a`, and
  mean 1 per row so it is a reshaping rather than a learning-rate change (F31).
- **New literature-backed statement worth keeping:** because `k > 0` everywhere (test
  `test_boundary_kernel_is_a_pure_reshaping`), the kernel can never flip the sign of a coordinate of the
  coarse gradient. That is the condition Yin et al. (2019) give for an STE to stay positively correlated
  with the population gradient — so the boundary lever is a *valid* STE modifier, not a gradient hack.
  (Yin 2019 fetched: two-linear-layer binarised-ReLU analysis, coarse gradient vs population gradient.)
- **Oscillation is a known failure mode, with a known remedy.** "Reducing the Side-Effects of Oscillations
  in Training of Quantized YOLO Networks" (Gupta & Asthana, WACV 2024, fetched) names the phenomenon we
  measured as the bump-mass decay: weights crossing the quantisation boundary back and forth under the
  STE, degrading QAT at 4 bits and below. Their remedy is an **EMA update of the QAT (shadow) model** plus
  a single correction epoch. This repo has no shadow-weight smoothing, so this is the cheapest untried
  lever in the quantiser: plan item **P2.7**.

## 2. Optimizers

**Muon** (Jordan, 2024) — fetched, source read. Confirms, from the source rather than by inference:
`NewtonSchulz5` coefficients `(3.4445, -4.7750, 2.0315)` (FORMULAS F28 matches exactly), bf16 cast, the
transpose-if-wide trick, and the explicit instruction that "scalar and vector parameters, as well as the
input and output layers, should be optimized by a standard method such as AdamW". That is the same
conclusion this repo reached by measurement (`muon_batch_noemb` ties/beats per-matrix, MEASURED
"Muon parity once batched+noemb"), and it is the reason the `_noemb` arm exists. Nothing to change.

**Lion** (Chen et al., 2023) — not fetched; already measured here: lr/5 and lr/10 lose +0.5799/+0.3955
nats at equal steps. The symbolic-search comparison stands on our own numbers, not on the paper.

**AdamW / Nadam / AdaBound / Shampoo / SOAP** — not fetched. Baseline AdamW math is F27 and its cost is
priced (16 ms of the 204 ms step). The 2D-preconditioner family (Shampoo/SOAP) is not on the plan: our
step is MAC-bound, and law 1.29 would charge any extra per-step work against the gain.

## 3. Scaling and precision

**Broken Neural Scaling Laws** (Caballero et al., 2023) — fetched. Its claim is that a *smoothly broken*
power law (and, in general, several regimes with power-law floors) extrapolates better than a single power
law on tasks with inflection points or floors. This directly bounds **MATH 1.37**:

- Our "one regime" result is a statement about *the span we measured* (up to 60k steps, curves >= 2,000
  points). BNSL says a floor (or a break) beyond that span is expected, not exceptional, and our own
  measurement that **a lever's gap does not extrapolate** while the level does is precisely the
  multi-regime case. The row is now scoped: single-regime inside the measured span, no claim past it.
- Practical consequence for the shipped artifact decision: extrapolating the 7.451 MiB / 1.5050-nat
  artifact's curve beyond the recorded steps is now explicitly forbidden rather than merely unwise.

**Scaling Laws for Precision** (Kumar et al., 2024) — fetched. Two claims matter here: lower precision
reduces a model's *effective parameter count*, and **post-training quantisation damage grows with the
number of training tokens** (eventually making more pretraining data harmful at a fixed low precision).
This repo has the exact experiment that tests the second claim on our own format: measured emb damage at
90k steps is +0.0127 / +0.0759 / +2.9009 nats at 4 / 3 / 2 bits. If the paper's trend holds here, the same
post-hoc quantisation applied to a *shorter* checkpoint must cost less. Plan item **P2.8** (CPU only):
run `bench/quant_damage.py`-style scoring on an early checkpoint and on `ck.pt-090000.pt`, same rows, and
fit the damage against logged tokens. This changes what P3.2 (train emb at 4 bits) is worth: if damage
grows with tokens, training at 4 bits is more valuable late, and any early-rung measurement understates it.

## 4. Architecture and KV

**KIVI** (Liu et al., 2024) — fetched: keys should be quantised **per-channel**, values **per-token**,
because key outliers live in a few channels while value outliers live in a few tokens. This matches, from
the other direction, this repo's measurement that a low-rank KV delta works **in K but not in V**
(MEASURED "KV low-rank in K not V"). It also predicts the kv8 arm's near-zero damage (+0.000033) is not a
coincidence of our corpus: keys are the axis-aligned-friendly side. No change to a formula; the
asymmetry is now explained rather than observed.

**GQA / RMSNorm / SwiGLU / FlashAttention-2** — not fetched this session (RMSNorm is F3; GQA is P2.1;
SwiGLU is P3.4; FlashAttention's launch/memory-bound argument is the same statement as MATH 1.31b's
`t0` term, which we measured at 32.4 ms on this card).

**μP** (Yang et al., 2022) — not fetched. It is the reference for "transfer hyperparameters across width
without re-sweeping", which is what MATH 1.20/1.35 does with the invariant `G` instead of `a`. Noted as the
literature form of our measured result (a pinned `a` does not transfer, the held `G` does) — no change.

## 5. Kernels

**CUTLASS / dp4a / LUT-GEMM / BitNet.cpp** — not fetched. Our own numbers already set the target: the
int8 pipeline measures 0.73 T-MAC/s (1.1% of the card's 1.88 TFLOP/s fp32 peak), NS is launch-bound at
0.45 TFLOP/s, and the step's constant term `t0 = 32.4 ms` is the launch cost the kernel work (P3.6/P3.7)
must remove. The literature question — register packing without dequantisation — is a design choice for
whoever writes the kernel; it does not change a law here.

---

## Sources fetched in this session

- arXiv:2210.14891 — Broken Neural Scaling Laws (Caballero et al., 2023).
- ICLR 2025 PDF / arXiv:2411.04330 — Scaling Laws for Precision (Kumar et al., 2024).
- arXiv:1903.05662 — Understanding STE in Training Activation Quantized Neural Nets (Yin et al., 2019).
- kellerjordan.github.io/posts/muon/ — Muon (Jordan, 2024), definition + code.
- arXiv:2402.02750 — KIVI (Liu et al., 2024).
- BitNet b1.58 topic page (formalism: `gamma = mean|W|`, dead zone `|W| <= gamma`).
- TTQ derivation page (eqs. 1-3: learned asymmetric cells, learned threshold, piecewise-scaled STE).
- WACV 2024 PDF — Reducing the Side-Effects of Oscillations in Training of Quantized Networks (EMA fix).

## Not verified in this session — do not quote as read

BitNet (Wang et al., 2023); Bengio et al. 2013 (STE origin); BinaryConnect; LQ-LoRA / QLoRA / GPTQ;
Adam (Kingma & Ba); Nadam; AdamW; AdaBound; Lion; Shampoo; SOAP; Kaplan et al. 2020; Chinchilla;
μP; GQA; RMSNorm; SwiGLU; FlashAttention / FlashAttention-2; CUTLASS / LUT-GEMM / BitNet.cpp. Several of
these are already implemented and measured here (F3, F9, F27, F28, Lion's refusal), so the citations would
be for prose, not for a number.

## What the reading changed in the repo

1. MATH 1.37 scoped: one regime inside the measured span only; BNSL predicts a floor beyond it, and our
   gap failure is that case.
2. MATH 1.36 scoped harder: `t = 0.5` is optimal for *fixed cells*, not for BitNet's threshold-equals-cell
   convention and not for TTQ's learned cells + threshold. TTQ named as the concrete "learn the cell" arm.
3. New statement: the boundary kernel is a valid STE modifier because `k > 0` (Yin 2019's condition),
   checked by an existing test rather than argued.
4. New prediction to test (P2.8): quantisation damage should grow with training tokens (Kumar 2024);
   testable on two checkpoints with no GPU.
5. New lever to test (P2.7): EMA shadow-weight smoothing, the oscillation literature's remedy for exactly
   the bump-mass decay we measured (MATH 1.35b).
6. KIVI explains the measured K-vs-V asymmetry; no formula change.

## Pass 2 (2026-11-28 18:2x): 9 sources fetched, 20 deferred

Read (abstract + the section that touches a measured law here):

| source | what it says that this repo needed |
|---|---|
| Nagel et al. ICML 2022, arXiv:2203.11086, "Overcoming Oscillations in QAT" | quantised weights oscillate between adjacent grid points at <=4 bits; the cost is inference-time BN-stat damage plus training noise; their remedies are **oscillation dampening** and **iterative weight freezing**. This is the same phenomenon as our measured bump-mass collapse under GCtrl (MATH 1.35b), but their variable is a per-weight latent state, ours is the mass `p`; their dampening term is the concrete alternative to our controller (`p_inf ~ 0.0483 G^-0.87`) if P2.7 is revived |
| Esser et al. LSQ, arXiv:1902.08153 | gradient scale for a learned step size goes as `1/sqrt(N * Q_P)`. The boundary kernel is a *relative* per-weight scale (unit row mean), so it has no `N`-dependent gain to correct; LSQ's rule applies only if we learn the cell (TTQ direction), not as-is |
| Defazio et al. 2024, arXiv:2405.15682, Schedule-Free | dual iterate averages remove the stopping-step `T` from the schedule. Our F26 cosine decay needs `--steps`; a schedule-free arm is a legitimate cheap test of whether the recorded horizon dependence is the schedule's fault |
| Yang et al. arXiv:2203.03466, Tensor Programs V (muP) | optimal HPs stay fixed across width under muP, so tuning transfers. Our `p = 0.0520` at init (micro and small) against `0.0905` at the reference rung is exactly the non-transfer we measure at fixed parametrisation; a muP-parametrised GCtrl target is the principled fix if the rung sweep is ever extended |
| ParetoQ, arXiv:2501.xxxx (repo `facebookresearch/ParetoQ`) | unified 1-bit / 1.58-bit / 2-bit / 3-bit / 4-bit QAT comparison; 1.58-bit is a distinct regime, not an interpolation. Supports our stance that damage has no smooth law in bit depth (MATH 1.24) |
| Bernstein & Newhouse arXiv:2410.21265, Modular Duality | the gradient is a dual vector, and Muon is the linear-layer case of a per-layer-norm duality map. Explains law 1.34 mechanically: a spectral (norm-based) map has no room for a per-weight modulation, so the boundary kernel's selectivity is projected away rather than rescaled |
| Tao et al. arXiv:2407.13623, Scaling Laws with Vocabulary | vocab size has its own compute-optimal law and larger models deserve larger vocabularies. Our recorded "+0.16 BPB at vocab 4096" refusal is consistent with the direction; the law is the tool for choosing 4096 vs 8192 at 29.6M if that ever gets revisited |
| Wang et al. arXiv:2504.18415, BitNet v2 | online Hadamard rotation before activation quantisation makes activations 4-bit-able by removing outliers. Relevant to activation side only; our ternary weights are unaffected |
| Liu et al. arXiv:2402.14905, MobileLLM | deep-and-thin beats wide-and-shallow below 1B, and layer/block weight sharing helps. Directly supports the depth-sharing placement arm (P1.4) |

Deferred, not read (free-tier search budget exhausted; re-do after 03:00): Gong DSQ, Panferov Quest, Yang
Tensor Programs IVb, Bordelon CompleteP/Depth-muP, Cutkosky Mechanic, Mishchenko Prodigy, Cranmer PySR paper
(we use the code), Brunton SINDy 2016, BitNet a4.8, T-MAC, Jia Turing TU116, Foret SAM, Cohen EoS, Tseng/
Ashkboos Hadamard, Power/Nanda grokking, Li/Aghajanyan intrinsic dimension, Duda ANS, DeepNet, Allen-Zhu
Physics of LMs 2.1/2.2, TinyGSM, Orca-Math, SmolLM2, Looped Transformers.

One of those is already answered by measurement instead of a paper: the base-3 radix packing question
(Duda ANS) is settled in `docs/MEASURED.md` 18:26 -- -1.9% on the block payload, 0.4% off the entropy floor.

## What pass 2 changed in the code

The only one that was cheap enough to land immediately: **oscillation dampening** (Nagel et al. 2022).
`trainer/qat.py::ternary_boundary` takes `dampen` and adds `dampen * (w - Q(w))/gamma` to the backward pass
only -- `(w - w.detach())` carries value 0 and gradient 1, so the forward value is still exactly
`ternary_ste`'s codes and the exporter is untouched. Threaded through `QATLinear`, `QATActLinear`,
`apply_qat` and `trainer/train.py --dampen`, with the silent-flag guard "`--dampen` needs `--boundary`"
(both orderings verified by hand). `tests/test_qat_dampen.py` pins the two failures that would be silent:
the forward value must not move (bit-equal to `ternary_ste` at dampen 0/0.5/4), and the gradient must gain
exactly `lambda * resid`. Queued arms 49/50 measure lambda 0.5 and 2.0 on the warm 90k state.

## Novelty audit (2026-11-28 22:0x) -- which recorded rows are re-derivations

Two of the rows below re-derive results that are already published. Recording which, so the effort goes at
the objects that do NOT have a published equivalent.

| our row | closest published result | verdict |
|---|---|---|
| 1.40a `nats(D) = A + B D^-c` | Kaplan et al. 2020; Hoffmann et al. (Chinchilla) 2022 -- irreducible loss plus a data power law | **re-derivation** (clean, from our own logs, but nothing new) |
| 1.40b separable anneal gain | WSD / cooldown scaling laws, Hagele et al. 2024; MiniCPM 2024; Tissue et al. 2024 -- mid-training loss is a power law and the cooldown drop is a separate predictable offset | **re-derivation of a 2024 result** |
| `token_equivalent` lever pricing | AlgoPerf (Dahl et al. 2023) and optimizer scaling laws: score an algorithmic change by the compute/token multiplier the baseline would need | **standard practice**, rare only in being automated (`bench/train_once.py`) |

Rows that we believe have no published equivalent, i.e. where new math is still available: 1.20 the
controller ceiling `G_max(p) = (1+a_max)/(1-a_max+2 a_max p)`; 1.33 per-tensor GCtrl is a no-op while the
amplitude cap binds; 1.34 the Muon XOR boundary/GCtrl anti-stack plus its modular-duality reading; 1.35/1.35b
the boundary lever as `-c(G-1)` with its saturation; 1.39 `gain(A+B) = g_A + g_B + kappa (1-cos)|g_A|` with
kappa an optimizer property; `p_inf * G^0.87 = 0.0483` and the amplitude fixed point it implies (MATH 1.40c);
1.31b the two-term step law; 1.31c generation is launch-bound; 1.23 Newton-Schulz batching to 91% of cuBLAS;
0.25 the code-entropy byte floor. Caveat: "no published equivalent" here means only that it is absent from the
papers read so far (docs/LITERATURE.md pass 1 and 2); the 20 deferred papers are the real check.

## Pass 3 — the ternary gap vs model size (2026-12-01, read)

Question: does the ternary penalty shrink with size? It decides claim C3 in PLAN Part 10 and it is the one
thing T1 is built to answer, so it had to be read rather than assumed.

| source | what it says | reading |
|---|---|---|
| Ma et al., *The Era of 1-bit LLMs* (arXiv 2402.17764) + the reproduction card `1bitLLM/bitnet_b1_58-xl` (100B RedPajama tokens, PPL tables reproduced verbatim) | fp16 vs ternary b1.58 PPL: 700M 12.33 vs 12.87, 1.3B 11.25 vs 11.29, 3B 10.04 vs **9.91** | in nats/token: **+0.0429, +0.0036, −0.0130**. The gap closes and crosses zero at ~3B. Fitted over the first two sizes, Δ ∝ M^−4.0 |
| Nielsen et al., *When are 1.58 bits enough?* (arXiv 2411.05882) | 1.58-bit MLPs, GNNs, encoder-only and encoder-decoder LMs are on par with 32/16-bit | the parity result is **not transformer-decoder-specific**; quoted as is |
| Wu et al., *BitNet Distillation* (arXiv 2510.13998) | converging an fp32 checkpoint to 1.58 bits by SFT shows a gap that "remains or even widens as the model size increases"; the three fixes are **SubLN, multi-head attention distillation, continual pre-training warm-up** | a different regime (post-hoc conversion, not from-scratch). Never mix this row's conclusion with the row above — and note that SubLN is already on our refused list (`docs/REFERENCE_SHEET.md`: +20,480 params, breaks the 29,639,680 pin) |
| a secondary trade book restating the above as "3 ppl points at 125M → 1 at 1.3B → 0.5 at 30B" | **not verified** — no such row exists in the paper's table I can read; the 125M/30B numbers come from the book, not the source | not to be quoted |

Our own two points, for the same currency: **+0.0170 nats at 5.313M** and **+0.0096 nats at 29.64M**
(`docs/MEASURED.md`, the GSM8K fp32 control and the 29.6M-rung comparison) ⇒ Δ ∝ M^−0.32 ⇒ **+0.0031 nats at
1B, ≈0.3% of the loss, i.e. below one seed sd (0.0107)**. The published exponent is steeper than ours by an
order of magnitude, so if either trend is right, claim C3 holds with room; the reason to run T1 anyway is that
our exponent rests on two rungs measured in different arms, and a ladder of four paired sizes costs 50 minutes.
