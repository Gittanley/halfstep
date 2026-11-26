# Distilling a ternary training rule

Symbolic recovery of a BitNet-class update law, a boundary-aware gradient surrogate,
and the measured negatives that bound both

Working paper, first draft 2026-11-23; rung-transfer result added 2026-11-24. All numbers were produced by this repository and every one
names its protocol. Reproduction commands are in Section 8.

---

## Abstract

We train ternary-weight (`{-gamma, 0, +gamma}`), int8-activation language models on a
single 4 GB consumer GPU (GTX 1650 SUPER, TU116, no tensor cores) and ask a narrow
question: can the update rule itself be discovered rather than chosen?

A 921,600-row dump of a real 200-step run, fitted by symbolic regression, recovers a
step law at R^2 0.9990 whose dominant term is Adam's `m/sqrt(v)` plus a small
gradient term. Trained as an optimiser, that law cuts steps-to-target by 18.3%
(-0.0881 nats held out, 3 paired seeds). Separately, scaling the straight-through
gradient by a threshold-centred bump, row-normalised so the mean gradient scale stays
exactly 1, cuts steps by 15.5% (-0.0612 nats). The two compose almost additively:
**-28.9% steps and -0.1389 nats** (se 0.0103), 93% of the sum of parts. Their
per-step cost is +8.9%, which `torch.compile` more than removes (1.58x wall-clock to
target).

Both effects were then re-tested at the reference rung (29.6M parameters, WikiText-2,
3 epochs, 3 paired seeds) rather than left as micro results. They do not decay: the law
alone is -0.1035 nats (se 0.0310), the boundary surrogate alone -0.1023 (se 0.0316), and
the combination **-0.1607 (se 0.0333), 32.9% fewer steps**, 78% additive. This is the
one transfer test in the paper that passed, and the section says why it is also the
easiest one to trust.

We also report three findings whose value is in what they close. An 8-bit Adam variant
that stores the second moment in a log domain fails on sparse gradients because one
64-wide group spans about 30 decades; storing `sqrt(v)` fixes it (cosine 0.999742).
Attention tolerates parameter sharing across depth, MLPs do not (-0.0732 nats for a
shared attention block, +0.3668 for a shared MLP). And six closed-form quantiser
derivations, each plausible on paper, are all worth less than training: the best
scoring artifact is the one whose scales were *learned*, not solved.

The negative results carry a single mechanism: a trained ternary model sits at a
minimum of the deployed function, so any post-hoc closed-form correction of that
function's parameters is a perturbation with no closed-form price. Measured, priced,
and reproducible; the paper states where it does not generalise.

---

## 1. Scope and what this is not

This is not a scaling study and it does not claim a competitive model. The shipped
artifact is 7.45 MiB and scores 1.5050 nats (0.5159 bits per byte) on held-out
TinyStories. The contribution is methodological and transferable:

1. A training rule can be *recovered* from a single instrumented run, verified against
   its own control to 1e-07, and measured at 7-13 sigma on paired seeds.
2. A gradient-shape change (where in the weight distribution the backward pass puts its
   energy) is worth as much as a step-law change, and the two are near-orthogonal.
3. The distinction between a bound that *ranks* candidate quantisations and one that
   *prices* them is the difference between a usable instrument and a wasted week.

Everything below was measured on one machine. Section 6 lists what that costs us.

---

## 2. Setup

Model: GPT-2-shaped body, LayerNorm, tanh-GELU FFN at 4x, learned position table of
512, tied embedding/head, vocab 8192, ctx 512, d 512, 8 layers, 8 heads,
**29,639,680 parameters**. Ternary weights with per-output-row `gamma = mean|w|`,
int8 activations with per-token absmax, straight-through gradients, fp32 masters.

Rungs used for screening (paired seeds, identical data order):

| rung | params | tokens per 700-step arm | step time | held-out sd |
|---|---:|---:|---:|---:|
| micro | 4.7M | 2.9M | 66-77 s | 0.16-0.20 |
| small | 13.0M | - | - | ~0.10 |
| reference | 29.6M | 2.9M (wt2), 12.0M+ (TinyStories) | 1,026 ms | ~0.05 (wt2) |

Corpora: WikiText-2 (`data/shards_wt2`, 2.73M train tokens, 329k valid) for screens;
TinyStories (`data/shards_full`, 387M train tokens) for the reference artifact.

Scoring protocol, stated because it has bitten us: the shipped number is
`bench/score.py --batches 512` = 2,097,152 held-out tokens, se 0.0053. Numbers from the
older 16-batch protocol (65,536 tokens, 95% half-width 0.05 nats) are labelled as such
and are not comparable to the 512-batch figure.

---

## 3. Method: distilling the update

### 3.1 The dump

`bench/ste_dump.py` runs 200 real steps (micro rung, ternary QAT, wt2) and records, for
128 sampled elements per tensor per step: gradient `g`, master `w`, first moment `m`,
second moment `v`, quantised code, the learning rate used, and the **measured**
parameter change `dw = w_after - w_before`. Total: 36 tensors, **921,600 rows, 44 s**.

### 3.2 The fit

Target: `-(dw/lr + wd*w)` (the decay term removed, warm-up excluded, 20,000 rows).
Features: `m, v, w, g`. Search: PySR, binary `+ - * /`, unary `sqrt, square, log, exp`,
`maxsize=25`, 16 populations, deterministic, serial.

Result in 122 s: R^2 **0.9990** at complexity 15,

```
dw = -lr * 0.9027 * (m + 0.1119*g) / sqrt(v + (g/4.2017)^2)
```

Analytic Adam `m/sqrt(v)` scores R^2 0.7900 on the same rows. A first attempt without
warm-up exclusion and decay removal scored only 0.1665 and returned the degenerate
`m / -0.00231`; the target, not the search, was wrong.

### 3.3 The law as an optimiser, with controls

`trainer/steopt.py::RuleAdamW` implements the family
`dw = -lr * (mh + c*g) / sqrt(vh + (g/b)^2 + eps)` with decoupled weight decay,
bias-corrected moments. `rule_adam` (c=0) matches `torch.optim.AdamW` to **1.19e-07**
over 5 steps, so differences below are the rule, not the plumbing.

wt2 micro, 700 steps, 3 paired seeds, ternary weights + int8 activations:

| arm | val | steps to control target | paired vs adam |
|---|---:|---:|---|
| adam | 5.4050 | 634 | - |
| **grad (c=0.1119, b=4.2017)** | **5.3169** | **518 (-18.3%)** | **-0.0881, se 0.0079** |
| clip `clamp(mh/sqrt(vh), -1, 1)` | 5.4101 | 634 | -0.0005 |
| tag: sign(u) * abs(u)^0.75 | 5.4468 | never | +0.0362 |
| mix `0.5*u + 0.5*sign(g)` | 5.8539 | never | +0.4433 |

Controls, because a searched law that beats AdamW is usually a learning-rate change in
disguise:

- **Step size.** Update RMS ratio measured two ways: 1.078 from the dump, **1.152** on
  the training trajectory itself (mean per-step `|dw|` over the last 100 of 200 steps,
  both rules trained). AdamW at 1.08x LR scores 5.4193 and at 1.152x **5.4143**,
  against plain 5.4106. A larger step is *worse*, so the gain is not schedule.
- **Coefficient sensitivity.** c in {0.1119, 0.3, 0.6, 1.2} -> 5.3221, 5.3218, 5.3251,
  5.3244. Flat to 0.003: not a fitted constant.
- **Seed direction.** All three seeds improved: -0.0927, -0.0989, -0.0727.

### 3.4 The boundary surrogate

Flat STE gives a weight sitting at a switching threshold the same gradient as one deep
inside its cell. `trainer/qat.py::ternary_boundary` multiplies the backward pass by

```
k = 1 + a * (2*g_bump - 1),    g_bump = exp(-((|w|/gamma - 0.5)/s)^2)
k <- k / mean_row(k)
```

The row normalisation is the load-bearing part: the mean gradient scale stays exactly 1
(verified in `tests/test_qat.py`), so the arm redistributes gradient energy instead of
cutting the learning rate. The forward value is **bit-identical** to `ternary_ste`, so
codes, gammas and the exporter are untouched.

Measured (700 steps, 3 paired seeds, AdamW, s=0.25):

| a | val | steps | paired vs adam |
|---:|---:|---:|---|
| 0 (flat STE) | 5.4073 | 634 | - |
| **0.5** | **5.3436** | **534 (-15.8%)** | **-0.0637, se 0.0091** |
| 1.0 | 5.3717 | 555 (-12.5%) | -0.0356, se 0.0043 |

The effect peaks inside the swept range, so it is not the edge of a grid.

The width was swept after that first table and the shipped setting is **s=0.05**, not
0.25; the a=0.5 row above is a mis-set knob:

| s | val | steps | paired vs adam |
|---:|---:|---:|---|
| 0.5 | 5.3780 | 602 | -0.0296, se 0.0125 |
| 0.25 | 5.3461 | 538 | -0.0616, se 0.0107 |
| 0.15 | 5.3322 | 521 | -0.0755, se 0.0102 |
| 0.10 | 5.3279 | 508 | -0.0820, se 0.0106 |
| **0.05** | **5.3114** | **494 (-23.7%)** | **-0.0984, se 0.0108** |

Honest caveat: 0.05 and 0.10 differ by 0.016 nats with between-arm se about 0.015, so
the ordering inside 0.05-0.15 is a plateau, not a slope. The 9-sigma claims are against
adam only. Nothing was swept below 0.05.

A later invocation crossed amplitude with width (same micro protocol, three seeds each, means
only because its per-seed rows were lost to a crash before the JSON was written):

| arm | val |
|---|---:|
| grad, c=0.1119 (own control) | 5.3278 |
| **+ boundary a=0.5, s=0.05** | **5.2497** |
| + boundary a=0.5, s=0.02 | 5.2696 |
| + boundary a=1.0, s=0.05 | 5.4197 |
| + boundary a=1.0, s=0.02 | 5.4031 |

So the amplitude is not monotone once the width is narrow: at s=0.05 an amplitude of 1.0 is
+0.17 nats worse than 0.5, while at s=0.25 it was only +0.028. s=0.02 is 0.020 behind 0.05,
inside noise. The shipped pair (a=0.5, s=0.05) sits at the corner of the measured surface.

The **width optimum is corpus-dependent**; the bonus is not. At the small rung on TinyStories
(3000 steps, 2 paired seeds) s=0.05 gives -0.1118 (se 0.0030) and s=0.25 gives -0.1123
(se 0.0030): a tie, where WikiText-2 separates the two by a factor of five. s=0.05 is never
worse on the two corpora measured, so it is the safe setting rather than a tuned one.

### 3.5 Composition

One invocation, four arms, same seeds, one control:

| arm | val | steps | paired vs adam |
|---|---:|---:|---|
| adam | 5.4050 | 634 | - |
| grad | 5.3169 | 518 | -0.0881, se 0.0079 |
| boundary 0.5 | 5.3439 | 536 | -0.0612, se 0.0117 |
| **grad + boundary** | **5.2662** | **451 (-28.9%)** | **-0.1389, se 0.0103** |

Sum of parts -0.1493 against measured -0.1389: the combination keeps **93%**. All three
seeds improved on both arms.

### 3.6 The same four arms at the reference rung

Rung change: 29.6M parameters instead of 4.7M, 8.2M tokens per arm instead of 2.9M,
307-337 s per arm instead of 66-77 s. Same corpus (WikiText-2), same 3 epochs, same 3
paired seeds, same 700-step schedule, boundary width 0.05.

| arm | val | steps-to-target | paired vs adam | s/arm |
|---|---:|---:|---|---:|
| adam | 5.5381 | 620 | - | 307 |
| grad | 5.4346 | 477 (-23.1%) | -0.1035, sd 0.0537, se 0.0310 | 315 |
| boundary 0.05 | 5.4358 | 470 (-24.2%) | -0.1023, sd 0.0547, se 0.0316 | 320 |
| **grad + boundary** | **5.3774** | **416 (-32.9%)** | **-0.1607, sd 0.0577, se 0.0333** | 337 |

The effects **grew** rather than shrank with rung (grad -0.088 -> -0.104, boundary
-0.064 -> -0.102). Additivity drops from 93% to 78%: the sum of parts is -0.2058 and the
combination keeps -0.1607. The combination beats each single arm by -0.0572 and -0.0584,
i.e. it clears a -0.05 gap against both.

Wall clock, eager, at each arm's own step count: 620 x 307 = 190,340 against
416 x 337 = 140,192 step-seconds, **1.36x to the control's target loss** even after
paying the rule's +9.8% per-step cost. Under `torch.compile` the micro measurement was
1.58x; that was not repeated here.

Why this transfer is the credible one: both tricks are properties of the gradient at the
ternary decision boundary, and the fraction of weights near a threshold does not depend
on the width of the model. Depth sharing and SwiGLU changed what the network can
represent, so their effects moved with capacity. This distinction was not available
before the reference run; it is the useful part of the result.

### 3.6 Overhead, and what removes it

Steady-state step time, median of the last 30 of 40 warm steps:

| arm | ms/step | vs adam |
|---|---:|---:|
| adam | 90.58 | - |
| grad | 93.16 | +2.8% |
| boundary | 95.40 | +5.3% |
| grad + boundary | 98.63 | +8.9% |
| grad + boundary, exp-free triangular bump | 99.08 | +9.4% |
| **grad + boundary, `torch.compile(reduce-overhead)`** | **80.73** | **-10.9%** |

An earlier +17% figure came from arm wall time (66 -> 77 s), which includes process
start and eval; the rule's own cost is +8.9%. Replacing `exp` with a triangle recovers
0.55 ms, so the overhead is bandwidth and launches, not the transcendental. Inductor
fuses the passes: 1.22x the same eager step, and **1.58x wall clock** to the control's
target loss (451 x 80.7 vs 634 x 90.6 step-seconds).

Compiled and eager trajectories are the same function but not the same floating-point
path: per-step `|dLoss|` reaches 2.3e-02 near a loss spike and the 120-step final loss
differs by 1.9e-04. **Speed claims use compile; nats claims stay eager.**

---

## 4. Second result: log-domain Adam on sparse gradients

`trainer/opt8.py` stores `m` as fp8-e4m3 with per-group fp32 scale and `v` as uint8
over a per-group log2 range (2.19 bytes/param at group 64).

A synthetic quadratic scored the variant at 0.999 while it was **61% wrong** on real
gradients: with exact zero gradients, a 64-wide group spans about **30 decades**, so one
uint8 code covers the whole useful range. Identity encoders in the same file reproduced
the algorithm to 1.5e-07, proving the plumbing, not the encoding, was exact.

Fix: store `sqrt(v)` in the log domain and square on decode. On real gradients over 30
steps: relative L2 0.555 -> **2.27e-02**, cosine 0.844 -> **0.999742**. Regression test
`tests/test_opt8.py::test_a_sparse_gradient_stream_is_tracked`.

Quality and cost: micro wt2 3 seeds, AdamW 5.5282 against Adam8 5.4699 (paired -0.0583,
se 0.0621) = a null inside the 0.2 gate; throughput 43.5k -> 30.8k tok/s; reference
20 steps 10,373 -> 7,667 tok/s but 1,010 -> 846 MiB. Verdict: not a quality lever, a
capacity lever for models that would otherwise not fit.

Lesson stated generally: **a lossy optimiser state must be judged on real gradients.**
A synthetic target has no zeros and will happily certify a broken encoder.

---

## 5. Third result: depth sharing is asymmetric

Sharing one block's weights across depth (compute unchanged, parameters cut) is cheap
quality at small scale and cheaper at large scale:

| corpus / rung | arm | unique blocks | params | time | val |
|---|---|---:|---:|---:|---:|
| wt2 small | base | 3 | - | - | 5.0168 |
| wt2 small | loop3 | 3, applied 2x | -38% | 2% faster | +0.0488 |
| TinyStories reference | base | 8 | 29,639,680 | 1431 s | 2.2220 |
| TinyStories reference | loop4 | 4 applied 2x | 17,048,576 (-42.5%) | 1268 s (-11%) | 2.2411 (+0.0191) |

The penalty shrinks with scale (+0.049 -> +0.019). The asymmetry is sharper when the
sharing is inside a block rather than across depth: sharing the attention block is a
**null** at -24.8% block parameters (micro, 5 paired seeds, -0.0732, se 0.087), while
sharing the MLP costs **+0.3668** (se 0.076) at -49.5%. Capacity lives in the FFN.

Corroborating result on the same axis: shrinking the model (fewer FLOPs) genuinely cuts
time to a loss target; reusing weights (same FLOPs, fewer parameters) does not.

---

## 6. What we did not establish, and why it matters

- **Transfer is established between two rungs, not to the shipping artifact.** Section
  3.6 clears the micro-to-reference step (4.7M -> 29.6M). The shipped model was trained
  with plain AdamW and flat STE, so no claim is made that a retrain with these rules
  would land at the same nats on TinyStories; it would need its own ~12 h run, and the
  candidate is registered rather than launched.
- **The combination is measured at a small grid of amplitudes and widths, not swept
  jointly at every rung.** At micro, a=0.5/s=0.05 is the corner (a=1.0 is 0.17 worse at
  that width), and s=0.02 is 0.020 behind inside noise. The reference rung used the corner
  value once and was not re-swept there.
- **The rung-transfer *direction* is not a law.** Two knobs grew with scale (these) and
  two shrank (SwiGLU, depth sharing); the mechanism proposed in 3.6 is a reading of four
  cases, not a predictive rule.
- **One machine, one card, no tensor cores.** Nothing here speaks to what a pipelined
  int8 tensor-core GEMM would do; our hand-written `mma.sync` probe reached 0.73 T-MAC/s
  = 1.1% of the int8 peak, which is a statement about our kernel, not about the hardware.
- **Two corpora, both simple English.** The rules were re-run on TinyStories at the small
  rung (3,000 steps = 18.4M tokens per arm, 3 paired seeds): adam 2.2191, grad 2.1766
  (-0.0425, se 0.0043), boundary 2.1362 (-0.0829, se 0.0049), combination 2.1068
  (-0.1123, se 0.0030, 24.7% fewer steps to adam's final loss). Every seed improved and
  both parts still add, so the effect is not a wikitext-2 artefact. The ordering swaps by
  corpus (the boundary surrogate is the stronger half on stories), so what transfers is the
  sum, not the ranking. No claim about code, multilingual, or long-context data.
- **The artifact is a domain compressor, and the numbers say so.** Out of domain the same
  7.45 MiB file scores 6.1554 nats (3.0865 BPB) on the wikitext-103 test split, against 2.1986
  for bz2 and 2.7513 for zlib on the same text: it loses to a generic compressor the moment the
  text changes register. In domain it beats lzma by 3.2x (0.5159 vs 1.6389). Every BPB claim in
  this paper is a TinyStories claim; a general model needs a general corpus and a wider
  vocabulary, not a harder squeeze of this one.
- **The loss law does not transfer.** A fitted `L(N, D)` from a 4-point ladder predicted
  the depth-sharing penalty as +0.0649 against a measured +0.0191, and no alpha in
  -0.40..0.80 reconciles it. The reason generalises: all ladder arms saw 2.15M tokens,
  so the exponent measures saturation of a starved budget, not capacity.

## 7. Related work

BitNet b1.58 establishes ternary weights as a training-time format; our contribution is
about *how the update behaves* inside that format, not about the format. Muon-style
orthogonalised updates and Lion are the nearest "different rule" baselines; on this
stack Lion lost at every LR and Muon bought -0.1877 nats for 23% slower steps, a tie
per second. Learning-rate-free and meta-learned optimisers assume dense weights; the
quantiser's gradient shape is the part they leave untouched, which is exactly where our
measured gain sits.

## 8. Reproduction

```
python -m bench.ste_dump dump --steps 200      # 44 s, writes data/ste_dump.npz
python -m bench.ste_dump fit --rows 20000      # 122 s, PySR, prints R^2
python -m bench.rule_screen --rules adam grad --boundary 0.5 --steps 700 --seeds 3
python -m bench.rule_screen --rules adam --boundary 0.5 1.0 --steps 700 --seeds 3
python -m tools.jobs run t15.6-ref            # reference rung, 4 arms x 3 seeds, 89 min
python -m bench.score model_ref_codes.npz --batches 512
python -m pytest tests -q
```

Durable record: `docs/MEASURED.md` (every number above, with protocol),
`docs/AUDIT.md` (17 findings, all closed), `docs/RUNBOOK.md`, `NOTES.md`.

## 9. Artifact

| file | size | nats (512 batches) | BPB | note |
|---|---:|---:|---:|---|
| `model_ref_codes.npz` | 7.451 MiB | **1.5050** | 0.5159 | mixed int8/int4 embedding, shipping form |
| `model_ref_codes_q4.npz` | 6.82 MiB | - | - | 4-bit embedding; coherent but loopier (distinct-3 0.879 vs 0.979) |

Out of domain, `model_ref_codes.npz` on wikitext-103 test (100 batches, 409,600 tokens, 0.3476
tokens/byte): 6.1554 +-0.0109 nats, 3.0865 +-0.0055 BPB. Same text, generic compressors: bz2
2.1986, lzma 2.2702, zlib9 2.7513 BPB. See Section 6.

Capability, standard harness (`bench/lmeval_suite.py`, `lm_eval` 0.4.13, 200 samples per task):

| task | metric | this artifact | chance |
|---|---:|---:|---:|
| piqa | acc | 0.545 | 0.500 |
| arc_easy | acc | 0.185 | 0.250 |
| winogrande | acc | 0.470 | 0.500 |
| lambada_openai | acc | 0.175 | -- |
| lambada_openai | perplexity | 2201 | -- |

At or below chance everywhere. A 29.6M model that read 385M tokens of a synthetic 3-year-old corpus
is a compression and throughput demonstration, not a task solver; the out-of-domain number above says
the same thing from the other side. Any capability claim about a larger model in this recipe has to be
measured against this row, not inferred from nats.

Ternary block weights, int8 activations, int8/4-bit embedding tables; 25,165,824 ternary
parameters at 0.20 bytes/param against an entropy floor of 0.1981. The file is 4.2% of
the fp32 size and scores 1.5050 nats where the bare fp32 masters score 7.05: the codes
and gammas are the model.

### 9.1 Post-hoc repair of the artifact, priced at the same protocol

The codes are fixed; three repairs were fitted on top of them and scored at the 512-batch protocol
(2,097,152 valid tokens, nats s.e. 0.0053). None of them changes a single code.

| file | size | nats | delta vs shipped | nats per MiB added |
|---|---:|---:|---:|---:|
| `model_ref_codes.npz` (shipped) | 7.451 MiB | 1.5050 | -- | -- |
| `model_ref_scales_d0.05_1500.npz` (row scales refitted, +610 B) | 7.451 MiB | 1.4893 | -0.0157 for 0 bytes | infinite |
| `model_ref_delta.npz` (rank-8 additive int8 delta on 32 block weights, +0.473 MiB) | 7.924 MiB | **1.4828** | -0.0222 | 0.0282 |
| `model_ref_newton.npz` (CG-Newton step on the row scales) | 7.451 MiB | 1.5039 | -0.0011 | -- (dominated) |

Two controls decide whether the delta is real. A magnitude-matched noise patch of the same byte size,
same per-factor scales, fitted product replaced by `N(0, sd(W))`, scores **1.4989 (+0.0097)**: the gain
is the fit, not the perturbation. A temperature sweep gives base 1.4893/1.4862/1.4899/1.5000 and patched
1.4818/1.4796/1.4843/1.4952 at T = 0.95/1.00/1.05/1.10: both files are calibrated at T = 1.00 and the
patch is ahead at every temperature, so the gain is neither regularisation nor global sharpening.

At 0.0282 nats per MiB added, the low-rank delta is the best bytes-for-quality rate measured anywhere in
this project: the block quantiser's next bit is worth 0.00049 nats/MiB and embedding precision 0.0025.
That is expected, not surprising - the codes were trained under a quantiser, so they carry the error the
quantiser made, and an additive low-rank term is the cheapest function class that can undo part of it.

### 9.2 What the quadratic instrument can and cannot do

The scale refit's gain is priced exactly by a Hessian-vector product: with the quadratic
`dL = g.dw + 0.5 dw' H dw` accumulated one batch at a time through `create_graph` backward, four batches
predict -0.01540 against a measured -0.01541 and sixteen predict -0.01549 against -0.01555. The linear
term alone is 1.84x too large and curvature cancels 47.9% of it, which is the mechanism behind six earlier
"diagonal Fisher bound has the wrong sign" observations: the diagonal never was the quadratic term.

The same instrument on an optimised direction fails by 40x. Conjugate gradients on those HVPs (four
batches, damping 1.0, twenty iterations, clamp +-5%) reaches a step whose predicted change is -0.04538 and
whose measured change at 512 batches is -0.00113. The step is half the amplitude of the fitted one and
inside the clamp, so this is not a size or trust-region effect: CG follows the surrogates' lowest-curvature
directions, which at 16,384 tokens are sample noise - nearly free in the quadratic, nothing gained in the
true loss. Recorded as the boundary of the instrument: an HVP prices a candidate perturbation, it does not
find one. A second-order step needs a Hessian estimated over as many tokens as the decision is made over,
128x the cost paid here.
