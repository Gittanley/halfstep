# Plan: what to test after the measurement ladder

Date: 2026-11-20. Status: approved by the user in conversation ("write your points in plan, after
that, do your best").

## Why this plan exists

The measurement ladder is done: speed, VRAM, compression and the shipped artifact are all measured
(`docs/MEASURED.md`). Two rounds of training-knob sweeps returned nulls, because every knob left was
below the screen's resolution. This plan lists what is left, ordered so that the cheap questions get
answered before anything expensive is built.

## Standing rules for every item here

1. **Effect size before arm.** Compare the expected effect against the gate in the table below. An arm
   that must come back null is not measurement and does not get run.
2. **No run over 900 s before a small run.** Static analysis (ruff) and a 20-step arm first. Three
   launches were wasted in the previous session on mistakes that a dry run would have caught.
3. **Cost is quoted in minutes before the launch**, not after.
4. **Verify the check.** A number without a verification line is not a result.
5. **Timing is advisory**, median of 5, ratio-gated, never a single launch.
6. **UTF-8 explicitly** on every file write; ASCII-only in docs.

| screen | tokens | gate (2 sigma) | per-arm cost |
|---|---:|---:|---:|
| wt2 micro, 1 epoch | 2.1M | ~0.20 nats | 1 min |
| wt2 small, 3 epochs | 8.2M | ~0.10 | 7 min |
| wt2 reference, 3 epochs | 8.2M | ~0.05 | 16 min |
| TinyStories reference, 1 epoch | 387M | ~0.01 | 12 h |

## Tier 1: cheap, above the gate, answers a user axis (do first)

### T1.1 Bit-width frontier of the shipped artifact

Question: is 12.68 MB at val 1.4595 on the rate-distortion frontier, or is the same byte budget
strictly better with four levels instead of three?

Arms, all QAT on Linears with int8 activations, wt2 micro, 1 epoch, paired seeds:
sign (1 bit, 2 levels), ternary (2 bits, 3 levels, current), quaternary (2 bits, 4 levels), and
8-level (3 bits) as the upper bound.

Acceptance: a loss-versus-MB table with paired deltas, and a verdict on whether the shipped format is
dominated. Effect sizes here are large (quantisation is drastic), so 1-minute arms resolve them.

Cost: ~4 arms x 5 seeds x 1 min = 20 min. Verify: codes round-trip and are exactly the declared levels.

### T1.2 Speed without writing a kernel

Question: how much of the speed gap is the host-side tax (`torch.compile`, CUDA graphs, fused AdamW)
rather than the CUDA kernels?

Measurement: reference rung, batch 8, median of 5 timed reps after 2 warmups, plus peak MiB.
Acceptance: tok/s and MiB per variant, with a ratio and no claim below 1.05 (inside noise).

Cost: ~10 min. Verify: compiled model produces the same first-step loss as eager to 1e-3.

### T1.3 Generation quality of the shipped artifact

Question: does the 12.68 MB model actually produce TinyStories-like text, and at what speed?

Method: load `model_ref_codes.npz`, greedy and top-k sampling from a few prompts, report token/s and
the samples themselves. Qualitative, so no gate applies.

Acceptance: samples in the write-up, with a plain verdict on whether the artifact is a working LM.
Cost: ~3 min. Verify: loaded codes reproduce the recorded val loss within 0.001.

## Tier 2: explain what is already inconsistent

### T2.1 Integer wgrad, not ternary weights (premise corrected before spending a run)

Originally written as "the ternary gap is +0.019 at micro but +3.11 under the tuned recipe, so one is a
protocol artefact". That is wrong, and was checked before a run was paid for: the +3.11 comes from
`bench/recipe_ab.py` on the integer MLP path (`trainer/intmlp.py`, its own AdamW, integer wgrad), while
+0.019 is the torch QAT ternary gap on TinyLM. Different systems, so there was never a contradiction.

What is actually open: integer **wgrad** trails float by 1.44 loss on a flat schedule and by 3.11 under
warmup+clip+mid-decay, so the gap widens with learning rate. Candidate causes are accumulation error
with int8 per-tensor scaling and a sum over tokens. That needs the device stack, which has no attention
and therefore cannot measure LM quality, so it stays parked unless a use for integer wgrad appears.

### T2.2 Lion at large effective batch

Lion was tested at batch 8-16, outside the regime sign methods are tuned for. Retest with gradient
accumulation to an effective batch of 256 at small rung, 3 epochs.

Acceptance: paired delta against AdamW at the same effective batch. Cost: ~40 min.

### T2.3 Distillation, 30M teacher to 13M student

Teacher at small rung on wt2 (16 min, saved once), then students with and without soft targets.
Acceptance: paired deltas, 3 seeds. Cost: ~40 min.

## Tier 3: real levers, real cost

- Tokenizer vocab 4096 against 8192: the tied embedding is 66% of the shipped file. Needs a BPE rebuild
  and shard rebuild (~30 min), then screens.
- Stability that buys learning rate: z-loss, logit soft-capping, QK-norm, then a 1.5x LR arm.
- Low-rank fp16 delta on ternary weights: eval-only, minutes, probes the frontier from the other side.
- KV sharing, depth sharing, looped depth, structured pruning: the only remaining params-per-quality
  levers not already measured below the gate.
- Near-duplicate removal (MinHash) plus screen on a 20M-token subset.
- Multi-token prediction as an auxiliary loss.

## Tier 4: not worth running, with reasons

- MoE at fixed parameters: rejected by arithmetic, not by measurement.
- 1B parameters: rejected by arithmetic.
- Batch size, sequence length, weight decay, EMA, AdamW alternatives (Lion, SGD), RMSNorm: all measured
  inside or below the gate on this hardware and corpus.
- Ternary embedding: measured twice, +0.55 and +0.36, rejected.
- Fused CUDA transformer step: still the only lever that can change the speed ceiling, but only after
  T1.2 shows what compile and graphs already recover. 6-12 sessions.

## Tier 5: deferred, with the trigger written down

### T5.1 Mini-float8 optimiser state (for the 300M stage only)

Why: AdamW state is 8 bytes/param. At the shipped reference rung that is 237 MB of a 2,761 MiB peak
(and the kernel is 14.6 ms of a 991 ms step, so this is VRAM only). At the 300M Kaggle stage the same
ratio is 2.4 GB of a roughly 9.5 GB budget, and it is what caps the batch size.

Measured first attempt, rejected: int8 `m` + uint8 `sqrt(v)` with one scale per row, then per
256-element block, and fp16 `sqrt(v)`. All three break Adam (micro wt2, 700 steps: 25.9685 / 13.4714 /
12.4965 against base 5.7738; per-row uint8 without a denominator floor NaNs in one step). The update
formula itself matches `torch.optim.AdamW` to 7.451e-09, so the failure is the code, not the maths:
Adam is scale-free per element, so a code with 1/127 of a block maximum annihilates every element far
below that maximum.

Task: replace the linear scale with per-element relative precision - a mini-float (1 sign, 4 exponent,
3 mantissa) or a 6-8 bit logarithmic code with one shared exponent per block.

Gate, in order: (1) synthetic max `|w8 - w32|` under 1e-5 after 60 steps against `torch.optim.AdamW`;
(2) micro wt2, 700 steps, 3 paired seeds, inside +0.05 nats of base; (3) only then a small-rung
confirmation. Cost: about 30 min of work and 7 min of GPU to (2), 21 min more for (3).

Trigger: only when the 300M run is actually scheduled - it buys nothing at the current sizes.

### T5.2 fp16 master weights

Same trigger, cheaper, no quality risk in the arithmetic: 59.3 MB saved locally, 600 MB at 300M.
Needs stochastic rounding on the optimiser step, and one screen at micro to show parity.

### T5.3 Multi-token prediction: measured at micro, rejected

One extra block predicting t+2 through the same head, lambda 0.3 (`ModelCfg.mtp`). Measured micro wt2,
700 steps, 3 paired seeds: base 5.5456 against mtp **7.5955, paired +2.0499 (sd 0.3074)**. Train loss
moves the same way (7.49 against 5.77), so the trunk is being pulled by the harder objective, not
merely measured differently. The +6.2% compute estimate was right; the quality premise was wrong at
this scale and this lambda. Code kept behind a default-off flag; export drops it (`trainer/export.py`
skips `mtp.*`), which is proven by `tests/test_mtp.py`.


## Tier 6: the ultimate artifact (scope extended 2026-11-23)

Goal changed from "smallest artifact at equal quality" to "one artifact that is worth measuring on
intelligence benchmarks". Constraints unchanged: English only, general purpose, ternary blocks, int8
activations, integer path on this card; Kaggle T4x2 when local VRAM is the binding limit.

### T6.1 What the loss floor actually is
`nats/token` is tokenizer-specific and must not be compared across tokenizers. All projections below are
in BPB, using the measured 0.237621 tokens/byte of this corpus (1 nat = 0.3428 BPB).

Measured anchors:
- this repo, 29.6M/385M tokens (13 tok/param), 4-bit-free shipped form: **0.5157 BPB**
- Kybern, 58.9M/1.55B tokens (26 tok/param, vocab 32768), 2,000 whole held-out stories: **0.438 BPB**
- pocket-chinchilla, 23 tiny models on TinyStories: fitted alpha 0.29, beta 0.35, and their own note
  that the irreducible term E is NOT identified at this scale

So "theoretical best" decomposes into (a) the corpus's conditional entropy E, which only a much larger
model could reveal, and (b) the reducible part, which the exponent fit prices. Using alpha 0.29,
beta 0.35 and E = 0.35 BPB (1.021 nats), split evenly across the parameter and data terms at the current
point:

| model | tokens | tok/param | projected BPB | projected nats |
|---|---:|---:|---:|---:|
| 29.6M (now) | 0.39B | 13 | 0.516 (measured) | 1.504 |
| 100M | 2.0B | 20 | 0.455 | 1.327 |
| 300M | 7.5B | 25 | 0.422 | 1.230 |
| 1B | 25B | 25 | 0.399 | 1.164 |

The 59M/1.55B point of this projection is ~0.44, which is where Kybern measured 0.438, so the shape is
not fantasy. Caveat to keep: E is assumed, not measured; a 1B model that lands on E = 0.30 BPB moves the
whole table down by 0.05.

### T6.2 MoE: reasonable for intelligence, unreasonable for this artifact
Measured here: torch MoE is 3.6-12x cost per active FLOP (per-expert gather of small GEMMs); 4 experts
top-2 at 96.8M params ran at 839 tok/s and peaked at 4,045 MiB, i.e. the 4 GB card's ceiling. The 1B MoE
stage needs a grouped-GEMM kernel first.

Decision rule for the ultimate artifact: MoE buys intelligence per FLOP, not intelligence per byte. The
artifact's bytes scale with TOTAL parameters (2.5 bits/param measured), while its compute scales with
ACTIVE parameters. So:
- if the artifact is judged by benchmark score per byte shipped: dense wins (MoE of equal total size
  ships the same bytes for fewer active FLOPs' worth of quality, and costs 3.6-12x to train here)
- if it is judged by score at a fixed inference budget on the Kaggle/T4 target: MoE wins, but only after
  the grouped-GEMM kernel exists
Ship dense for the ultimate artifact. Keep MoE as T6.4, gated on the kernel.

### T6.3 Proposed path to the ultimate artifact
1. Benchmark harness first (no GPU, ~1 h): `lm-eval` (`lm_eval`) over ARC-Easy, HellaSwag, PIQA,
   LAMBADA, run offline against `model_ref_codes.npz` to establish that our 29.6M model scores near
   chance. Without this there is no "performs well on intelligence benchmarks" claim to make, only BPB.
2. Corpus: the ultimate artifact cannot be TinyStories (synthetic, template-bound, and the physics
   questions benchmarks ask are absent). FineWeb-Edu sample-10BT was already chosen for the 300M stage;
   this plan inherits it, with WikiText-103 held out for BPB.
3. Architecture at 300M dense: d 1024, 12 layers, 16 heads, ffn 4096, vocab 16384, RoPE (the 512-token
   wall is a benchmark handicap: LAMBADA and ARC contexts exceed it), SwiGLU at 2/3 width (-0.055 nats
   measured at equal params in fp32), depth sharing decided by measurement at this scale, int8 acts,
   ternary blocks.
4. Budget: 7.5B tokens (25 tok/param) at the measured Kaggle rate of 32.9k tok/s on 2x T4 is 63 h, i.e.
   ~2.5 Kaggle weeks at 30 h/week, or 3 sessions of 12 h plus resume per 400M tokens. Checkpoint/resume
   and the 2-GPU path are already verified to run; the unverified part is a 12 h session surviving.
5. Gate before spending that: a 1-hour 3-point scaling arm on FineWeb-Edu at 20M/60M/150M params,
   0.4B tokens each, to measure alpha and E for THIS corpus instead of borrowing them.

### T6.4 Deferred with trigger
Grouped-GEMM kernel (prerequisite for any MoE): needed only when the 300M dense artifact exists and the
question becomes "same score, less inference compute".

## Tier 7: repetition and the 2-epoch decision (priced 2026-11-23, NOT started)

Why this exists: the whole single-epoch ceiling rests on two TinyStories points, 12.0M tokens at 2.2220
(reference rung, `bench/method_screen.py`) and 385.25M at 1.4888 (the shipped 94,000-step run). They are
5.00 doublings and 0.7332 nats apart, i.e. 0.1465 nats per doubling. Two readings fit those two numbers
equally well and they disagree by far more than the harness gate:

| reading | ep1 (measured) | ep2 | ep3 | ep4 |
|---|---:|---:|---:|---:|
| power law beta 0.35 | 1.4888 | 1.4221 | 1.3899 | 1.3697 |
| power law beta 0.50 | 1.4888 | 1.4428 | 1.4224 | 1.4102 |
| log-linear in doublings (user's theory) | 1.4888 | 1.3423 | 1.2566 | 1.1958 |

The user's theory (2026-11-23): if the first epoch pays, later epochs stay effective. That is exactly the
log-linear row. It cannot hold forever - it crosses the fitted floor (1.18-1.44) near epoch 4-5 - but the
epoch 1-4 range is where the two readings differ most, and log-linear there would move the artifact from
0.5157 BPB toward 0.46 without any architecture change.

### T7.1 Item A: local repetition probe, 85 min, cheapest signal

Reference rung, TinyStories subset of 12M tokens per pass (2,930 steps at batch 8 x 512 = 0.031 epochs of
`shards_full`, so the corpus is fixed and only the pass count changes), integer path with checkpointing,
one arm per pass count, each with its own full cosine over its own step count so the schedule shape is
matched:

| arm | steps | tokens | cost at 16,527 tok/s |
|---|---:|---:|---:|
| 1 pass | 2,930 | 12M | 12.1 min |
| 2 passes | 5,860 | 24M | 24.2 min |
| 4 passes | 11,720 | 48M | 48.4 min |
| total, 1 seed | | 84M | **84.7 min** |
| total, 2 seeds | | 168M | 2.8 h |

Gate: a one-seed reference arm differs by ~0.02 nats (loop4 measured +0.0191 with one seed), while the
readings differ by 0.08 at pass 2 and 0.17 at pass 4, so one seed decides it. Two seeds only if the
pass-2 delta lands within 0.03 of either prediction.

Outcome mapping: delta(pass 2) near -0.147 and delta(pass 4) near -0.147 again -> log-linear, run T7.2.
delta(pass 2) near -0.05 to -0.07 -> power law, the single-epoch ceiling stands and 0.46 BPB needs a bigger
model, not more passes. A pass-2 delta near zero means the shipped run was already saturated and every
longer schedule in this plan is wasted.

### T7.2 Item B: fresh 2-epoch Kaggle run, 6.2 h, the shipping candidate

Global batch 16 (per-GPU 8, the configuration v16 measured at 34,507 tok/s) for 94,000 steps: 0.77B tokens,
1.99 epochs, and **94,000 updates, the same update count as the shipped run**, so the wide-batch penalty
that confounds v16 is absent here. One cosine over the whole 94,000 steps.

Command (not launched):
`python -m tools.kaggle_drive push --rung reference --steps 94000 --qat none --int --act-ckpt --gpus 2 --batch 8 --layers 4 --depth 8 --eval-every 2000 --save-every 2000 --log-every 50 --export none`

Interpretation: 1.34 -> log-linear confirmed at shipping scale and the artifact lands near 0.46 BPB at
17.0M params, about 6.6 MiB (4.5 MiB with a 4-bit embedding). 1.42 -> power law, still a genuine gain over
1.4888 for 42.5% fewer block params. 1.49 or worse -> the curve has flattened; loop4 then ships only if
the equal-update comparison says its own cost is still +0.02.

Gate before spending the 6.2 h: T7.1 must come back log-linear, or the user must say the 6.2 h is worth
running regardless. Kaggle quota 30 GPU h/week, 3.2 h used at the time of writing.

### T7.3 Item C: resume the v16 checkpoint, 3.1 h, least informative

`--resume ck.pt` with `--steps 94000` reloads step 47,000 and continues at `lr_at(47000, 94000) = 8.5e-04`,
which restarts the cosine mid-way instead of continuing the anneal that ended at 1.50e-04. That makes it a
second anneal, not a matched repetition test: it can improve the artifact but cannot answer the theory.

Only worth it when the Kaggle session budget is short and a better artifact is wanted without a theory
answer. It also requires uploading a 195 MB checkpoint as a dataset input.

### T7.4 Ordering and standing rules

A then B. C only if A is log-linear and B cannot be scheduled within the weekly quota. None of the three
starts without the user's word, each has its cost quoted in minutes before launch, and each runs alone on
its machine (A on the local GPU, B and C on Kaggle, so A and B may overlap without breaking the one-GPU-job
rule).

## Tier 8: falsifiers for the loss law (`bench/scaling.py`)

The law the plan now reasons with:

```
L(N, D) = E + A*N**-alpha + S*N*(Dref/D) + B*(D/1e9)**-beta
alpha, A, S   from the capacity ladder (4.7/13/29.6/66M at 2.15M tokens), alpha 0.805, rms 0.00078
beta          selected out of sample: 0.30 (Kybern 1.329 matches to 0.0007; 0.50 misses by 0.057)
E, B          solved exactly on the two base TinyStories points
```

A falsifier here means one run, two predicted values, and a gap wider than the harness noise, so the
result cannot be read as support for both. Three terms, three kill switches. None of them starts without
the user's word, and each has its cost in minutes before launch.

### T8.1 F1: does the variance term `S*N/D` exist? 38 min per seed

Claim under test: the wide-66M penalty is the ridge variance term, which grows with parameters and shrinks
with tokens. Measured at 0.8 epoch (2.15M tokens) it was +0.18 nats (`docs/MEASURED.md`, capacity screen).

Predictions at 8.2M tokens (3 wt2 epochs, same rung shapes):
- variance term real: the 66M penalty falls to roughly +0.05 ((2.15/8.2) x 0.18)
- mechanism wrong: the penalty stays at or above +0.15

Gate: reference rung at 8.2M tokens has a 3-seed gate near 0.10, and the two readings differ by 0.10, so
three seeds are required; one seed only if the penalty lands outside 0.10..0.15.

Build: none. `bench/capacity_screen.py --rungs reference --wide --tokens 8.2e6 --seeds 3` already builds
the 66M rung (d 768, 12 heads, ffn 3072) and derives steps from the token budget.

Cost: 66M arm 28.6 min at the measured 4,775 tok/s, reference arm 9.3 min at 14,703 tok/s (integer path,
batch 8), so 37.9 min per seed and 1.9 h for three.

This is the only falsifier that can raise the ceiling: if the variance term is real, 66M becomes viable at
3+ epochs instead of being written off as horizon-biased.

### T8.2 F2: is the data exponent 0.35 or log-linear? 41 min - RUN, BOTH FORMS FALSIFIED

Result (`docs/MEASURED.md`, "Falsifier F2"): 12.0M tokens once 2.4241, the same 12.0M twice 2.1278, so
**-0.2964**, against predictions -0.066 (beta 0.35) and -0.147 (log-linear). 4.5x and 2.0x the predictions,
with a ~0.02 seed spread, so neither survives and no re-fit inside the rejected range rescues them. The
follow-up arm settled the useful part: 24.0M fresh tokens once gave 2.1252 at the same 5,859 steps, a TIE
with 12M twice (+0.0026). The regime is a COMPUTE law with no repetition penalty, not a fresh-token power
law, so the `B*D**-beta` term is retired and `bench/sysmodel.py`'s token axis must be read as single-pass.

Claim under test: the `B*D**-beta` term. User's theory (log-linear, constant nats per doubling) and the
fitted power law both match the two existing points; they disagree on the next doubling.

Same harness, reference rung, fixed 12M-token TinyStories subset (2,929 steps at batch 8x512), each arm with
its own full cosine:

| arm | steps | tokens | predicted delta vs 1 pass |
|---|---:|---:|---|
| 1 pass | 2,929 | 12.0M | - |
| 2 passes | 5,859 | 24.0M | beta 0.35: -0.066 | log-linear: -0.147 |

Gate: the two readings differ by 0.08 against a reference seed spread near 0.02, so one seed decides it.
A second seed only if the measured delta lands within 0.03 of either prediction.

Build: `bench/repeat_probe.py`, about 40 lines reusing `bench/method_screen.py` helpers for the arm runner,
the cosine and the eval batches; 30 min including ruff and a 20-step dry run. Run cost: 13.6 min (1 pass) +
27.2 min (2 passes) = 40.8 min at the measured 14,703 tok/s; adding the 4-pass arm makes it 95.2 min.

Why this one goes first: it also answers the repetition question the whole Tier 7 rests on, and a wrong
beta invalidates `bench/sysmodel.py` and every T7.1/T7.2 prediction at once.

### T8.3 F3: is alpha a model property or a budget artefact? 105 min

Claim under test: alpha 0.805. The ladder was fitted at 2.15M tokens where every arm is data-starved, and
the same coefficients already fail to predict the reference-rung penalty (+0.0649 predicted against
+0.0191 measured), so this falsifier tests a result that is expected to move.

Method: same four rungs plus the 66M arm at 8.6M tokens instead of 2.15M, refit alpha, compare.

Predictions: alpha near 0.805 means the ladder measures architecture; alpha materially smaller means it
measured the saturation of a starved budget, which is what the transfer failure suggests.

Build: none (`--tokens 8.6e6 --wide`). Cost: the recorded 9-run sweep at 8.6M tokens is 79 min; with the
66M arm it is about 105 min for one seed and 5.3 h for three.

Lowest priority of the three: its likely answer changes no decision, because no planned run depends on
extrapolating N* past 70M.

### T8.4 F2b: repetition still pays at 3 passes - RUN, compute law holds (2026-11-23)

Opened by F2, which found 1-2 passes interchangeable with fresh tokens at equal compute and measured no
saturation. Question: at what pass count does the second-order cost appear? A 3-pass arm is the cheapest
point that can answer it, 45 min at the reference rung against the recorded 2-pass number (2.1278).

Predictions: if the compute law holds through 3 passes the arm lands near 2.12 minus one more doubling of
schedule, i.e. below 2.10; if overfitting to the 12M subset has begun it lands at or above 2.13.

Gate: reference seed spread ~0.02, the readings are 0.03+ apart, so one seed decides and a second is only
worth buying if the result lands within 0.02 of 2.1278.

Build: none. `python -u -m bench.repeat_probe --steps-per-pass 2929 --passes 3 --seeds 1` (draws 12M
once and replays it three times; ~45 min at the measured 13,160 tok/s). This is the only cheap extension of
the axis, and its answer prices a Kaggle second epoch honestly.

Measured, reference rung, int path, batch 8 x 512, 12.0M tokens drawn once and replayed: 1 pass 2.4241
(15.2 min) | 2 passes 2.1278 (29.7 min) | **3 passes 2.0128 (46.1 min, 13,040 tok/s)**. The compute-law
prediction was below 2.10 and the overfitting prediction at or above 2.13: the arm landed 0.087 under the
first and 0.117 under the second, so the compute law holds through three passes over a 12M subset and the
second-order cost has still not appeared. Consequence for scheduling: another epoch over the same shards is
worth its tokens up to at least three passes at this corpus size, which prices a Kaggle second epoch (0.385B
tokens, ~3.1 h) as a real gain rather than a repetition risk. Nothing here says what a fourth pass does; the
next point on the axis costs 61 min and is not opened.

### T8.5 The memorisation caveat, clean A/B: 61 min GPU + 15 min build

F2b settled the cross-entropy axis and left the recall axis open in writing: 3 passes cost no nats, but
"no nats" is not "no memorisation". A 3-pass model could reproduce training sentences more often at
identical held-out loss, and an epoch-2 Kaggle artifact would ship that behaviour. This is the only
remaining question that can change whether an epoch-2 artifact is publishable, so it is priced rather than
noted.

Build (~15 min, CPU-only, no GPU until it is done and dry-run):
1. `bench/repeat_probe.py::run_arm` gains a `save` argument writing the model after its cosine, and the CLI
   a `--save` prefix (`_tmp/f2b_p1.pt`, `_tmp/f2b_p3.pt`).
2. New `bench/memorisation.py`: generate N=64 continuations of 32-token prompts drawn from the eval shards
   at greedy and at temperature 0.8, and score (a) the longest common substring with the 12.0M-token
   training stream drawn by the same seed as `draw_pass`, (b) the fraction of generated 8-grams that appear
   verbatim in that stream, (c) `distinct_n` from `bench/coherence.py` at the same length. All three are
   length-normalised so the comparison is not confounded by one arm generating shorter text.
3. Dry-run both arms at 20 steps before paying for the horizon.

Run: `python -u -m bench.repeat_probe --steps-per-pass 2929 --passes 1 3 --seeds 1 --save _tmp/f2b` then
`python -u -m bench.memorisation _tmp/f2b_p1.pt _tmp/f2b_p3.pt --train data/shards_full --seed 0`.
Cost: 15 min (1 pass) + 46 min (3 passes) GPU, 5 min scoring = 61 min GPU, ~75 min wall.

Gate: the caveat stays open unless the 3-pass arm's 8-gram overlap exceeds the 1-pass arm's by more than
its own binomial standard error at 64 continuations; a difference inside that is reported as "not
distinguishable at 64 samples". If the overlap is genuinely higher, the epoch-2 artifact is labelled as
higher-recall (not silently shipped), and `docs/REPORT.md`'s repetition conclusion gains that sentence.
Reject the whole axis if both arms score 0 overlap: at this model size nothing is recited and the caveat is
moot.

This rides the same 12.0M stream and seed as F2/F2b, so its 1-pass arm is a direct rerun of the recorded
2.4241 reading: a mismatch there means the harness changed and the A/B is void.

### T8.5 Ordering and standing rules

F2 done (both forms falsified, repetition equals fresh at equal compute), then F2b done (no cost at 3
passes), then F1, then F3. F2b's recall caveat is T8.5 and runs only if an epoch-2 artifact is going to ship;
F1 is the only one that can raise the ceiling; F3 mostly audits the fit. Each runs on the local GPU one at a time, may overlap with a
Kaggle session (different machines), and is quoted in minutes before launch. Results land in
`docs/MEASURED.md` under their own headings with the residual against the prediction stated next to the
measurement, so a falsified term is retired in writing rather than quietly refitted.

## Tier 9: block-side 3-level escape rows (priced 2026-11-23, NOT started)

Opened by the allocation curve in `docs/MEASURED.md`: block bits cost 0.00049 nats/MiB while the tied
embedding costs 0.0025-0.005, so the remaining question on the bytes axis is whether a *few* block rows
are cheap to improve. Ternary is already the 2-bit floor (entropy coding on ternary is dead at 0.20
B/param), so the only way up is a per-row level map: high-energy rows get a 3- or 4-level grid, the rest
stay ternary.

Value caveat, stated before any code: this buys quality, not bytes. It can only ADD bytes to restore
loss, and it competes with the 30% embedding mask that measured 0.0025 nats/MiB. It cannot make the
artifact smaller.

### T9.1 Build and screen, ~3 h hands-on + 30 min GPU to a decision

| step | files | time |
|---|---|---|
| per-row level map through the STE (`L=3` or 4 on escape rows, ternary elsewhere) | `trainer/qat.py` (`quantize_ste`, `ternary_t`, `apply_qat`) + test | 60 min |
| mixed-width packing: 4-bit escape rows, 2-bit ternary rows, one row mask | `trainer/q158.py` (`pack_ternary`) + test | 60 min |
| writer and loader for the extra table plus `meta_esc` | `trainer/export.py` (`_int_table`, `save_compressed`, `load_compressed`) + 2 tests | 45 min |
| arm registration and a 20-step dry run | `bench/method_screen.py` | 10 min |
| screen: micro 3 paired seeds, then small 3 epochs | - | 30 min GPU |
| reference confirmation, only if it survives the screen | - | 12 h local / 3.1 h Kaggle |

Unpriced risk, and the one that can double the code time: under QAT the escape rows are re-quantised
every step, so packing cost moves inside the training loop and the step slows by whatever the mixed-width
kernel costs. Measure the step time on the 20-step dry run before paying for the screen.

Gate: micro paired sd 0.16-0.20, so the screen must move at least ~0.2 nats at 3 seeds to be read at all.
A 4-bit escape row costs 2 extra bits on a 512-entry row, i.e. ~128 B per row; improving 5% of block rows
is ~0.05 MiB per block-side row class, so the expected effect is the size of the embedding mask's
(0.001 nats), NOT 0.2. Prediction: this screen returns inside its noise, and the honest reading is that the
bytes axis has no cheap lever left above the ternary floor.

Ordering: after the combo/loop4 reference retrain decision, not before. That retrain changes what ships by
53% of the parameters; this changes it by a rounding error on the loss.

### T9.2 dp4a inside the chunked head - RUN, closed as a capacity lever (2026-11-23)

MEASURED, `python -u -m bench.batch_sweep --batch 8` at the reference rung (three separate processes):

| head | ms/step | tok/s | peak |
|---|---:|---:|---:|
| flat int8 dp4a | 266.2 | 15,385 | 1,946 MiB |
| chunked, fp32 logits | 334.0 | 12,264 | 1,522 MiB |
| **chunked, int8 dp4a (`--chunk8`)** | **298.1** | **13,740** | **1,534 MiB** |

So the fix recovered 36 of the 68 ms the fp32 chunked loss cost, and the item does NOT pass its criterion:
298.1 ms is still 12% above the 266.2 ms flat baseline measured in the same session. It is nevertheless the
fastest chunked variant (fp32 chunked 334.0) and within 12 MiB of its peak, so where the 424 MiB matters it
is the variant to use. Reading recorded as speed-not-won, capacity-kept; no chunk-size retries.

Implementation: `trainer/loss.py::_ChunkedCE8` (one dp4a GEMM per vocabulary chunk in both directions, the
dequantised-weight gradient `p.T @ x` returned for the fp32 master so the STE is unchanged),
`chunked_ce8`/`chunked_ce8_loss`, `ModelCfg.chunked_ce8`, `bench/batch_sweep.py --chunk8`. Test
`tests/test_chunked_ce.py::test_the_int8_chunked_head_matches_cross_entropy_and_its_gradient` (CUDA only,
loss within 2% of `F.cross_entropy`). Remaining cost is the `exp` over 8,192 logits twice plus 16 launches,
not the matmuls: a fused kernel would be needed to beat flat, which is the same body of work as the fused
attention step.


`chunked_ce` measured -424 MiB (-21%) of VRAM on both paths but +18.6% step time on the integer path
(290.6 -> 344.5 ms at batch 8, `docs/MEASURED.md`), because the head there is cheap dp4a and the chunked
loss redoes the same matmul in fp32 twice (forward plus backward recompute). The fix is to call the
existing `trainer/inttorch.py::int_linear8` on each vocabulary chunk in both directions instead of cuBLAS.

Pass criterion: step time at or below the 290.6 ms flat-logit baseline while keeping the 1,522 MiB peak.
Anything above baseline is still a win on the capacity axis and gets recorded as such, not as speed.

Risk: the int8 head path already exists and was a quality null (-0.02..+0.08 nats inside a 0.2 gate), so
this moves memory and speed only. If the chunked dp4a head measures slower than flat, the item is closed
with that reading, not retried with a different chunk size.

### T9.3 The arithmetic surface: measured, closing 2026-11-23

Twenty rules are now priced in `bench/mathlab.py` (14 tests). The first thirteen: float32; int8 acts;
2/3/4/6/8-bit weights; ternary; 2-6-bit activations; static softmax shift; chunked CE; norm-gain fold;
power-of-two act scale; int8 q/k/v attention; FAVOR+; bf16/fp16 residual; group scales on ternary masters.
The seven that were open are now measured:

| question | measured | decision |
|---|---|---|
| per-channel vs per-token activation scales | 8-bit -0.00015, 4-bit -0.001 (token -0.0018), 3-bit +0.001 | no win, per-token absmax stays |
| asymmetric ternary {-a, 0, +b} | -0.0058 vs symmetric -0.0085 at the same 2 bits + one fp16/row | +0.0028 nats, below the reference gate (~0.01), retrain-only, declined |
| bf16 / fp16 logits before CE | +4.8e-05 / +2.4e-06 | free but moot: chunked CE never materialises the logit tensor |
| Hadamard rotation plus quantisation | flat matrix 0.1409 vs 0.1370; one channel x20 0.1096 vs 0.2087 | outlier mechanism confirmed; rotation is not a general lever |
| error feedback / stochastic rounding | 0.0967 vs 0.0967 at 4 bits; SR 0.1629 | EF needs repeated rounding in training, not one pass; SR worse per draw |
| fp8 e4m3 weights, fp8 3-bit acts | -0.0199 / +0.0010 | a format, not a compression; unusable on cc 7.5 anyway |
| int16 / int12 residual, per-token exponent | -0.0045 / +0.0035 | free: the residual stream need not be fp32 |
| tanh GELU, exp as (1+z/8)^8 | -5.7e-08 / +0.0088 | tanh GELU free in loss, same cost on this GPU; polynomial exp is a function change with no device saving |

Stack consequence, stated plainly: **no line of the shipped stack changes.** The rounds closed six ideas,
opened three capacity options and declined one retrain.

Open, unbuilt, capacity only:

1. int8 q/k/v attention: 2.1e-05 nats, and attention is 25% of a 512-context step. No dp4a attention kernel
   exists; this is the only arithmetic result that points at step time. Price the kernel before writing it.
2. int16/int12 residual with a per-token exponent: free in loss; the device MLP could stop carrying fp32
   between blocks.
3. bf16 activation buffer: free in loss (2.8e-05), and already redundant with chunked CE for the head.

Closed: per-channel activation scales, group scales on ternary masters, error feedback, rotation as a
quality lever, FAVOR+ / linear attention (error 2.07 at the model's |q|^2 ~ 77), power-of-two act scale
(0.00 ms), norm-gain fold (0.26% of a token).

Not settlable by pure math, so "every variant" has no meaning here: whether a changed rule still reaches
1.5 nats (training dynamics), throughput (the hardware), and coherence (generated text).

### T9.4 8-bit Adam state in the log2 domain, ~1 h build + one 7-min arm (measured 2026-11-23, NOT started)

`trainer/opt8.py` existed and was deleted: it stored `uint8` of `sqrt(v)` with a per-group scale and the
run diverged (small second moments zeroed, then NaN). `bench/mathlab.py --case adam8_log` now prices the
encoder on a quadratic with 14 decades of curvature across parameters: 8 bits of `sqrt(v)` costs **1.032x**
of the fp64 loss, 8 bits of `log2(v)` with a per-group min and span costs **1.0004x**. So the format, not
the bit count, was the bug.

Build: `trainer/opt8.py` again, but encode `v` as `lo = min log2(v)` and `span = max log2(v) - lo` per group
of 64, one `uint8` code per element, decode `v = 2**(lo + span*code/255)`; `m` stays fp32 for this arm so
one variable moves. Adam is scale-free per element, which is why the log domain is the right encoding.

Gate: a micro/wt2 arm, 3 paired seeds against fp32 Adam (gate ~0.2 nats at n=3) must land inside +0.02
nats of the baseline, and the reported optimizer VRAM at the reference rung must fall from about 2.0 GB to
about 1.0 GB. A null on loss plus the VRAM reading passes; a null on loss with no VRAM saving closes the
item as pointless. Cost: 1 h to build, 7 min of GPU per arm, 3 arms.

Why it is here and not in Tier 1: it cannot improve quality, only training VRAM, and the loss cannot
testify to it without a run.

### T9.5 Price a dp4a attention kernel - RUN, closed: the forward alone is 4.5x slower (2026-11-23)

`bench/attn_price.cu` prices the two GEMMs on the kernel that already exists; `bench/attn_price.py` adds the
SDPA it would replace and the non-GEMM passes. Reference shapes, batch 8, ctx 512, hd 64, 8 layers, one
process, median of 7:

| quantity | ms |
|---|---:|
| SDPA causal, forward only | **14.07** |
| SDPA causal, forward + backward | 73.22 |
| dp4a GEMMs (QK^T + PV), dense | 33.04 |
| dp4a GEMMs, causal-adjusted (x0.55) | 18.17 |
| int8 per-row scales for q and P | 37.90 |
| softmax `exp` | 6.76 |
| **dp4a forward, all in** | **62.83** |

Gate failed: 62.83 ms against SDPA's 14.07 ms forward is **4.5x slower**, and that price is optimistic
because a training kernel also needs the `dP`/`dV` backward, which this price does not include. The
comparison against SDPA's 73.22 ms forward+backward (1.17x) is not the gate: it sets a forward against a
forward and a backward.

The measured reason it fails is not the GEMMs: they are 18.2 of the 62.8 ms. **The per-row int8 scales cost
37.9 ms, more than twice the arithmetic they feed**, because they are bandwidth-bound passes over q (T x hd)
and over the T x T probability matrix. This is the same shape of result as the fp32 fused forward (2.2x
slower than SDPA) and the same lesson as the quantiser work: on this card a dp4a GEMM only pays when the
quantisation is fused into the producer of the tensor, and attention's producer is the softmax itself.

Closed. No attention kernel is written; the arithmetic being free (2.1e-05 nats) does not help if getting
the operands into int8 costs 2.1x the matmul.

---|---:|---:|
| ternary blocks, 32 tensors, 25,165,824 weights | 5,046,518 | 64.6% |
| embedding: 2,457 rows at 8 bits + 5,735 rows at 4 bits | 2,310,699 | 29.6% |
| position table, int8 | 243,564 | 3.1% |
| gammas, scales, meta | ~211,000 | 2.7% |

**Packing is closed by measurement, not by opinion.** The codes are three-valued with p = 1/3 each, so
H0 = 1.5847 bits/weight is the floor for any lossless layout, and deflate already reaches 1.6031. base-243
lands at 1.5901 (-40 KB), BITCOS at 1.5937 (-30 KB), and re-compressing the existing arrays with zlib-9 or
lzma is *worse* than the zlib-6 numpy already applies (+1.07% and +0.49%). A custom container without zip
headers buys 15,478 B. Every lossless idea together is below 0.7% of the file, i.e. 55 KB.

Consequence, and the whole point of this tier: **maximum compression at equal quality comes from having
fewer numbers or cheaper numbers, never from packing the ones we have.**

### T10.1 Train the embedding at the width it ships (4 bits), ~3.1 h Kaggle or ~12 h local

The embedding is 29.6% of the file and its 4-bit quantisation is only expensive because it was never
practised: post-hoc it costs +0.0127 nats (q4 uniform, 6.82 MiB), which is why the shipped file pays 0.63 MB
for a 2,457-row int8 mask to buy that back to +0.0008. QAT at int8 was measured at **+0.0001 nats on the
reference rung**, so QAT at the shipped width is the candidate that makes the mask unnecessary rather than
affordable.

- Build: DONE 2026-11-23. `trainer/qat.py::absmax_ste` reproduces `_int_table`'s per-row absmax grid
  exactly (pinned by `tests/test_qat.py`, so the trained function is the shipped function), wired as
  `--qat-emb4` for `trainer/train.py`. Smoke run at the micro rung: 5 steps, 16,043 tok/s, 886 MiB.
- Run (GPU-only from here):
  `python -u -m trainer.train --rung reference --int --act-ckpt --qat acts --qat-emb4 --shards data/shards_full --steps 94000 --save ck_emb4.pt`
  then `save_compressed(model, "model_ref_codes_q4qat.npz", emb_bits=4)` and the 512-batch protocol. 2 seeds.
- Gate: paired <= 0.0002 nats. Pass ships a **6.82 MiB** artifact, -8.5%, with the mask, `meta_emb_hi` and
  2,457 rows of int8 all deleted.
- If it lands between 0.0002 and 0.005, it is still the best bytes-per-nat available and ships with the
  number written down.

### T10.2 Combo retrain: 4 unique blocks of 8 with shared attention, ~3.1 h Kaggle

Measured +0.0191 nats for -42.5% of the params; export verified at 5.83 MiB with an 8-bit embedding, and the
measured int8->q4 delta (-2.04 MB at this vocab) puts the 4-bit version near 3.8 MiB. This is the only item
that roughly halves the file, and it fails T10.1's strict gate by 100x, so it runs as a labelled trade, not
as a lossless win: gate <= +0.005 over the shipped number with the wider epoch budget, else it stays parked.
Run it **after** T10.1, so one retrain can carry both changes (loop4 with a 4-bit-trained embedding).

### T10.3 Vocabulary 4096: the largest single lever nobody has priced, ~1 h build + one arm

The embedding is `vocab x d` and it is tied to the head, so halving the vocabulary halves 29.6% of the file
(-1.15 MB after T10.1). It also roughly doubles tokens per character, so the honest comparison is at equal
characters, not equal tokens. Needs a 4096-token shard rebuild (~20 min) and one reference arm. Gate:
<= +0.005 nats at equal characters on the 2.1M-token protocol. Unpriced until that arm exists; listed here
because it is the only remaining lever of the same size as T10.2.

### T10.4 RoPE replaces the position table, -243,564 B

Already the only route past the 512-token wall, so it is worth pricing for bytes too: the table is int8 and
3.1% of the file. Gate: <= 0.001 nats. Do not run this on its own; fold it into the next retrain that happens
for another reason, and only if that run is scheduled anyway.

### T10.5 Closures inside this tier, so they are not re-litigated

- **pos at 4 bits**: measured 0.001173 nats for -60 KB. Fails the gate; pos stays int8.
- **3:4 structured sparsity** (1.25 b/w, -1.1 MB of block bytes): needs a training constraint (mask the
  smallest |w| of every 4 during QAT) and is not priced in nats at all. One micro arm answers whether the
  constraint costs more than 0.002; if it does, the item is closed and the block bytes are final.
- **lower ternary bit depths / escape rows (T9.1)**: blocks are 1.2% above their entropy floor; nothing below
  2 bits exists to ship without changing the codes themselves.
- **distillation into a narrower or shallower student**: the only route that could go below 3 MiB, and it is a
  research project rather than a priced item. Gated on T10.1, because a student trained at 4 bits inherits
  T10.1's quantiser.

### T10.6 Ordering

1. T10.1 build (no GPU), then its 2-seed reference run. This decides the file size of everything downstream.
2. T10.2 with T10.1's quantiser folded in, if and only if the user asks for the retrain.
3. T10.3's arm, because at equal characters it is the only other lever of T10.2's size.
4. T10.5's sparsity micro arm rides along with any micro screen already running; T10.4 rides along with the
   next retrain that happens for another reason.

## Tier 11: maximum compression versus lost nats (priced 2026-11-23, NOT started)

Tier 10 asks what is free. This tier asks the question that actually decides a file size: **given a quality
budget, which combination of knobs is cheapest per byte, and what does the frontier look like?** The
objective is one sentence: minimise nats subject to artifact bytes <= B, and report the frontier so B can be
chosen rather than guessed. Every number below is either measured on this repo or labelled projected.

### T11.1 The measured price of a byte, sorted

Each row is a knob with its measured nats cost and the bytes it removes, both against the shipped 7.45 MiB /
1.5042 nats. `nats/MB` is the quantity a greedy allocation sorts on. Sources: `docs/MEASURED.md`, the
allocation-curve section and the artifact-metrics table.

| knob | bytes removed | nats cost | nats/MB | status |
|---|---:|---:|---:|---|
| embedding 8 -> 4 bits, 30% kept (shipped) | 1.40 MB | +0.0009 | 0.00064 | measured |
| embedding 8 -> 4 bits, 10% kept | 1.80 MB | +0.0023 | 0.00128 | measured |
| embedding uniform 4 bits | 2.04 MB | +0.0127 | 0.00623 | measured |
| position table 8 -> 4 bits | 0.06 MB | +0.001173 | 0.0196 | measured (mathlab, real weights) |
| low embedding rows 4 -> 3 bits | 0.35 MB | +0.0064 | 0.0183 | measured (mathlab, real weights) |
| embedding 4 -> 3 bits everywhere | 1.03 MB | +0.0386 | 0.0375 | measured (mathlab, real weights) |
| loop4 / combo block sharing | 1.62 MB | +0.0191 | 0.0118 | measured (reference, 12M tokens) |
| RoPE instead of the position table | 0.24 MB | <= +0.001 | ~0.004 | projected, gate set |
| 3:4 structured sparsity | 1.10 MB | unknown | unknown | unpriced, needs a QAT constraint |
| vocab 8192 -> 4096 | ~0.6-0.8 MB at 4 bits | unknown | unknown | unpriced, needs shards |
| ternary -> 4 or 8 levels | **negative** | +0.34 / +0.36 | dominated | measured, closed |
| any lossless repacking (T10.0) | 0.055 MB total | 0 | - | measured, closed |

Two facts this table forces:

1. **The mask curve is convex and already saturating.** Going from 30% kept to 10% kept buys 0.40 MB for
   0.0014 nats (0.0035/MB); going from 30% kept to uniform 4 bits buys 0.64 MB for 0.0118 (0.018/MB). So the
   first MB out of the embedding costs 0.0035 and the last one 0.018, a 5x rise. Any file below 6.8 MiB is
   paying steeply for embedding bytes, which is exactly why T10.1 (QAT at the shipped width) is worth more
   than every post-hoc knob combined: it removes the 0.0127 instead of trading against it.
2. **Below ~6.3 MiB, architecture is cheaper than quantisation.** 3-bit embedding costs 0.018-0.038/MB, while
   loop4's 1.62 MB costs 0.0118/MB. That ordering is the whole reason the next big move is a retrain and not
   a tighter table.

### T11.2 The frontier, as it stands

Measured points, in bytes order. `projected` means assembled from measured pieces but not itself measured;
the plan does not ship a projected row without an arm.

| artifact | MiB | nats | delta vs shipped | kind |
|---|---:|---:|---:|---|
| int8 embedding (uniform) | 8.86 | 1.5042 | 0 | measured |
| 30% kept (shipped) | 7.45 | 1.5050 | +0.0008 | measured |
| 10% kept | 7.14 | 1.5061 | +0.0018 | measured |
| uniform 4 bits | 6.82 | 1.5169 | +0.0127 | measured |
| 3 bits everywhere | 6.35 | 1.5430 | +0.0386 | cost measured on real weights, size projected |
| 2-bit low rows | 6.75 | 1.5350 | +0.0310 | same |
| combo (13,902,848 params, emb8) | 5.83 | +0.0191 expected | +0.0191 | size measured, quality measured at 12M tokens |
| combo + 4-bit-trained embedding | ~3.8 | +0.0191 + eps | ~+0.02 | projected, one retrain |

### T11.3 The best lossy combination, and how it is chosen

Procedure, in this order, because the knobs are not independent:

1. **Run the one knob that removes cost instead of adding it.** T10.1 (`--qat-emb4`) takes the uniform 4-bit
   table from +0.0127 to approximately zero, which also deletes the mask. Nothing else in the table is
   negative, so this dominates every post-hoc combination at 6.82 MiB and below.
2. **Then sort the remaining knobs by nats/MB** and take them in order until the byte target is met: RoPE
   (~0.004/MB) before combo (0.0118/MB) before any 3-bit embedding (0.018+/MB). Sparsity and vocab insert
   themselves where their arms land.
3. **Confirm the chosen combination with ONE arm, not one arm per knob.** The table's costs are additive only
   in the small-perturbation regime where they were measured; two interactions are already known and are not
   additive: QAT at 4 bits *removes* post-hoc cost rather than adding to it, and loop4's penalty at reference
   scale (+0.0191 at 12M tokens) may move with the token budget, which is why T8.3/F3 exists.

Candidate combinations, each with the run it needs and its gate:

| combo | artifact | expected nats | run | gate |
|---|---:|---:|---|---|
| C1 = T10.1 alone | 6.82 MiB | ~0 | reference, 94k steps, 2 seeds | <= 0.0002 |
| C2 = C1 + RoPE + pos4 | ~6.5 MiB | <= +0.0015 | same run (RoPE in it, pos4 post-hoc) | <= 0.002 |
| C3 = C2 + combo blocks | ~3.8 MiB | <= +0.025 | one retrain, 13.9M params, emb4 QAT | <= +0.005 over C2 |
| C4 = C3 + vocab 4096 | ~3.0-3.2 MiB | unknown | shard rebuild + the same retrain | <= +0.005 over C3 |

Decision rule, recorded so the answer is not re-argued per run: **pick the smallest file whose measured total is
within 0.005 nats of the shipped **1.5050** (measured 2026-11-23 by `bench/score.py`, artifact
sha256_16 `78943033c09321ed`, 512 batches = 2,097,152 held-out tokens; the older 1.5042 belongs to an
earlier revision of the same mask and is retired). That tolerates one label of quality loss at 0.3428 BPB/nat
(= 0.0017 BPB) and is 25x the 512-batch protocol's s.e., so it cannot be satisfied by noise.

### T11.4 What kills this tier

- If C1 measures worse than +0.005, the 4-bit embedding is not free even when trained, the mask returns, and
  the file stays at 7.45 MiB: T10.2/T10.3 are then the only routes below 6 MiB and they are trades.
- If C3's combination lands more than 0.005 worse than the sum of its measured parts, additivity is dead for
  this table and every future combination needs its own arm: the plan reverts to one knob per run, which is
  what it did before this tier existed.
- Any combo that needs a shard rebuild (C4) is decided after C3 reports, never in parallel, because C3's
  number sets the quality budget C4 is spending against.

### T11.5 Post-hoc experiments on the shipped file: one closed, one priced (measured 2026-11-23)

Before spending a retrain, the artifact itself was attacked directly. Every scale in it today is *derived*
(absmean for block gammas, absmax for embedding rows and the positional table, least squares where tried);
none was ever *fitted* against the loss. Two questions were priced at that boundary.

**Closed: the 4-bit grid is not beaten by the optimal quantiser.** `bench/mathlab.py --case real_emb_cb`
(real weights, real tokens, float64 forward, the low 5,735 rows):

| arm on the low rows | nats vs shipped | file |
|---|---:|---:|
| shipped uniform absmax 4-bit | **-0.00000** (void check, exact) | - |
| per-row 16-level Lloyd-Max codebook, fp16 levels | +0.00503 | +183 KB |
| per-row 16-level Lloyd-Max codebook, fp32 levels | +0.00503 | +367 KB |
| uniform 8-bit on the low rows (mask deleted) | +0.00251 | +1.40 MiB |

The better quantiser is the worse model: Lloyd minimises per-row L2, absmax keeps the row maximum, and the
embedding rows feed a linear readout whose sensitivity follows that maximum.
`tests/test_mathlab.py::test_a_fitted_codebook_reconstructs_better_than_a_uniform_grid` pins the mechanism.
No codebook, no format change, no new `meta_*` key. Stated limit: the testbed draws 1,024 tokens, so this
table resolves only effects above ~0.005; both rows are "not better", not quantified losses.

**Priced, NOT built: fit the deployed scales on train shards.** ~50,000 of the 29,639,680 parameters are
scales (45,568 block-row gammas plus 8,192 embedding row steps). Hold the codes fixed, make the scales the
only trainable tensors, take 200 Adam steps on `data/shards_full` batches, export, then score
`data/shards_valid` with `bench/score.py --batches 512`. Cost: ~1 h build (a `--freeze codes` path reusing
`trainer/q158.py` encode/decode) plus **15 min GPU** per arm.

| item | value |
|---|---|
| upside | -0.001..-0.003 nats expected (0.0003-0.001 BPB) |
| gate | paired delta <= -0.0010 at 512 batches vs the shipped file (10x the protocol s.e.) |
| verdict source | `data/shards_valid` ONLY; fitting on the eval set would be training on the test set |
| kill condition | a fit that is worse on valid than the derived scales closes the axis for good, because it would mean the derivation is already a local optimum of the loss, not of reconstruction |
| why it can work at all | the derived scales minimise weight error; the loss is not weight error (the gamma* derivation cost +2.2 nats deployed for exactly this reason) |
| interaction | if C1/C3 ever run, re-fit their scales afterwards; a fitted scale and a retrained code are not additive |

**Axis statement, so this is not reopened:** the quantisation knob is converged at 0.0025 nats/MiB (30% kept)
and total post-hoc slack is <= 0.005 nats = 0.0017 BPB. Below about 6.3 MiB architecture is cheaper than
quantisation (0.0118 vs 0.018-0.038 nats/MiB), and above that the mask curve is already at its corner. Cheap
nats beyond this point come from compute (the 3-pass law) or tokens, not from the file.

### T11.6 Symbolic search on a measured target - RUN, closed: the optimum is real, the prediction is not (2026-11-23)

`bench/symbolic.py` keeps the PySR search and replaces the invented target with the measured one: per row,
the ternary scale that minimises `0.5 * sum_i H_ii (gamma*q_i - w_i)^2`, Fisher on 32 held-out batches, PySR
fitted on 80% of 45,056 rows and reported on the other 20%. Stages `build` / `fit` / `price`.

Measured: the damage-optimal multiplier is 1.6-2.0x the shipped absmean (damage left 80.03 total), but four
cheap row statistics explain only **R2 0.178** of it, and deploying either form costs nats -
constant 1.7137 **+0.1018 +- 0.0009**, searched form **+0.0237 +- 0.0004** at 128 batches, against a gate of
`paired <= -0.0010`. Closed: the diagonal bound ranks arms and cannot serve as an objective, and bit
allocation cannot be predicted from row statistics either, so the embedding mask stays a measured sweep.

## Tier 12: three architecture knobs on a real shard slice (priced 2026-11-23, NOT started)

Scope: Muon (orthogonalised momentum), ReLU^2 instead of GELU in the FFN, and per-head q/k RMS norm,
screened on 15M-25M tokens of the actual TinyStories shards rather than the wt2 subset. Two of the three
already exist, which is why this is cheap: `trainer/loop.py:73` `Muon` ("orthogonalised momentum for 2D
weights, AdamW for everything else"), `trainer/model.py:41` `qk_norm` (per-head RMS on q and k), and
`ModelCfg.swiglu`. Only ReLU^2 is missing.

Rung arithmetic: reference rung, int path, batch 8 x 512, measured 13,040 tok/s, so 15M tokens = 3,662 steps
= **19 min per arm per seed** and 25M = 6,104 steps = 31 min.

| stage | what | GPU | wall |
|---|---|---:|---:|
| T12.1 build | `ModelCfg.ffn = "gelu" | "relu2"` (square the ReLU of the 4x FFN, no new params), arm wiring in `bench/method_screen.py`, one test that ReLU^2 is a different function from GELU and keeps the param count | 0 | 30 min |
| T12.2 Muon LR | Muon's update scale is not AdamW's. Micro sweep over lr 0.005 / 0.02 / 0.05 so the arm measures the optimizer rather than a mistuned LR | 6 min | 8 min |
| T12.3 micro pre-screen | base / muon / relu2 at wt2 micro, 700 steps, 2 seeds: catches an implementation error before 4 h | 8 min | 10 min |
| T12.4 main slice | base, muon, relu2, qk_norm x 3 paired seeds at 15M tokens | 3.8 h | 4.0 h |
| T12.5 extension | the same four at 25M tokens, only for arms that cleared the gate at 15M | 6.2 h | 6.5 h |

Gate: paired se at 15M with 3 seeds is 0.008-0.012 nats, so an arm is only worth a reference-scale run if it
beats base by **>= 0.02 nats paired**. Below that it is recorded as a null at this horizon and retired. No arm
is promoted on one seed.

Two traps written down before launch:
- A wrong Muon LR manufactures a fake null or a fake win. T12.2 exists for that reason: without it the arm
  measures the schedule, not the optimizer.
- `qk_norm`'s stated purpose is bounding attention logits so a **higher** LR is safe (its comment at
  `trainer/model.py:41`). Screening it at the base LR therefore understates it by construction. If it lands
  within 0.02 of base, one extension arm at 2x LR is the honest follow-up (19 min x 3 seeds) before the knob is
  retired; that is the only LR interaction this tier buys.

SwiGLU is deliberately NOT re-run: it is measured twice already (-0.0516 sd 0.0131 at micro 5 seeds, -0.0546
sd 0.0064 at small 3 seeds) and its gain halves under the int path. ReLU^2 is the untested FFN, and comparing it
against SwiGLU costs one extra 19-min arm per seed and buys a preference, not a decision.

Ordering: T12.1 then T12.2 then T12.3 (46 min of GPU in total, and it is the only spend that can cancel the
rest), then T12.4. Quotes are per launch; nothing here starts unasked.

## The next decision: GQA at n_kv=2, or the combo retrain (recorded 2026-11-23)

Both are quality decisions, not performance ones, and both are already priced.

GQA at `n_kv=2` buys **-3.7M parameters (-12.5%)** for nats that were never measured: the step time
does not move (1,031.9 ms against 1,047.2), because every query head still multiplies its own k and v.
### T12.6 GQA at reference scale, 3 seeds (priced 2026-11-23, arms built, NOT started)

Measured already, so only quality is open: n_kv=2 keeps params at 26,493,952 (-12.5%), leaves the step
time where it was (1,031.9 ms against 1,047.2) and lowers peak VRAM by 75 MiB at batch 8 (1,820 -> 1,745).

Arms are registered in `bench/method_screen.py`: `int_15m` (base), `gqa2_15m`, `gqa4_15m`, all at
reference rung, int path, batch 8 x 512, `_steps` 3,662 = 15M tokens. Cost: 15M / 15,385 tok/s =
**975 s = 16.3 min per arm per seed**; three paired seeds against `int_15m` is **~50 min of GPU**
(more if `gqa4_15m` is included, 16.3 min per seed).

```
python -u -m bench.method_screen --rung reference --arms int_15m gqa2_15m --seeds 1 2 3 --steps 3662
```

Gate: promote only at **>= 0.02 nats paired** and never on one seed. On a null, record the number and
close the item - GQA then stays a flag that is off.

If it wins, the artifact needs its own measurement: GQA shrinks the blocks, not the embedding, so the
saving shows up in the block half of the file (5.05 MB of the 7.81 MB) and `save_compressed` has to be
re-run and scored on the 512-batch protocol before any claim about bytes.

The combo retrain (`layers 4, depth 8, share_attn`) is the only run that changes what ships:
13,902,848 params, 5.83 MiB at emb8, measured **+0.0191 nats** at reference scale, about 3.1 h on Kaggle
or 12 h locally, and its dry run and export are already verified.

Order: GQA first (19 min x 3 decides whether the parameter lever is free), then the combo retrain unless
GQA plus combo is what actually ships. Do not start either unasked.

## Tier 13: the open-model route to a <=1B model that scores on benchmarks (priced 2026-11-23, NOT started)

Why this tier exists: pretraining 1B from scratch on this budget is 363 weeks of Kaggle quota (T13.0),
so it is not a candidate. A <=1B model that beats its own class is obtained by compressing, distilling
and RL-tuning a model somebody else already paid to train. This tier prices that, in the order that
yields the most benchmark per GPU-hour, and states which rows need money.

### T13.0 The arithmetic that sets the ceiling (measured constants, no guessing)

Compute-optimal is `C = 120 N^2` MACs. The quota is `30 GPU-h/week x 3.07 T-MAC/s x 3600`
= **3.3e17 MAC/week** (Kaggle measured: 34,507 tok/s aggregate on 2x T4 = 124.2M tokens per wall-hour).

| target | MACs at D/N 20 | weeks at 3.3e17/wk |
|---|---:|---:|
| 150M | 2.7e18 | 8.2 |
| 300M | 1.08e19 | 33 |
| 500M | 3.0e19 | 91 |
| 1B | 1.2e20 | 363 |

Inverted: `N = sqrt(3.3e17 x weeks / 120)`. 8.7 weeks -> 155M; at the measured 4.6 T-MAC/s dp4a ceiling
instead of 3.07 -> 190M. The shape (`N ~ sqrt(C)`) is not in doubt; the constant rests on one measured
point at 29.6M, and it would take a 10x error to move the answer to 500M.

VRAM: 16 B/param for fp32 masters + AdamW (150M = 2.4 GB, 300M = 4.8 GB) against 6.2 B/param with
Adam8 (0.93 / 1.86 GB). Kaggle gives 14.56 GB per T4; local is 4 GB, so 7B and 9B cannot be held for
training at any precision.

What a 150M actually does, so the number is not oversold: fluent multi-paragraph English; one- and
two-step instructions; JSON, summarise, rewrite, classify, extract with an example in the prompt; short
Python (a function from a description, ~10-20 lines). It cannot recall specific facts, cannot do
multi-step arithmetic or reasoning, and GSM8K is 0. Benchmarks land at MMLU ~25% (chance for 4-way),
HellaSwag upper-20s to low-30s, ARC-easy low-30s, which is the GPT-2-small (124M) band.

Consequence: 150M pretrained is the $0 ceiling. 300-500M needs T13.6. 1B needs rent.

### T13.1 Post-hoc int4 on an open 0.5-1B checkpoint, ~2 h Kaggle

Per-group int4 weights, per-token int8 activations, calibration only, no training. The nibble packer
and the mixed-width table writer already exist for the embedding (`trainer/export.py::_int_table`,
`emb_hi`), so the work is generalising them to any 2-D weight plus a calibration pass over domain text.
Cost: 1 B weights at batch 1, 128 x 2048 calibration tokens = minutes of forward. Output bytes
~0.5 B/param plus scales (1B -> ~550 MB).

Gate: on held-out domain text, post-hoc int4 on an ordinarily-trained model is expected at +0.02 to
+0.05 nats against its own fp16 form (our only measured post-hoc datapoint is the 4-bit embedding,
+0.0127); coherence distinct-3 must stay >= 0.97. Ship only when bytes and task loss both beat the fp16
baseline being replaced. A post-hoc ternary attempt is NOT part of this item: on a model trained at
full width it is the one form measured to be invalid (bit-width frontier, `NOTES.md:173`).

### T13.2 QLoRA fine-tune of the int4 model, 1-3B tokens per week of quota

Frozen weights keep about a third of the training FLOPs (forward only for the base, backward through
adapters), so a 1B model sees roughly 3x the tokens per GPU-hour that full training would. Task-quality
gate only: exact-match or unit-test accuracy on the target task, not nats. 1B QLoRA on Kaggle is
feasible at batch 1 with checkpointing; 7B is batch 1 and slow.

### T13.3 One GRPO round, ~1 week of quota, and it is decode-bound

Budget: 8 rollouts x 256 tokens x 10k prompts = 20.5M generated tokens. At the few hundred tok/s a 1B
int4 model gives on one T4, that is about a week of quota per round, and the FLOPs are not the binding
term. Prerequisite, unchanged from the KV-cache work: torch decode is unpaved here (47-117 tok/s
measured at 29.6M, and the same compiled code measured 227 then 45 tok/s), so a hand-written decode
loop with fixed buffers is required before any RL round is worth launching. Reward must be verifiable
(unit tests, exact-match arithmetic): a learned reward model is a separate training run.

### T13.4 Distil a 30B+ teacher into a 1B student, needs rent, ~$100-250

5B distilled tokens at 1B = 3e19 MAC. At 25-40 T-MAC/s on a rented 24 GB card that is 200-400 GPU-hours.
This is the only row in this tier that reaches "punches above its weight" at 1B, and it is the honest
price of that claim.

### T13.5 Ternary-QAT conversion of an existing checkpoint, needs rent, days

BitNet-style conversion is a training run at 5-10% of the original pretrain tokens. At 1B that is
10-20B tokens = 2-4 years of quota at the measured 1,000 tok/s aggregate, and at 7B/9B the fp32 masters
alone are 28-36 GB. Not a $0 item at any model size above 150M.

### T13.6 The only $0 path to 300-500M: a pipelined tensor-core int8 GEMM

Measured: the hand-written `mma.sync` kernel reaches 0.73 T-MAC/s = 1.1% of the 65 T-MAC/s T4 int8
peak, ~6x slower than local dp4a, because it has no software pipelining (`kaggle/tc_probe`,
`bench/tc_gemm.cu`). A cutlass-grade pipelined kernel at 25 T-MAC/s is 8x the current rate, which makes
500M ~11 weeks of quota and 1B ~45. Cost is 2-3 weeks of coding at this project's measured pace, not
money; it is the only lever in this document that converts effort into compute.

### T13.7 The $0 endpoint: 147M on 3B tokens, 8 weeks of quota (priced 2026-11-23, NOT started)

This is the largest model this stack can actually finish on free quota, and it is the endpoint the
whole plan has been building toward. It is not the shipped 29.6M artifact and it does not replace it.

Config, verified by construction (`dataclasses.replace` on the reference rung, params counted):
`d=1024, layers=11, ffn=4096, heads=16, vocab 8192, ctx 512, tied head` -> **147,372,032 params**.
Artifact 41-49 MiB at 0.35 B/param (ternary blocks plus an 8-bit embedding).

Cost arithmetic. Measured anchor: 34,507 tok/s aggregate at 29.6M = 2 x 3.07 T-MAC/s. MAC/s is
constant in N (6N MACs per token, so tok/s scales as 1/N), which gives 6,948 tok/s aggregate at 147M.

| tokens | wall-hours at 2 GPUs | GPU-hours | weeks of the 30 GPU-h quota |
|---|---:|---:|---:|
| 3.0B | 120 | 240 | **8.0** |
| 10.0B | 400 | 800 | 26.7 |

Why 3B: at a fixed 8 weeks the compute-optimal split is `N = sqrt(2.64e18 / 120)` = 148M and
`D = 20N` = 3.0B, so the quota-derived N and the Chinchilla split coincide here. Overtraining to 10B
buys about 0.02-0.03 nats per doubling for 3.3x the quota; it is the right move only if quota would
otherwise sit idle, which it will not while T13.1-T13.3 are open.

T13.7a prerequisite probe, ~9 min of quota: 200 steps at 147M, per-GPU batch 8, to replace the 1/N
extrapolation with a measurement. If measured aggregate tok/s is below 5,500 the table above is >25%
optimistic and the token target drops to 2.2B for the same 8 weeks. Do not start the full run off an
extrapolation.

Data: the mix already specified in `docs/KAGGLE_PLAN.md` (FineWeb-Edu sample-10BT bulk, Cosmopedia v2
slice, math 12%, python 8%, with math and python repeated 2-3x per the measured compute law). 3B tokens
is a single pass over a 3B slice, so the repetition question does not arise.

Gate, and it is a comparison not an absolute: BPB on a held-out mix slice, never training loss. The
paired control is an equal-quota small arm, `60M on 7.35B tokens` (same 240 GPU-h, D/N 122). The 147M
arm must beat it by **>= 0.02 nats** on held-out mix text. If it does not, the smaller model ships: same
quality, fewer bytes, cheaper to serve. This is the only place in the plan where a bigger model is
compared at equal compute rather than at equal tokens, because at fixed quota that is the only fair test.

Arms to register in `bench/method_screen.py`: `n147_d3b` and `n060_d735b` (the latter exists only as the
control). Kaggle twin: `--gpus 2 --batch 8 --int --act-ckpt --qat acts` with the larger `d/layers/ffn`.

### T13.8 The checker bench: the reusable verifier everything else needs (priced 2026-11-23, NOT started)

Why it is its own item: T13.9 (keep the answer that passes) and T13.3 (use passes as the RL reward) are the
same machinery wearing two hats. Building it once, as a library rather than inside an experiment script, is
the difference between one day of work and three copies of the same regex. It also costs no GPU, so it can
be built while a training arm runs.

What it is: `bench/checker.py` plus a task registry. One task is
`(name, list of prompts, list of references, verifier)`, and `verifier(answer_text, reference) -> bool`
is mechanical in every case that matters here:

| verifier | used for | rule |
|---|---|---|
| numeric exact | GSM8K, MATH | normalise (strip units, commas, `$`, trailing period), compare the last number in the text to the reference, tolerance 1e-6 |
| expression equivalence | MATH | optional, only if sympy is already installed; otherwise fall back to numeric |
| unit tests | code tasks | write the answer to a temp dir, run the task's tests in a subprocess with a hard timeout, no network, pass = exit 0 |
| rule match | rewrite/format tasks | the task carries a callable; no learned reward model anywhere |

API kept deliberately small so RL and eval share it: `load_task(name, n)`; `score(samples, references, ks)`
returning pass@1, coverage (any sample right), and majority-vote accuracy per k in `ks`. Samples are plain
text lists, so the bench does not know or care whether they came from a 147M model or a 1B one.

Constraints, all learned the hard way in this repo: no new dependency (sympy only if present; the repo has
numpy, torch, pytest, sentencepiece); every subprocess has a timeout and a temp working directory; seeding
is explicit and a re-run reproduces the same sample set; results are written to `logs/checker-<task>.json`
so a number can be traced to the run that produced it.

Data: GSM8K test (1,319 items, about 1 MB of JSONL) and a MATH slice. Downloaded once by hand into `data/`,
which is already gitignored, because Kaggle kernels run without network. `data/` is 4.2 GB already; this
adds a few MB and no tracked bytes.

Cost: one day of build, zero GPU. Then T13.9's screen is 5 GPU-h and T13.3's rollouts reuse the same tasks.

Gate for the checker itself, and it must be met before anything downstream trusts a number: a self-test on
known input - one correct and one wrong sample for each verifier kind, scoring 1.0 and 0.0 respectively, and
a code task whose sample fails a real test must be scored as a failure. This is the repo's standing rule that
a metric must see a known positive before its null is believed.

### T13.9 Search plus a checker: the item that decides the 150M claim (priced 2026-11-23, NOT started)

What it tests: whether a 147M model, allowed many tries and told which try is right, reaches the accuracy of a
1B model that answers once. Measured precedent: Pythia-160M scores 0.27% at one try on MATH and reaches
57% coverage at 10,000 tries (Brown et al., arXiv 2407.21787); SWE-bench Lite 15.9% -> 56% at 250 tries.

Prerequisite (blocks the item): a fixed-buffer decode loop. Measured decode here is 45-227 tok/s and the
same compiled code gave both numbers, so sampling 100x is not affordable until decode is predictable.

Build, no GPU: `bench/search_eval.py` - load a checkpoint, sample k continuations per problem at
temperature > 0, extract the final numeric answer by regex, score by exact match, report pass@1, coverage
(any sample right), and majority-vote accuracy as a function of k in {1, 4, 16, 64, 100}. Verifier is
mechanical for GSM8K and MATH; no reward model, because reward models are measured to plateau past a few
hundred samples.

Cost: 200-problem screen at k=100 is 5.1M generated tokens = about 5 GPU-h at 300 tok/s; the full
1,319-problem GSM8K at the 147M checkpoint is about 33 GPU-h. Screen first.

Gate: `>= 35%` absolute on GSM8K at k=100 with majority vote, which is within 5 points of Llama-3.2-1B
answering once, AND at least 10 points above the same model at k=1. If coverage is high but majority
vote stays near zero, the model cannot produce a right answer often enough and the next lever is T13.2
(training), not more samples - close the item with that reading rather than raising k.

### T13.10 Latent recurrence: extra depth at test time without extra bytes (priced 2026-11-23, NOT started)

What it tests: whether reusing the same blocks for extra passes buys capacity per byte. Precedent: Geiping
et al. 2025 (recurrent depth) iterate a small model at test time and match much larger ones. Never
measured in this repo; the existing sharing results (share_attn null, share_mlp +0.37) are about training
weights shared across *different* depths, which is a different question.

Build, no GPU: `ModelCfg.loops: int = 1`, the block stack applied `loops` times with the same weights, an
extra residual-free entry and exit so the repeated block sees the same scale. Export needs no change:
`save_compressed` already dedupes shared tensors by `data_ptr()`.

Cost: 2 arms (loops 1 vs 2) x 3 seeds at 15M tokens. Loops 2 takes twice the wall clock per step, so the
honest controls are TWO: loops 2 at 15M tokens against loops 1 at 15M (equal tokens, twice the compute)
and against loops 1 at 7.5M (equal compute, twice the tokens).

Gate: loops 2 must beat the equal-compute control (loops 1 on 7.5M tokens) by `>= 0.02` nats paired. That
is the only version of the claim that says "depth at test time is cheaper than parameters"; beating the
equal-token control proves nothing because it spent twice the compute to do it. If equal-token wins but
equal-compute loses, the item is closed as compute-heavy rather than capacity-cheap.

### T13.11 Ordering and kill conditions

Order: T13.8 checker bench (1 day, no GPU) -> T13.1 (2 h) -> T13.10 build+arms (5 h GPU, no ship risk) ->
T13.7a probe then T13.7 if the probe holds -> T13.9 once a fixed-buffer decode loop exists -> T13.2 (weeks of
quota) -> T13.3 (one round) -> T13.4/T13.5 only if rent is approved -> T13.6 in parallel with whichever of
those is running, because it is CPU-side coding.

Kills: if T13.1 loses more than 0.05 nats on the target task, int4 is abandoned for that model and the
open-model route ends at fp16; if a GRPO round shows no measurable task-accuracy gain, RL on a 1B stops
being a lever at this budget and the quota goes back to distillation of more tokens; if T13.7's 147M arm
fails to beat the equal-quota 60M arm by 0.02 nats, the plan's ceiling is 60M-scale and the 147M row is
deleted rather than retried with more tokens; if T13.9 shows high coverage with majority vote near zero, the
150M claim is retired for the trained model and reopened only after T13.2.

## Tier 14: novel functions, not rewrites (priced 2026-11-23, NOT started)

Exact equivalence is closed, by machine, not by opinion: `bench/mathdump.py` dumps one real step as
verified numpy (661 nodes, 75 aten targets, grads to 2.0e-05) and two rewrite passes run on that dump -
common-subexpression elimination removes 28 duplicate expressions and **0 matmul MACs**, and no chained
matmul has a cheaper association. The step's 1.019 G-MAC is minimal *for the functions it computes*.
Every remaining gain is therefore a different function, discovered or guessed, and paid for in nats.

Rule for the whole tier: a discovered function ships only if it is (a) expressible in the deployed
stack, (b) better than the measured incumbent on a paired arm that clears the standing gate, and (c)
cheaper in a quantity the profiler already shows as a bottleneck. Symbolic fit quality is not evidence.

Measured incumbents this tier builds on (do not re-run these):

| replaced function | measured cost |
|---|---|
| GELU as `tanh` | dCE -5.7e-08 nats, logits 5.8e-05 -> free |
| `exp` as an 8-term polynomial in softmax | dCE **+0.00877** nats, max logit error 0.474 |
| per-channel ternary gamma | 44.8% vs 44.4% MRE, no gain |
| PySR on per-row gamma damage | R^2 0.178 on a row split; priced +0.0237 nats against a -0.0010 gate |
| post-hoc scale fitting (`bench/symbolic.py`) | damage-optimal gamma 1.6-2.0x absmean; all forms fail the gate |

### T14.1 The page head at the reference rung: CLOSED before running it (measured ceiling 3.9%)

Measured 2026-11-23, reference shapes, fp32 fp32 GEMMs on the shipped card: the tied head's three matmuls
(logits `h @ E.T`, `dEmb = dlogits @ E`, `dH = dlogits.T @ h`) cost **40.1 ms of a 1,026 ms step = 3.9%**,
even though they are 39% of the MACs. They are the only big GEMMs in the step and run at GEMM speed; the
rest of the step is small ops. So a 42.7x MAC reduction on the head can save at most ~3.8% of step time,
which fails this arm's own >=10% step-time gate by arithmetic. No 2.4 h arm was started.

The head becomes a time lever only when its share grows: vocabulary large relative to `d`, or a device
path where the head runs through dp4a (int head) while the body does not.

### T14.1b If it is ever revisited, this is the arm

`trainer/head_factor.py` already measures 42.7x fewer MACs on training NLL (per-page offsets). The dense
head's three matmuls are 39% of a step's MACs (census, `bench/mathdump.py`). What has never been measured
is what the structure costs in quality *at the rung that ships*.

- Arms: `dense` (`n_pages=0`) vs `page` (`ModelCfg.n_pages=64`, so 128 offsets per page; the knob and its
  tied-offset path already exist in `trainer/model.py` and `trainer/head_factor.py`), reference rung,
  12.0M tokens each, 3 paired seeds = 6 runs x ~24 min = **~2.4 h**, one GPU job at a time.
- Record per arm: val nats, step ms, and the head's share of step time (profile, not nominal).
- Gate: page head within **+0.02 nats** of dense at equal tokens ships as the default head if it also cuts
  step time >=10%; between +0.02 and +0.05 it is a capacity lever only; above +0.05 it is dead.
- Kill condition: if step time does not move, the MAC saving is not on the critical path (the head is
  memory-bound at these shapes) and the quality cost buys nothing.

### T14.2 A learned residual or dynamic temperature for the page head

The structural bias of a two-level softmax is that `P(offset | page)` is not shared the way a dense softmax
ties it. Two cheap repairs, fit rather than guessed:

- `tau(page_entropy, offset_entropy, step)`: a scalar temperature on the two logits blocks, fitted by
  minimising the gap between the page head's per-token gradient norm and the dense head's on the same
  batch. Grid or 20-step Adam on 3 scalars, then frozen for training.
- a low-rank residual `dlogits = U V^T` with rank 8-32, added to the page logits (parameters counted
  against the 29.6M budget, not free).
- Cost: **~1 h build + 30 min fit + 2 arms x 3 seeds (~2.4 h)**.
- Gate: recovers >= 80% of the nats gap measured in T14.1 at <= 5% of the dense head's MACs. Anything
  weaker is not a head, it is a dense head with extra steps.

### T14.3 An update rule discovered for ternary STE gradients

AdamW's normalisation is scale-free per element, which is why every lossy optimizer-state scheme measured
so far either diverged or merely saved memory. The searched object here is the *update*, not the state:
a closed form `dw = f(g, m, v, w, code, step)` with `f` built from a small operator set (sign, clamp,
normalise, sqrt, powers, min/max).

- Data: dump `(g, m, v, w, code, step, loss)` from 200 real steps of an existing int/ternary run
  (`bench/` script, no new arm) - this is the only trustworthy source; a synthetic quadratic lied before
  (it scored 0.999 while the tracked update was 61% wrong).
- Fit: PySR on the dump with the objective "predicted update direction agrees with the surviving good
  update", then the candidate is *trained with*, never scored offline only.
- Gate: at wt2 micro, paired 3 seeds, **>=30% fewer steps to a fixed loss** and no divergence; then a
  5-epoch horizon check before it may touch a reference arm. Anything under 30% is inside schedule noise.
- Cost: **~2 h build + 60 min micro arms**; no reference run without clearing the micro gate.
- Feasibility result (2026-11-23): dump and fit BUILT AND RUN. `bench/ste_dump.py` writes 921,600 rows
  from 200 real wt2 micro steps in 44 s; PySR recovers the adaptive rule at R^2 **0.9990** against a
  0.7900 analytic baseline in 122 s (`0.9027*(m + 0.1119 g)/sqrt(v + (g/4.2017)^2)`). So the search can
  see the rule; what is unmeasured is whether any modification trains faster. Next: screen four
  candidates (gradient-augmented normaliser, clipped normaliser, trust-ratio exponent, momentum/gradient
  mix) at ~1.5 min per seed, 3 paired seeds per candidate = **~20 min GPU plus build**.
- Screen result (2026-11-23, 700 steps, 3 paired seeds): only the gradient-augmented normaliser helps,
  **val 5.3221 vs 5.4106 paired -0.0885 (se 0.0114), 521 vs 635 steps = -18.0%**; clip is null; the
  fractional power and the sign mixture cost. **Gate not cleared (18% < 30%)**, so no reference arm.
  Required before crediting the rule: an update-norm-matched LR control, because the win may be a
  larger effective step. Then, if it survives, tune the coefficient `c` in `(mh + c g)` (3-4 arms,
  ~14 min).
- Controls done (2026-11-23): LR-matched control (adam at 1.08x, the dump's update-RMS ratio) scores
  5.4193, **+0.0087 worse** than plain adam, so the win is not a larger step. `c` sweep 0.1119/0.3/0.6/1.2
  = 5.3221/5.3218/5.3251/5.3244, flat -- no tuning left. Verdict: real sub-gate effect (18% vs 30%),
  AdamW remains the default; only a 3-epoch horizon check (~27 min, 2 arms x 3 seeds) could reopen it.

### T14.3b Horizon check: the gradient-augmented rule over 3 epochs (wt2 micro)

Does the -18% steps / -0.0885 nats gain survive saturation? One epoch is the regime where the effect was
found, and our record shows gains move with horizon (depth sharing held, SwiGLU halved under the int path).

- Command: `python -m tools.jobs run t14.3-horizon` (wraps `bench.rule_screen --rung micro --rules adam grad`).
- Cost: **~8 min GPU** for the full 3 seeds by the job's own estimate (6.3M tokens per seed, 40k tok/s);
  measured per-arm rate at 700 steps is 65-72 s, so a 3-epoch arm is ~3-4 min and the whole job ~25 min.
- Gate: paired held-out diff **<= -0.05 nats** for grad vs adam, 3 seeds, plus the printed steps-to-target
  as the secondary read. Nothing under 0.05 is credited.
- Pass: carry the rule into T14.3c. Fail: close T14.3 as a sub-gate micro effect; AdamW stays default.

### T14.3c Transfer check: the same rule at the rung that ships (wt2 reference)

The only local test that can justify using the rule in a real run, because every measured effect so far has
been rung-dependent.

- Command: `python -m tools.jobs run t14.3-ref` (wraps `bench.rule_screen --rung reference --rules adam grad`).
- Cost: **~96 min GPU** measured basis (8.2M tokens per seed at 18,400 tok/s = ~7.4 min/arm, 2 arms x 3
  seeds = 44 min of compute; the job prices it at 22.6 min per seed-set including eval, so budget 1.5-2 h).
- Gate: paired held-out diff **<= -0.05 nats** (the reference rung's own gate). Report the ratio of held-out
  gain to extra wall-clock, since the rule costs ~5% more per step.
- Pass: make `rule_grad` the default optimiser for new reference arms and record the transfer. Fail: close
  T14.3, keep AdamW, write both numbers down.
- Ordering: T14.3b first (cheap), T14.3c only if T14.3b's mean is negative; a horizon null retires the rule
  without paying the reference cost.

### T14.4 Softmax / normalisation: CLOSED by measurement (2026-11-23)

Measured on the shipped artifact over 16 held-out batches of 8x512 (`bench/exp_search.py`), and in
isolation on the exact shape one step uses:

| exp replacement | dnats vs exp (se) | top-1 | elementwise time |
|---|---:|---:|---:|
| degree-8 polynomial, clamped | **+20.996** (0.036) | 0.6183 | 56.5 ms |
| degree-12 polynomial, clamped | **+23.814** (0.047) | 0.6183 | 81.4 ms |
| `(1+u/256)^256` by squaring | -0.0074 (0.0001) | 0.6183 | 20.1 ms |
| `(1+u/1024)^1024` | -0.0019 (0.00003) | 0.6183 | 23.1 ms |
| `(1+u/4096)^4096` | -0.0005 (0.000007) | 0.6183 | 26.8 ms |
| `exp` (baseline) | 0 | 0.6183 | 4.1 ms |
| torch fused `log_softmax` | 0 | - | **1.58 ms** |

Two findings, both against the premise:

1. On real logits the polynomial is not a small approximation, it is a different distribution: clamping
   removes the tail mass and costs 21 nats. The small-shape +0.00877 from `bench/mathlab.py` did not
   survive the real logit range, which is why a function substitution is scored on the artifact.
2. The transcendental is not slow here. `exp` on this GPU is one SFU pass (4.1 ms), the fused
   `log_softmax` is 1.58 ms, and every pure multiply/add replacement is 5-17x slower. The whole
   elementwise softmax is 1.6 ms of a 1,026 ms step (0.16%), so even a free `exp` saves nothing.
   The squaring forms also read as a loss *improvement*, which is only a flatter distribution, not a
   better model: same top-1, same artifact, different likelihood. Do not quote those as gains.

### T14.4b The original search, if a future device path makes `exp` matter

`exp` is the only transcendental left in the hot path once GELU is `tanh` (free, measured). The head's
softmax and the chunked-CE double `exp` pass are where it is paid: chunked int8 CE costs +18.6% step time
and the residual is attributed to exactly those two passes.

- Search rational and piecewise forms against the *real* 8192-way logit distribution (use
  `bench/mathlab.py` loaders, not a synthetic range): `1/(1-x+0.5x^2)`, `relu(x+c)^2` with a fitted `c`,
  and a degree-4 rational as baselines. The polynomial baseline is already measured: **+0.00877 nats**. 
- Gate: <= **+0.002 nats** on the 512-batch protocol, and a measured step-time win of >=3% on the int
  path. If the form needs a branch or a table lookup per element it is not cheaper on this GPU.
- Cost: **~1 h build + 20 min scoring**; no training arm needed for the top-1 loss path (it is a
  function substitution on a scored artifact), a training arm only if it ships.

### T14.5 Ordering and kills

1. T14.1 first: it is the only item that can remove 39% of the arithmetic, and its result decides whether
   T14.2 exists at all.
2. T14.4 second: cheapest build, and the +0.00877 baseline already sets the bar it must beat.
3. T14.3 last: the highest variance and the only one needing a training loop to believe. Its micro gate
   must be cleared before a reference rung is even priced.
4. A symbolic form that fits well but fails a paired arm is written down here and retired, the way the
   per-row gamma and the closed-form embedding work were.

## Tier 15: eight proposed techniques, triaged against what is already measured

Written 2026-11-23. Every verdict below cites an existing measurement rather than an opinion; the three
"closed" items are closed because the number is already on file, not because the idea sounds weak.

### T15.1 PySINDy for training-trajectory dynamics: lr(t)/wd(t) from flip rate - LIVE, weak prior

Idea: fit `d(flip rate)/dt = f(flip, grad_norm, lr)` from a logged run and integrate the schedule that keeps
flip rate on the trajectory that was empirically best.

- What is missing: flip rate is logged only as one last-50-step number per arm (`bench/qat_screen.py`), so a
  windowed log is the prerequisite (~20 min build).
- Prior against it: the lr *shape* axis has been swept twice and lost (`lr2x` +0.4098, `lr_half` -0.0524 on
  wt2 micro), and cosine-to-0.1 already sits at that optimum. This is a schedule recut, not a new function.
- Cost: **20 min build + ~12 min GPU** (2 schedule arms x 3 seeds at 700 steps), gate <= -0.05 nats paired.

### T15.2 Evolutionary program search over CUDA schedules - LIVE, priced out

Idea: mutate warp-tile layouts and smem padding, score with a hardware timer.

- Existing numbers bound the prize: a reference step is 1,026 ms of which kernel time is 944 (gaps 2.7%),
  and `dp4a` forward is 53.5 ms at 2.88 T-MAC/s against a 4.6 T-MAC/s large-shape ceiling. Recovering that
  entire kernel gap is **~1.8% of a step**, before any search cost.
- Verdict: do not start. It is the same work as the fused-kernel rewrite already deferred (T12-era, 1.23-1.61x
  host tax closed), at a fraction of the payoff.

### T15.3 Optimizer search scored by real loss drop per step - LIVE, best next build

Idea: instead of fitting AdamW (T14.3) and then testing four hand-picked variants, score a *population* of
rules by the loss drop they actually produce, and keep the code in a 15-30 line policy rather than a PySR
one-vector.

- Precedent that makes it credible: T14.3's one searched form delivered -18.0% steps and -0.0885 nats held
  out, and survived an update-norm-matched LR control (adam at 1.152x = 5.4143, worse than plain 5.4106).
- What must differ from the offline fit: the objective is measured loss drop, never agreement with AdamW.
- Cost: **~1.5 h build + ~2 h GPU** for a 10-candidate population x 3 seeds x 3.5 min. Gate: <= -0.05 nats
  at micro, then T14.3c's reference test before any credit.
- **T15.3a harness (build, no GPU):** `bench/rule_search.py` -- a policy is a function
  `update(g, m, v, w, step_frac) -> dw` of 15-30 lines, not a scalar. Score = mean loss drop over the FIRST
  K=50 steps of a 700-step micro run (cheap, no eval), then re-score the top 3 over the full 700 with 3
  seeds. Population 10, one mutation parent, 3 generations = 30 short scores (30 x 50 steps x 70 ms =
  **~2 min**) plus 3 x 3 full arms (**~10 min**). This is the whole reason it is affordable: short-horizon
  screening is 20x cheaper than full arms.
- **T15.3b population run:** the loop above, gate <= -0.05 nats paired at micro; winner then takes T14.3c's
  reference test. Kill condition: if no candidate beats `grad` (-0.0637 with T15.6, -0.0885 alone) after 3
  generations, record the Pareto front and stop -- the update family is mined out.
- Interaction to handle, not ignore: T15.6's boundary surrogate and the `grad` rule both act on the same
  gradient, so a candidate that assumes flat STE must be scored WITH `boundary=0.5` once T15.6b lands.

### T15.4 SMT proof of integer bounds - CLOSED as a lever

The bounds it would prove are already measured safe with margin: `ACC_SAFE_K = 16384`, `ACC_DW_SAFE_T =
133144`, and the one place a static scale was unsafe (int8 attention) was rejected by a measured bound at
345.3 binades against ~126 admissible. The dp4a kernels carry no runtime clamp to remove and dispatch is by
shape, so a proof buys no time and no nats. Keep the numbers, skip the prover.

### T15.5 Closed-form gamma*(W) - CLOSED three times

1. Deployed: reconstruction MSE -15% but the shipped score went 1.5042 -> **3.7277**.
2. PySR on 45,056 real rows: R^2 **0.178**, priced **+0.0237 nats** against a -0.0010 gate.
3. The damage-optimal gamma is 1.6-2.0x absmean, which is exactly why the closed form loses: QAT made gamma
   part of the trained function (masters drift to 7.05 nats bare).
The one surviving variant is T11.5 (fit the deployed gammas with codes fixed, 200 Adam steps): 1 h build +
15 min GPU, gate <= -0.0010.

### T15.6 Boundary-aware STE backward surrogate - MEASURED, pays at micro

Idea: multiply the STE gradient by `k(w/gamma, code)`, concentrating gradient near the switching boundary
rather than treating every element alike.

- Why it is still open: T14.3 changed the *update*; nothing has changed the *gradient* that reaches the
  master. This is the only item on the list that alters gradient flow rather than the readout.
- Shape to try first (one line, no search): `k = 1 + a * (1 - tanh(((w/gamma) - 0.5)^2 / s))`.
- Cost: **~15 min build + ~10 min GPU** (a in {0.5, 1.0} x 3 seeds at 700 steps), gate <= -0.05 nats. A
  PySR fit of `k` from the existing dump is a second step only if the hand-shaped version moves.
- **Result (built and run, 13.5 min):** `trainer/qat.py::ternary_boundary(w, a=0.5, s=0.25)`, backward
  scaled by `1 + a*(2*exp(-((|w|/gamma - 0.5)/s)^2) - 1)` and normalised per row so the mean gradient scale
  stays exactly 1. wt2 micro, 700 steps, 3 paired seeds, AdamW throughout: adam 5.4073 / 634 steps to target
  | **a=0.5 5.3436 / 534 steps (-15.8%), paired -0.0637 sd 0.0158 se 0.0091** | a=1.0 5.3717 / 555,
  paired -0.0356 se 0.0043. Forward value bit-identical to flat STE, so codes and the exporter are
  untouched. Tests: `tests/test_qat.py::test_boundary_surrogate_changes_only_the_gradient`,
  `::test_boundary_amplitude_above_one_is_rejected`.
- T15.6a (next, if wanted): width sweep `s` in {0.15, 0.25, 0.5} at a=0.5, 2 extra arms, ~7 min.
- T15.6b (the rung test, registered as job `t15.6-ref`): wt2 reference, 3 epochs, 3 paired seeds, ~96 min.
  Gate <= -0.05 nats. Only this can justify training a shipping candidate with `boundary=0.5`.
- **T15.6c Result, the combination (measured, 16 min):** `grad` and `boundary=0.5` stack almost additively.
  One invocation, same seeds, one control: adam 5.4050 / 634 steps | grad 5.3169 / 518 (-0.0881) | boundary
  5.3439 / 536 (-0.0612) | **both 5.2662 / 451 = -28.9% steps, paired -0.1389 se 0.0103**. Sum of parts
  -0.1493, so 93% kept. Per-step cost +17%, so the honest wall-clock claim is **1.20x**, not 1.41x.
- T15.6d (registered as job `t15.6-ref`, extended to four arms): the reference-rung test now compares adam,
  grad, boundary, and the combination in one run -- 4 arms x 3 seeds at 8.2M tokens, **~2 h**. Gate: the
  combination must beat both single arms and beat adam by <= -0.05 nats; a tie between combo and `grad`
  alone means the boundary surrogate is redundant at scale and only `grad` ships.

- **T15.1a instrumentation (build, no GPU):** log flip rate every 25 steps instead of once per arm:
  `bench/qat_screen.py` already computes `code_change_rate` from `code_snapshot`; add a windowed list to the
  arm output (`curve_flip`). Prerequisite for both T15.1 and T15.7; ~20 min.
- **T15.1b schedule arms:** fit `d(flip)/dt = f(flip, grad_norm, lr)` (PySINDy, degree 2, on one 2000-step
  micro log = **~4 min GPU**), integrate the schedule that holds flip rate on the curve that scored best,
  then train it against cosine: 2 arms x 3 seeds at 700 steps = **~8 min GPU**. Gate <= -0.05 nats.
- Kill condition: the lr *shape* axis has already lost twice (`lr2x` +0.4098, `lr_half` -0.0524), so a null
  here closes flip-rate control in writing rather than leaving it to be re-proposed.

### T15.7 Dynamic lr/wd coupled to flip rate - same experiment as T15.1

Listed separately by the proposer, but it needs the same windowed flip-rate log and the same arms. Do not
budget it twice.

### T15.8 Auto bit-allocation law - CLOSED as a closed form, live only as a measured sweep

- Three closed forms for embedding damage were built and all failed (first-order predicted -0.000000 vs
  measured +0.0009; second-order 5.99e-11 vs 9.0e-04; exact first-order coefficient ranking 0.0011 vs
  0.0009, i.e. 2 s.e. worse). The diagonal Fisher bound **ranks** arms but does not **price** them (its
  ratio drifts 9.8 -> 0.33 across masks).
- The allocation that ships is a measured sweep (mix30: 2,457 rows at 8 bits, 5,735 at 4).
- Live remainder: the same sweep at the *block* side (T9.1 escape rows) and T11.5's scale fit.

### Ordering

T15.6 (14 min) -> T15.3 (population, 2 h) -> T15.1/T15.7 (30 min) -> nothing from T15.2/15.4/15.5/15.8
unless a new measurement reopens them.

## Tier 16: the five proposed paradigms, ranked by cost per ceiling

Written 2026-11-23, after T15.6 measured. Ranking rule: how many nats per hour of work, where every claim
below is bounded by a number already on file. "Ceiling" means the best case if the idea works perfectly.

| rank | paradigm | cost | ceiling | verdict |
|---|---|---|---|---|
| 1 | **warm-to-hard ternary annealing** (untested, and the only one of the five not already measured in some form) | 20 min build + 8 min GPU | the ternary gap is +0.019 (H8) to -0.09 (MI); annealing attacks the gap itself, not the optimiser | DO THIS FIRST |
| 2 | **LLM-guided evolutionary program search over multi-line policies** (= T15.3a/b already specified) | ~2 h build + 2 h GPU | T14.3's one searched scalar bought -0.088; a stateful policy can express hysteresis, flip budgets, rank-1 corrections | SECOND, harness reusable for 3 |
| 3 | **unrolled bilevel meta-optimization** (backprop validation loss through K QAT steps) | 1-2 days build; each candidate needs K-step unrolls, memory 4-6x | highest theoretical ceiling of the five, but it optimises ~20 params against ONE validation batch: overfit risk is the known failure mode (a synthetic target once scored 0.999 while the update was 61% wrong) | THIRD, only with a held-out meta-validation split |
| 4 | **matrix spectral / polar orthogonalisation** | 1 h build + 10 min GPU (Muon exists) | already rejected once: Muon -0.1877 nats but 23% slower steps, a tie per second. Spreading flips across singular vectors is a real idea but needs a flip-spread diagnostic first | FOURTH, diagnostic before arm |
| 5 | **rate-distortion / optimal transport thresholds** | 4-8 h build | low: three closed forms for the ternary scale and three for embedding damage all failed, and the diagonal Fisher bound ranks but does not price. An RD solver needs a distortion measure that predicts nats; ours does not | LAST |

### T16.1 Warm-to-hard annealing (rank 1)

`w_eff = (1 - alpha(t)) * clamp(w/gamma, -1, 1) + alpha(t) * code`, alpha ramp 0 -> 1 over the first
15-20% of steps. **~20 min build + 10 min GPU** for 6 arms x 5 seeds at 700 steps micro.

Respecified 2026-11-23 after reading the ceiling off the record: the *total* measured cost of hardening the
weights is **+0.019 nats (95% bound +0.064)** for ternary against fp32 at the small rung, so annealing can
recover at most that. A -0.05 gate would therefore have to come back null. Correct gates:

- **final held-out val at equal steps, <= -0.01 nats paired, 5 seeds** (paired sd of the diff is 0.014-0.020,
  so 5 seeds resolve ~0.01). Steps-to-target is the wrong primary read here because annealing changes the
  early trajectory by construction.
- Ceiling stated up front: **-0.019** is the whole prize; anything near it is a full recovery of the
  quantisation commitment cost, which would be the strongest result in this tier.
- Arms: ramp over 10% of steps, 20%, and a two-stage ramp that holds at 0.5 until mid-run; against hard
  ternary from step 0. Do not sweep the shape before a single anneal arm clears -0.01.

### T16.2 Fusing the combination's overhead: DONE, and the answer is compile

Measured, not planned: the overhead is +8.9% per step (not the 17% an arm-level average suggested), an
exp-free bump saves 0.55 ms of it, and `torch.compile(mode="reduce-overhead")` on the step takes 99.65 ->
**80.73 ms** (1.22x the same eager step), making the combined rule **1.58x** wall clock to the control's
target loss. Compile is for speed claims only; a compiled trajectory differs from eager by up to 2.3e-02 per
step, so any nats number stays eager.

### T16.3 Already dead among the proposed current strategies (do not rebuild)

- **MTP-2 auxiliary head**: measured and rejected, +2.0499 nats (sd 0.3074) at lambda 0.3, +0.6792 at 0.1,
  throughput 42.5k -> 27.8k. `ModelCfg.mtp` stays off.
- **Ternary hysteresis / Schmitt deadzone**: this is error feedback with a wider deadzone; error feedback
  measured +0.2979 (se 0.2266), a null. A deadzone can only remove flips error feedback was already free
  to make.
- **Live PySR meta-controller on lr / ste_boundary_a**: the lr axis has lost twice (lr2x +0.4098, lr_half
  -0.0524) and the boundary amplitude is already swept (0.5 beats 1.0). A controller would be modulating
  two knobs whose optima are flat or known; parked behind T15.1b.
- **Offline PySR + evolutionary loop**: that is T15.3, ranked 2 here.

## Tier 17: on-the-fly layer sharing (merge after specialization, then recover)

Proposal, stated so it can be tested: train every block unshared, then at 70% of the run tie the most
similar blocks (average their weights), and spend the last 30% of steps recovering. Claimed benefit:
same FLOPs, half the parameters, "the same brains", without committing to sharing from step 0.

Two thirds of that already has a measured answer here, and it rules out the cheap half:

| arm, tied from step 0 | params | byte saving | measured |
|---|---:|---:|---|
| `share_attn` (one qkv+proj for all 8 depths) | 22,299,648 (-24.8%) | 1.40 MiB | **-0.0732 nats, se 0.0873 = null** (micro/wt2, 5 paired seeds) |
| `share_mlp` (one FFN for all 8 depths) | 14,959,616 (-49.5%) | 2.80 MiB | **+0.3668, se 0.0757** |
| `loop4` (4 blocks applied twice) | 17,048,576 (-42.5%) | 2.40 MiB | **+0.0191** (TinyStories reference, 12.0M tokens, 1 seed) |
| `combo` (loop4 + `share_attn`) | 13,902,848 (-53.1%) | projected 5.81 MiB artifact | not measured |

So the attention tie is already free, and the whole remaining prize is the **MLP**: 0.3668 nats is what
tying MLPs costs from birth, and it is the only number a merge schedule could plausibly beat. The 4.8-5.5
MiB artifact the proposal targets is exactly the row that requires it; attention-only gives 6.05 MiB.

### T17.1 Merge-only evaluation: CLOSED, merging destroys the model (measured 2026-11-24)

Result (`bench/merge_eval.py`, `ck.pt-090000.pt`, 32 held-out batches, deployed ternary+int8
function): base 1.4914; every merge rule on both pairings lands between **+6.03 and +6.68 nats**
(stride rowmax +6.0314 is the best of eight). Two blocks at different depths compute different
functions and no per-tensor average recovers either. T17.2's 28-pair search is therefore closed
unbuilt: it would have sorted a table of broken models. Depth sharing must exist from step 0, as
`ModelCfg.depth` already does. Cost actually spent: 45 min build + 2 min GPU.

Original text kept for the record:


The merge is a pure function of weights, so it can be scored on the existing `ck.pt-094000.pt` with no
training and no cooldown:

1. For all 28 block pairs, build the merged block under three rules: (a) arithmetic mean then
   re-ternarise with a fresh per-row gamma; (b) keep the block whose gamma is larger; (c) choose each code
   by the larger `|w|` of the two.
2. Evaluate each candidate on 32 held-out batches (~131k tokens, ~3 s per eval) and record the delta
   against the unmerged checkpoint.
3. Also evaluate attention-only tying across all 8 blocks, for the row the proposal assumes is free.

Cost: **30-45 min to build `bench/merge_eval.py`** (load the checkpoint, build each merged state dict,
score it) plus **about 4 minutes of GPU** for 28 x 3 evals. Gate: the best pair's merge delta.
Interpretation: **under +0.02 nats the cooldown is unnecessary** and the merged model can be exported
immediately; between +0.02 and +0.05 it is a candidate that needs the short recovery in T17.4; at or above
+0.05 it cannot beat tying from birth (+0.0191, measured, for a bigger cut), and the schedule is closed.

### T17.2 The pairing criterion is the measured delta, not weight cosine

Independently trained blocks in different depths have weight cosines near zero, so "tie the most similar
pair" selects on noise. T17.1 produces the honest criterion for free: sort the 28 rows by measured loss
delta and pair greedily. This is strictly better than the proposed cosine phase and costs nothing extra.
If the 28 deltas are flat within se, the pairing question is moot and adjacent pairs are as good as any.

### T17.3 The only live prize is the MLP, and it should be priced as such

- Attention tie: measured null from step 0. Merging late has to beat free, which is possible but worth
  nothing on its own.
- MLP tie: +0.3668 from step 0. A merge that recovers most of that would be the first result in this repo
  that makes an FFN cheaper without paying quality. That is the experiment; it is also the unlikely one.
- Both together: the `combo` row, 5.81 MiB projected, still unmeasured at any rung.

### T17.4 Cooldown budget: 1,000-2,000 steps, not 30% of the run

30% of the reference run is 28,200 steps, **about 8 h** on this card, to save 1.4-2.8 MiB. That is two
thirds of a full retrain. If a cooldown is needed at all it should be 1,000-2,000 steps (~17-34 min) at
10-20% of peak LR, which is how the quantisation hardening recovers: a small jump, a short repair. Record
the loss immediately after the merge and the loss after the cooldown separately; the difference is the
number that decides whether the schedule is worth anything.

### T17.5 Implementation requirements (each has already cost a day somewhere in this repo)

- **Tie by identity.** The exporter dedupes by `p.data_ptr()` and writes `meta_alias`, so the merged block
  must be the same tensor read at both depths. A copy keeps both in the file and the saving disappears.
- **Reset, do not average, the Adam moments** of the merged block at merge time. Averaging `v` from two
  different blocks double-counts curvature; bias correction absorbs a reset.
- **Re-derive gamma per row** after averaging: the mean of two ternary rows is not ternary and has a
  different `mean|w|`. Reuse `trainer/q158.py::quantize_ternary`.
- **Score at the artifact level** (`bench/score.py`, 512 batches), never with a training loss from an
  unscheduled run; that mistake is already trap 44.
- `ModelCfg` needs a pairing mechanism: `share_mlp`/`share_attn` tie every block to block 0, so a pair
  list (`share_pairs=[(0,1),(2,3),...]`) is new code, not a flag.

### T17.6 Ordering and kills

1. T17.1 merge-only evaluation (4 min, no gate on training). **Kill the whole tier if the best pair delta
   is >= +0.05 and the best MLP pair is worse than the attention pair by more than 0.02** - that combination
   says merging specialized blocks is strictly worse than tying them from birth.
2. If a candidate exists: T17.4 cooldown at 2,000 steps on the existing checkpoint, scored with
   `bench/score.py`. Gate: recovers at least 80% of the merge delta and lands within 0.01 nats of the
   from-birth tie for the same parameter count.
3. Only then: `ModelCfg.share_pairs` and a shipping candidate. The from-scratch `combo` retrain stays the
   default route, because it is measured, it is smaller, and it needs no merge machinery.

## Definition of done for this plan

Tier 1 finished with a table of results in `docs/MEASURED.md`; T2.1 answered, because it currently
makes an existing number (the ternary gap) undefendable. Tiers 2 (rest), 3 and 7 are candidates, not
commitments, and each is launched only after its cost and gate are stated. Tier 7 is decided first,
because its answer either retires the single-epoch ceiling (T6.1) or confirms it. Tier 9 is priced and parked: it cannot shrink the
artifact, and its predicted effect is inside the screen's noise, so it runs only after the combo/loop4
retrain decision. Tier 10 is the compression tier: packing is closed by measurement (every lossless layout
is within 1.2% of the code entropy), so its items are retrains that remove numbers or make them cheap, and
T10.1's flag is built and waiting on a GPU run. Tier 11 turns those prices into the bytes-versus-nats
frontier: pick the smallest file whose measured total is within 0.005 nats of 1.5042, sort knobs by
nats/MB (RoPE before block sharing before any 3-bit embedding), and confirm a chosen combination with
one arm rather than one arm per knob. Tier 13 is the open-model route, and its first row is the only
cheap one: int4 on an existing 0.5-1B checkpoint is 2 h and is decided by task loss, not by nats alone.
Everything above 190M params is gated on T13.6 (a pipelined tensor-core GEMM) or on rent, and the
ceiling arithmetic in T13.0 is what says so. T13.7 is the endpoint that arithmetic allows: 147M params
on 3B tokens in 8 weeks of quota, gated on a 9-minute probe and on beating an equal-quota 60M control.
T13.9 and T13.10 are the two items that could make a 147M competitive on procedural benchmarks; both are
priced and neither is started. T13.8 is the checker bench that T13.9 and T13.3 both consume, costs no GPU,
and therefore goes first. Tier 17 is a 4-minute evaluation before it is a schedule: the merge is scored on the
existing checkpoint with no training, and only a merge that beats tying from birth buys the cooldown.

**T14.6 (measured, 2026-11-24): the nats surrogate over run metadata.** `bench/surrogate.py` holds all 45
recorded arms; leave-one-out MAE is 0.3987 for a zero predictor, 0.4257 for ridge, 0.0157 where the knob was
seen before (4 arms) and 0.4323 for a new knob. The control decides the reading: with a synthetic target
`0.30*log2(params/4.7)` the same ridge recovers it at 0.0077 against 0.1622 zero, so the method and the
features are adequate and the deltas are the thing with no law in them. Keep the tool for triage of nats-scale
arms; it is not a screen for the 0.05 gate and must not be used to retire one. Rung transfer is priced at
0.03 nats/octave from the two knobs measured at two rungs.

**T14.7 (measured, 2026-11-24): the prediction that does work is the run's own curve.** `bench/trajectory.py`
reads 87 full 700-step runs out of `logs/rule_*.json`. Paired delta predicted from the first K steps against
the same seed's control: MAE 0.0517 at K=100, **0.0320 at K=200**, 0.0187 at K=400; gate decisions kept 54/54
at K=100 and 53/54 at K=200. So a screening arm can be judged at 200 steps, 3.5x cheaper, inside one
config/schedule/corpus family. Not transferable to a new architecture or a resumed cosine, and the metadata
surrogate next to it (T14.6) shows what happens when the family assumption is violated.


**T15.6e (measured 2026-11-24): T15.6b PASSED at the reference rung.** 89.4 min, `logs/t15.6-ref-20261124-034246.log`:
adam 5.5381/620 steps | grad 5.4346/477 (-0.1035, se 0.0310) | boundary s=0.05 5.4358/470 (-0.1023, se 0.0316) |
**combo 5.3774/416 (-0.1607, se 0.0333, -32.9% steps)**, beating each single arm by -0.0572/-0.0584 (gate 0.05).
Additivity 78% (micro 93%). +9.8% per step, 1.36x eager wall clock to the control target. Both gradient-side arms
GREW with rung, unlike SwiGLU and depth sharing, which shrank. NEXT (must be asked for, not started): TinyStories
reference retrain with grad+boundary s=0.05 (~12 h local, ~3.1 h on 2xT4) scored at 512 batches against 1.5050.

### T14.8 The proposer is real, but only inside the measured box (MEASURED 2026-11-24)

`bench/advisor.py` fits an MLP ensemble on (setting, control early curve, diagnostics) -> endpoint and
scores it leave-one-SETTING-out: a never-run setting is predicted to **0.025 nats** (K=200, target sd
0.0822), 2x better than needed to rank a shortlist against the 0.05 gate. Its first proposal -- `grad`
with c=0 -- was then trained and LOST by 0.0955 nats, because c was measured flat at 0.1119/0.3/0.6/1.2
and the fit extrapolated one step past the edge.

Rule that follows: a proposal is an extrapolation until an arm is run, and the proposer's search grid
must be clipped to the convex hull of the measured settings. Follow-up (not started): fit the proposer
with a monotone/envelope penalty on axes whose measured span is flat, and re-test on held-out arms.

Follow-up measured the same night: the paired-delta proposer (setting only, target = run minus its
own invocation's adam control) scores LOO MAE **0.0501** on 78 rows / 16 settings against a delta sd
of 0.0677, and its top picks were a corner measured at +0.10 nats. So the setting surface does not
carry enough signal for six coarse features; what works is the curve-conditioned absolute predictor
(0.025) used as an early kill, and propose-then-train inside the measured box.

### T15.6f Kaggle v18 measured: the batch rule prices a push before it starts (MEASURED 2026-11-24)

The epoch-2 push ran 94,000 steps at global batch 16 (2 x T4, 8 per card) = 770M tokens. Final train
loss 1.5612; the fetched ck.pt exported to 8.80 MiB and scores **1.5973** at the 512-batch protocol
against the shipped 1.5050 (+0.092). The update count matched the 1-epoch local run, so each update
carried 2x the tokens: this is the measured equal-tokens batch penalty, not a second epoch. Cost:
6.13 GPU-h of the 19.4 h weekly quota on a result the batch table already priced.

Rules that follow:
- A Kaggle arm's update count is costed against the batch table BEFORE the push. A 2-epoch arm at
  quality parity is 188,000 steps at global batch 8 (about 12 h, more than the weekly remainder).
- The wall-clock framing stays valid: 47,000 steps at batch 16 wins at equal time (1.36x), it just
  cannot be compared at equal loss to a batch-8 run.
- Export from a fetched ck.pt: fresh TinyLM + `load_ckpt` + `save_compressed`. Applying `apply_qat`
  first breaks the ternary detection (Linears are wrapped, so `isinstance(m, nn.Linear)` fails) and
  writes fp16 blocks (48 MiB). Also: `kernels output` downloads every 2,000-step checkpoint; stop the
  fetch once `ck.pt` has landed.

Candidate pushes left, in value order (none starts unasked):
1. TinyStories reference retrain with grad+boundary s=0.05 at global batch 8 -- 2 pushes of ~6 h
   (188,000 steps total) or one 94,000-step single-epoch arm at batch 8 (6.1 h) scored against 1.5050;
   the transfer result (`logs/rule_ts_small.json`) justifies it.
2. ship-combo + rules (13,902,848 params, ~5.81 MiB projected) at global batch 8.
3. T13.7a 147M probe (~9 min quota) to sanity-check the T4 fit before any large arm.

### T14.9 The gymnasium observation vector: enrich the diag row, then re-measure the chooser (BUILT 2026-11-24, measurement pending)

The user's direction: "loss = information. Just expose more info to the NN, and improve training in
gymnasium." The measured precedent is that mechanism state carries signal where setting labels carry
none (diag-only LOO 0.0247 vs curve-only 0.0353 at K=100, T14.8's advisor). So the observation vector
grows from 6 scalars to 79 (at micro):

- per-QATLinear code stats: near-threshold fraction, zero fraction, gamma (16 linears at micro,
  32 at reference) -- the boundary mechanism is per-tensor and the old aggregate washed it out;
- per-group gradient/optimizer state for each block plus one "core" group (emb/pos/lnf):
  grad norm, ||m||, ||v||, and cos(g, m) -- the cheap proxy for the gradient noise scale that
  previously cost a 2x forward (`bench/gns.py`);
- token-loss distribution on diag steps only (one extra forward, ~1% amortised at diag_every 25):
  p90, top-decile share of total loss, fraction above 2x mean, mean loss in the first vs last
  quarter of positions. This is the "loss = information" feature set.

Code: `trainer/diag.py` (`_groups`, `_opt_stats`, `_tok_stats`, `sample(..., opt=, tok_loss=)`,
`feature_names(model)`), `bench/rule_screen.py` (per-token CE on diag steps), `bench/advisor.py`
(`diag_feats` derives names from the row, so legacy 6-key rows and enriched rows both fit but must
never mix in one matrix). 6 tests in `tests/test_diag.py`, 23 related tests pass, commit `a644358`.

Measurement that decides it (GPU, after the RHO-1 screen frees the card): re-collect the 18
`diag_gym` arms with enriched rows (~24 min), refit the advisor, compare diag-only LOO MAE against
the 0.0247 baseline. Gate: the enriched vector must reach clearly below 0.02, otherwise the
conclusion is that the remaining signal is not in the observable state and the chooser stays a
kill-oracle. PySR enters only after ridge-LOO names the 5-8 surviving features, and only against a
measured target (the update-rule precedent, R^2 0.9990 -> the grad+boundary combo).

### T14.10 The online supervisor harness: actions inside the run, staged action space (BUILT 2026-11-24, measurement pending)

The user's gymnasium loop: run on the big batch, save the state, feed the supervisor, let it tune
params online and keep learning. `bench/controller.py` is that loop's skeleton: a grad+boundary run
at the measured corner (c=0.1119, a=0.5, s=0.05) that every ctrl_every steps emits the enriched
state row (T14.9: per-linear flip, group grad/Adam norms, token-loss stats, held-out val probe,
step_frac, lr), hands it to a policy callable, applies the returned action to the LIVE optimizer
(`RuleAdamW.rule` rebuilt via `_make_grad`) and the LIVE boundary tuples (`QATLinear.boundary`),
and logs every (state, action) transition to JSON for offline supervisor training. Actions are
clipped to the measured box: c in [0, 1.2], a in [0, 1], s in [0.02, 0.5], lr_mult in [0.25, 4].

Trust gate measured before any controller runs: on the 96-row database the ensemble's own std
predicts its error (pearson 0.186), and gating on the lowest-std quartile cuts LOO MAE from
0.0136 to 0.0068 -- the low-uncertainty zone is real, so a controller may act only inside it.

Action-space staging (Google's suggestion, accepted because it matches the measured surface):
first (grad_c, boundary_a, boundary_s) only -- lr stays at the cosine, because the measured lr
response is weak (lr_half -0.0524, lr2x +0.4098) and the ensemble has never seen mid-range lr.
Before lr enters the action space, four ~60 s micro traces with smooth lr perturbation
(`lr08`, `lr12`, `lr_delay` policies are built) widen the trusted manifold; the advisor is then
refit with those rows before any policy may output lr_mult.

GPU queue after the RHO-1 screen frees the card, in order (none starts unasked):
1. Re-collect the 18 diag_gym arms with enriched rows, refit, compare LOO MAE to 0.0247 (~24 min).
2. Controller falsifier: corner vs ramp_c vs ramp_a, 3 seeds x 700 steps micro (~33 min). Gate:
   a time-varying knob must beat the constant corner by > 0.05 nats paired; a flat c surface
   predicts ramp_c fails, and if both ramps fail the closed-loop controller has no measured
   headroom and stays an offline kill-oracle.
3. lr trust traces: lr08/lr12/lr_delay x 1 seed (~4 min), then advisor refit.

### T14.10 results (measured)

- Items 1 and 2 done. Controller falsifier at micro: corner 5.2506, ramp_c 5.2084 (-0.0422,
  se 0.0046, under gate), ramp_a 5.1565 (-0.0942, se 0.0039). Time-varying amplitude won.
- Horizon test of that win: ramp_a at the SMALL rung (1335 steps, 3 paired seeds, 47 min)
  measured -0.0040 +- 0.0017 vs the corner (4.8238 vs 4.8198), i.e. 24x smaller and 12x under
  the 0.05 gate. Schedule SHAPE does not transfer; schedule VALUE does (grad/boundary effects
  grew with rung at wt2 reference). Closed: no controller is built on a micro-only effect.
- lr traces done (1 seed): lr08 5.2784, lr12 5.2586, lr_delay 5.2688 vs corner 5.2506, all
  inside +-0.03. lr stays out of the action space.

### T14.12 Recovering the update rule exactly (DONE, CPU only)

The dump behind the PySR fit (`data/ste_dump.npz`) stores pre-step moments, `step`, and the
measured `dw`. Replaying AdamW one step forward (moment update, bias correction at t = step+1,
decoupled wd) reproduces all 921,600 rows at **R2 1.000000** (`bench/ste_engines.py
--skip operon gplearn pykan pysindy`). So the optimiser step is a known rule, and every
symbolic form is a compression of it: PySR's 3-parameter form keeps 96.4% of the variance on
ternary rows and its b*g term is load-bearing (0.738 without). Engine comparison on the same
split: exact 1.000000 | jax refit of the PySR form + wd 0.9667 | pyoperon 0.1577 | gplearn
0.1576 | pysindy 0.1278 | pykan collapsed. feyn has no distribution here; AI-Feynman needs a
FORTRAN toolchain. The remaining symbolic-search target is therefore not discovery but a rule
that TRAINS better, judged by val on an arm with the replay as the exact reference.

### T14.11 The three-page factorisation (PARKED, priors measured)

The user's "zip alike compression with 3 pages": separate vocabularies for input, mid (the NN's
working representation) and output. The measured relatives: the tied embedding is 66% of the
artifact; a rank-96 factorised embedding lost +0.614 nats; the additive codebook embedding was
dead (trained embedding has no cluster structure); 4-bit embedding codes cost coherence. The
three-page form is the same factorisation family with a mid page of its own size, so any version
must first beat the measured fact that the trained embedding does not compress without quality
loss. Parked unless the artifact-bytes axis reopens with a retrain budget.

### T18.1-T18.3 Math round on the two suggested laws (MEASURED, CPU only)

Suggestion 1 was "fit (eta*, c*) = f(N_params, d_model, T) with PySR to eliminate retuning", and
suggestion 2 was "fit a layer-depth threshold law s(l)".

T18.1 `bench/depth_law.py`: the boundary multiplier's per-layer variance
`V_l(s) = mean((2g-1)^2)`, with `g = exp(-((|w|/gamma - 0.5)/s)^2)`, spans only 1.03x across all 34
weight matrices of `ck.pt-090000.pt` at s = 0.25 (0.659-0.704). Equalising it returns a_l in
0.496-0.497. Verdict: a depth-dependent width or amplitude has no layer signal to correct; the idea
is closed by derivation. Band mass varies more (1.454x) but the width reaching a fixed mass moves by
at most one grid step.

T18.2 flip-rate law on `logs/diag_gym.json`: `flip = 0.3555 * near^0.826 * (1-tau)^0.671`,
in-sample MAE 0.02095, corr 0.727, leave-one-run-out 0.02411, permuted control corr 0.006. Sublinear
in band mass, front-loaded in time -- the measured shape of the ramp_a win.

T18.3 `bench/rule_math.py`: with `x = g/sqrt(v)`, `a = m/sqrt(v)`, the searched rule is
`u = (a + c x)/sqrt(1 + (x/b)^2)` and `v` cancels. `r(0) = 1`, `r(inf) = c b = 0.4702`,
`x* = 2 a c b^2/(a^2 - c^2 b^2) = 5.0723`, peak `r = 1.105` at `x = 1.98`. The rule is Adam with a
soft trust region on coordinates above ~5x their RMS gradient. Verdict on suggestion 1: the form
contains no N, d or T and v cancels, so there is no closed-form scale-transfer law to fit; only a
gain per rung can be measured.

Still open from these two: the gain of the searched rule at rungs above micro (2 arms x 3 seeds at
wt2 small is running), and a rung-dependence fit for the boundary/gradient gains, which has three
points today (micro -0.0923, wt2 reference -0.1035, TinyStories small -0.0425) and is therefore not
identifiable.

### T18.4 The rule's approximation, and where its constant comes from (MEASURED)

`bench/rule_math.py` shows the searched form is Adam plus a bounded gradient-direction term. Dropping
the `(g/b)^2` denominator (a 1.2% rescale at the median `x = g/sqrt(v)`) gives `aug`:
`u = (m + c g)/sqrt(v)`. Micro/wt2 700 steps, 3 paired seeds: adam 5.4108 (635 steps to target) |
grad 5.3279 (-0.0829, se 0.0084) 522 | aug 5.3257 (-0.0851, se 0.0123) 522. Tie, so the fitted `b`
is unnecessary.

The constant `c` is NOT fitted to training performance: `data/ste_dump.npz` was recorded from an
AdamW run (replay residual 5.78e-05 for Adam, 6.99e-02 for the grad form), so a least-squares fit of
`c` on it returns zero. PySR was reparameterising Adam's own update at R2 0.9990 and the deviation
from Adam is what trains better. Consequence: `c` is a val-measurable knob, not a derivable one, and
the rung table (micro -0.0829, wt2 small -0.0896, wt2 reference -0.1035) is the honest statement of
its effect.

## Tier 19: publication path (recorded 2026-11-25, NOT started)

Status of the write-up: `docs/PAPER.md` (357 lines) holds the abstract, rung table, protocol
statement, update-distillation section, rule table, controls, boundary sweep, composition, reference
table, log-domain Adam, depth sharing, limitations and reproduction commands. What it does NOT hold is
a benchmark axis, and that is the one gap a reviewer will not forgive: every quality number in the
paper is nats on two small corpora.

Claim ledger and the citation that must accompany each claim, so no reviewer can read it as a novelty
claim: no repetition penalty across 1-3 passes is Muennighoff et al. 2023 (data-constrained scaling);
ternary QAT is Wang et al. 2023 (BitNet) and the b1.58 form; depth sharing is ALBERT (Lan et al. 2020)
and Universal Transformers (Dehghani et al. 2018); the artifact ladder re-uses the packing argument
from GPTQ/AWQ-style work; the searched update rule is ours in the sense that the round trip is ours
(trace -> dump -> PySR -> identity -> approximation -> three-rung transfer), not in the sense that
Adam-plus-a-normalised-gradient-term is an unknown family.

What this paper is, stated so it cannot be oversold: a measurement-first protocol for edge ternary
training, whose contributions are the closed forms that DELETE hyperparameters (depth invariance of
the boundary bump, s(l) impossible), the derived update rule with its measured plateau, and a ledger
of about 25 ideas priced to zero with protocol and numbers. It is a workshop paper at that scope. A
main-conference version needs P19.2 and a second corpus family at scale.

### P19.1 Benchmark axis on the shipped artifact (1 day, no GPU training)

`lm_eval` against `model_ref_codes.npz` through `trainer/export.py::load_compressed`, on tasks that a
29.6M English model can answer above chance (lambada_openai is the only one likely to be non-zero;
report it next to the floor, not alone). Gate: the harness must reproduce the shipped 1.5050 nats
inside its own tokenisation before any task score is quoted, else the artifact and the harness are
measuring different models. Record the harness version and task list in the paper's protocol section.
Also score the q4 artifact, since the 4-bit coherence cost (distinct-3 0.979 -> 0.879) is a claim in
the paper that currently rests on one metric.

### P19.2 The rule at TinyStories reference scale (3 seeds, ~3.1 h of Kaggle quota)

Same three arms as T15.6e (adam / grad / combo) at the reference rung on the full TinyStories shards,
scored at 512 batches against 1.5050. This is the number a reviewer asks for after the wt2 table: does
a -0.09..-0.10 nat wt2 effect survive on a 387M-token corpus, and does it still cost +9.8% per step.
Gate: grad and combo each beat adam paired by more than 0.02 nats. Uses 3.1 of the ~25 h quota left;
the artifact question (T6.1) is separate and is NOT answered by this run.

### P19.3 Assemble the submission (1-2 days, no GPU)

Move `docs/PAPER.md` into submission shape: abstract of 150 words that leads with the protocol and the
derived rule, a table of every falsified idea with its gate and its measured delta, the honest
limitations section already written (single GPU model family, 4 GB card, nats-only quality axis,
single corpus family for most arms), and the reproduction commands as an appendix. Add the same-arm
repeatability caveat (0.008 nats) next to the c-plateau table, because the gap between c=0.1119 and
c=0.25 is that size.

### P19.4 What is deliberately NOT in the paper

The 1B/Kaggle ceiling arithmetic belongs in a footnote, not a section. The AQE codebook, additive
embedding, near-duplicate removal, near-OOM subprocess rule and the other tooling traps belong in the
reproducibility appendix only. Any claim whose only support is a single seed stays out.

## Tier 20: the 25-problem closed-form map, triaged against what is already measured

Received 2026-11-25 as a list of 25 "closed-form" problems. Triage rule for this tier, same as every
other: an item is only worth GPU time if it names the measurement that would FALSIFY it, and it is not
re-run if the repo already answered it. Status codes: ANSWERED (result exists, cite it), PRICED (cost
and gate written, not started), BLOCKED (missing data or hardware), OUT (no payoff on this box).

### Group A: optimizer and threshold mechanics

| # | verdict | what already exists |
|---|---|---|
| A1 uP law for (lr, c, s) | BLOCKED | 3 rungs measured, not 4+. `bench/scaling.py` shows a ladder fit that saw only 2.15M tokens does not transfer (loop4 predicted +0.0649 vs +0.0191 measured), and cr responds weakly (lr 0.8x/1.2x/delay all inside +-0.03). c is not derivable (dump is Adam, c* = 0 by LS) and its val optimum is a plateau 0.06-0.25. A law here would be a fit to 3 points. Needs two more rungs before it can be fitted at all. |
| A2 optimal STE kernel shape | PRICED, partially ANSWERED | boundary sweep exists: s=0.05 best (-0.0984, se 0.0108), plateau below, gauss vs tri measured. Asymmetric/kurtosis tails and a center-repulsion term (A4) are the untested part: one arm per shape, micro/wt2 700 steps 3 seeds, ~11 min per four shapes. Gate: any shape beating s=0.05 by >0.02 paired. |
| A3 c* = f(beta1, beta2, p(0.5)) | PRICED, ~30 min GPU | falsifiable and cheap: sweep beta1 in {0.7, 0.9, 0.99} x c in {0.06, 0.1119, 0.25} at micro, 3 seeds, 66 s per arm-seed = 27 min. A relation exists iff argmin c moves monotonically with (1-beta1). Note the prior: c's val curve is flat 0.06-0.25, so the argmin may not be resolvable. |
| A4 sub-threshold dead-zone escape | merged into A2 | same mechanism (a backward curve that repels mass sitting exactly on a threshold); zero fraction is 34.2% and the bump `exp(-((r-0.5)/s)^2)` already acts there. |
| A5 crystallization / early-freeze law | PRICED, 1 h build + 1 arm | needs per-step code snapshots (only 2 checkpoints exist today), flip law is already fitted: flip = 0.3555 near^0.826 (1-tau)^0.671. Payoff is real if crystallized blocks can skip backward: measure code-change rate per block over steps 0-3000, freeze blocks above 99% retention, compare wall clock and val. Gate: >=10% step time saved at <=0.02 nats. |
| A6 asymmetric ternary {-g-, 0, +g+} | PRICED, 1 h build | earlier learned per-channel gamma gained nothing (MRE 44.8 vs 44.4) but that was symmetric and post-hoc. Asymmetric is +2 floats per row, testable at micro, gate >0.02 nats. Low prior. |

### Group B: representation, compression, information

| # | verdict | what already exists |
|---|---|---|
| B7 optimal layer-wise bit width | ANSWERED | diagonal Fisher RANKS arms but cannot PRICE them (predicted/measured ratio drifts 9.8 -> 0.33 across masks), and the Lagrange allocation from measured curves already puts shipping at the corner: blocks 8->2 bits cost 0.00051 nats/MB against embedding 8->4 at 0.00572. Nothing to improve until blocks stop being ~free to compress. |
| B8 V* tokenizer law at fixed bytes | PRICED, ~90 min | 16k measured: -0.6% tokens for -26% throughput. A V sweep 1024/2048/4096/8192 at constant artifact bytes needs depth/width reallocation per V, so it is 4 small-rung arms x 3 seeds at 7.4 min = 90 min. Gate >0.02 nats or >5% BPB/MB. |
| B9 rate-distortion sparsity, >70% zeros | PRICED, 1 h build + 2 arms | the byte argument is measured: zlib 0.2004 B/param vs 2-bit 0.2004... see `bench/pack_price.py`: best lossless layout is within 1.2% of the code entropy, base-243 0.1988. So sparsity only pays through entropy coding, and it must beat 0.1988 B/param to ship. Gate: measured artifact bytes at <=0.005 nats added. |
| B10 ternary superposition capacity | PRICED, research only | Anthropic toy-model replication in {-1,0,+1}: d 32..256, M 64..2048, minutes per point on the 1650S. No artifact payoff; paper material for the capacity section. |
| B11 flatness vs cos(u,g) | PRICED, ~30 min | aug raises cos(u,g) 0.0369 -> 0.2733 and gains -0.09 nats; Hutchinson Hessian trace on ck.pt plus the same metric for AdamW vs aug vs boundary is cheap. Gate: trace difference larger than seed spread, otherwise the flatness story stays a hypothesis. |
| B12 2-bit KV / eviction law | OUT | KV cache gives no speedup here (launch-overhead bound: T=1 9.37 ms vs T=256 9.14 ms) and at ctx 512 the cache is ~4 KB/token, far from the 4 GB wall. Payoff exists only for 7B+ models, which do not fit this box. |
| B13 speculative acceptance law | BLOCKED locally, PRICED on Kaggle | decode is launch-bound at 9.4 ms/step, so a drafter cannot show a speedup on the 1650S. On a T4 with a 1.5B target the acceptance law is measurable, but it needs a multi-GB model download (ask first). |

### Group C: attention, depth, reasoning

| # | verdict | what already exists |
|---|---|---|
| C14 attention sink / rank-collapse boundary | PRICED, 2 stages | stage 1 is CPU: singular-value spectrum of the 8-layer checkpoint per depth, plus qk_norm and loop4 checkpoints if any exist. Stage 2 (loops 2..16) is BLOCKED on long arms. qk_norm already measured: +0.104 base, +0.311 at 2x lr. |
| C15 H-hop compositional depth law | PRICED, 2 h build + arms | needs a synthetic chain generator, then micro (5M) sweeps of (L, d, K). No artifact payoff, but it is the only item on the list that would size a reasoning model before paying for it. |
| C16 continuous latent loops vs think tokens | merged with T13.10 | already in the plan as T13.10 (latent recurrence with an equal-compute control). The equal-FLOPs control is the whole difficulty and is specified there. |
| C17 grokking / phase-transition trigger | PRICED, ~1 h | 1-5M ternary models on modular arithmetic and parity, minutes per run; Fourier norm of the embedding is the candidate indicator. Cheap, publishable, zero artifact payoff. |
| C18 exact ICL mesa-algorithm | PRICED, ~2 h | in-context linear/polynomial regression prompts, probe layer activations. No artifact payoff; belongs to the same paper as C17. |
| C19 multi-epoch repetition decay law | ANSWERED for 1-3 passes | measured: 2 passes -0.2964 nats vs 1 on the same 12.0M tokens, 3 passes 2.0128, and 24M fresh ties 12M twice (2.1252) => compute law, no repetition penalty. Passes 4-8 are untested: one point is ~45 min, and the existing law predicts no penalty, so the arm is only worth it if an epoch-4 artifact is planned. |
| C20 confidence-gated early exit | PRICED, ~1 h | per-block top-1 agreement on ck.pt is CPU/GPU cheap, and the payoff is real because this box is launch-bound: skipping 4 of 8 blocks could save more than the 1.15x torch.compile did. Gate: >=1.2x decode speed at <=0.005 nats. |

### Group D: scaling, fine-tuning, edge systems

| # | verdict | what already exists |
|---|---|---|
| D21 aug for LoRA/QLoRA on 0.5-1.5B | PRICED, needs a download | multi-GB checkpoint download, so it needs an explicit ask. Payoff is the highest on the list for outsiders: a one-line optimizer swap. Gate: >=0.02 task-metric at 3 seeds. |
| D22 layer-by-layer 1.58-bit PTQ of an fp16 model | PRICED, needs a download | this is NOT the closed question. What is closed is post-hoc quantisation of our own ternary-trained masters (7.05 bare, repair best 2.2853). PTQ of a genuinely fp16 pretrained 0.5-1.5B model is open and is the BitNet-PTQ question. |
| D24 GRPO stability in ternary weights | merged with T13.3/T13.4 | already in the plan; the ternary-specific part (discrete jumps vs KL penalty) is a new sweep to price when T13.3 starts. |
| D25 cross-lingual byte allocation (en/ru/code) | BLOCKED on data | needs a Russian plus code corpus with the same pipeline; not in the repo. The English-only decision is already recorded, so this is a scope change, not an experiment. |

### What to run first from this tier, if it is commissioned

C20 (early exit, 1 h, real speed payoff, no training), then A3 (c* vs beta1, 27 min, the only genuinely
derivable-looking constant left), thenA2 (curve shapes, about 45 min for four shapes), then B9 (sparsity byte gate, which
needs a build). Everything else on the list is either answered, blocked, or a research branch with no
artifact payoff.

Note on the list as a whole: eleven of the twenty-five are already answered or blocked by a measured
result (A1, A4/A2 partially, B7, B12, B13 locally, C16, C19, D24, D25, and the "gap to fp16" premise
in A2, which is 0.0096 nats not 0.04-0.07), because the repo has spent the last weeks measuring exactly
these axes. The genuinely open and cheap ones are the six marked PRICED with a cost under two hours:
A3, A5, C20, B11, C17, B8.

## Tier 21: open problems worth attacking (recorded 2026-11-25, ordered, first one greenlit)

Unlike Tier 20, these are problems this repo has an advantage on: small models, a large measured
ledger, and per-tensor dumps nobody publishes. Each states the measurement that would falsify it.
Every item below is priced. P21.5 has the user's download approval.

### P21.1 The ternary threshold is a quantisation problem, and nobody derived it (CPU, then 1 arm)

BitNet fixes the decision boundary at `t = 0.5*gamma` for every row. That is optimal only if `w/gamma`
is symmetric and continuous, and it is not: rows are 34.2% exact zeros with heavy tails. Minimising
`E[(w - Q_t(w))^2]` over a zero-inflated symmetric mixture gives a `t*` that moves with the zero
fraction and the kurtosis. Cost is one scalar per row, or a correction absorbed into `gamma` for free.
Build: derivation plus a row-level damage measurement in `bench/mathlab.py` on the shipped codes (no
GPU). Gate: the predicted `t*` must sit within 2% of the measured damage optimum; then one micro arm
(3 seeds, ~4 min) decides whether val follows. Falsifier: damage optimum at 0.5 across every tensor.
Payoff if true: several of the 45,568 rows re-tuned for free, a fix to a widely used method, and a
closed form in the paper.

### P21.2 Is the reward of `aug` about ternary, or about stale second moments (30 min GPU)

`aug = (m + c g)/sqrt(v)` beats Adam by 0.075-0.10 nats at three rungs. Unknown: does it help in fp16
too. If yes, the mechanism is that `v` lags the current gradient and the result stops being a
quantisation finding; if no, the mechanism is the discrete jump and per-tensor flip rate should predict
the gain. Build: none (`RuleAdamW` is already precision-agnostic), one flag to run without QAT. Cost:
2 precisions x 3 seeds at micro, about 30 min. Falsifier: `aug` null on fp16 (then ternary-specific),
or a null on both (then the wt2 result does not replicate).

### P21.3 Flip-rate-driven bit allocation, replacing the Hessian that cannot price (CPU, ~1 h)

Static diagonal Fisher ranks arms but its predicted/measured ratio drifts 9.8 -> 0.33, so it cannot set
bits. A dynamic per-tensor signal already exists on disk: `logs/diag_gym.json` (8,064 rows, flip per
layer). Recompute the per-tensor damage table from `bench/symbolic.py`'s build stage and correlate.
Gate: `|corr| >= 0.6` across the 34 matrices; below that the idea is dead and says so. Payoff if true:
allocation from one 200-step run instead of 45k Hessian passes.

### P21.4 Does ternary flatten minima at equal loss (40 min GPU)

The folklore claim "quantisation regularises" is rarely measured at controlled loss. Train micro in
ternary and in fp16 to the SAME val loss on the same data, then compare Hutchinson Hessian traces. If
ternary is flatter at equal loss it explains two measured puzzles: depth sharing costing only +0.019
nats, and the 4-bit embedding costing coherence (distinct-3 0.979 -> 0.879) while costing almost no
nats. Falsifier: equal traces, or ternary sharper.

### P21.5 Ternary PTQ of a real fp16 model, with a one-line polish (needs download: APPROVED)

What is closed is post-hoc conversion of OUR OWN ternary-trained masters (7.05 bare, best repair
2.2853). PTQ of a genuinely fp16 checkpoint is open. Stages: (a) Hessian-weighted per-row rounding
with the row `gamma`; (b) hold codes, polish only the 45,568 row scales with `aug` on ~1M tokens (this
keeps VRAM at two rows of AdamW state instead of 6 GB of master+moments, which is why the polish is
the gamma-only variant); (c) compare against a from-scratch ternary model of equal params and tokens.
Model: `EleutherAI/pythia-160m` (360 MB, downloaded 2026-11-25 to `data/hf/pythia-160m`, 33 s), then
`pythia-410m` as the second point if the pipeline works. Build: GPTNeoX forward + safetensors loader +
tokenizer wrapper (`safetensors` 0.8.0 and `tokenizers` 0.15.2 are already installed, no new deps), and
WikiText-2 PPL as the baseline metric. Gate: the fp16 baseline must reproduce published PPL within 1%
before any quantised number is quoted. Falsifier: gap stays above 0.5 nats after the polish.

### P21.6 Loop placement for depth sharing (30 min GPU)

Only uniform sharing has been measured (4 unique blocks applied twice: +0.0191 nats, -42.5% params,
-11% step). Which depths to share is untested: 3 placements (shared early, shared late, shared middle)
x 3 seeds at the small rung. Falsifier: all placements inside noise, in which case the shipped uniform
choice stands and the knob is closed.

### P21.7 Does ternary change the gradient noise scale (20 min CPU/GPU)

`bench/gns.py` already measures `B_noise`; it moves 2.3 -> 44.5 inside one run. Compare ternary against
fp16 at equal loss. Either it explains why batch 8 is the measured optimum, or it kills a story that
gets repeated. Cheap; run it with P21.2, same sessions.

## Closed -- do not retry, with the number that closed it

| idea | closed by |
|---|---|
| entropy coding / lossless packing of ternary codes | best layout base-243 at 0.1988 B/param against 2-bit 0.2004 and a code entropy bound of 0.1981: at most 0.7% of the block bytes, about 40 KB of a 7.45 MiB file |
| 2-bit or ternary KV cache at ctx 512 | the cache is 2*8*64*4 B = 4 KB per token, so 2 MB of a 2.08 GB allocator (0.1%), and decode here is launch-bound (T=1 9.37 ms vs T=256 9.14 ms), so there is no time to save either. The payoff only exists at 7B and 32k context, which do not fit this card |
| any lr/law fit from the current ladder | 3 rungs. The ladder fit already failed to transfer (loop4 predicted +0.0649 against +0.0191 measured) and lr response measured inside +-0.03 (0.8x, 1.2x, delayed). A law fitted to three points through a non-transferring fit is a number with no content. Needs a 4th rung first |
| MoE at fixed params | 3.6-12x cost per active FLOP measured (4 experts top-1 2,847 tok/s; top-2 839 tok/s at 4,045 MiB, at the card limit), the file bytes track TOTAL params at about 2.5 bits/param, and the grouped-GEMM kernel it needs is weeks of work |
| ARM/NEON hand kernels | the pipelining discipline transfers, the code does not, and there is no ARM device here to verify against. Writing kernels blind repeats the `export.py` mistake (shipped for weeks tested only against a stub) |
| tokenizer vocabulary sweeps | 16k measured: -0.6% tokens for -26% throughput on TinyStories |
| near-duplicate removal | under 0.03% of documents remain after exact dedup, with the detector self-tested at J=0.925 on a 5%-edited copy |

## The data gap, stated once

Every closed-form idea above is limited by the same three holes: no fourth rung (so nothing about
scaling is identifiable), no benchmark axis (so "IQ" is nats on two small corpora), and mostly one
corpus family per knob. More data, not more algebra, is what unlocks the next tier of laws. The
cheapest of the three is the benchmark axis (P19.1, one day, no training).

### P21.1-P21.2 results (MEASURED, do not retry)

P21.1 CLOSED NULL. `bench/thresh_law.py`: with the per-row scale re-fitted in closed form, the
MSE-optimal ternary dead zone is `t* = 0.897 +- 0.058` (corr with the row's zero fraction +0.902), and
it beats `t = 0.5` by 18.2% reconstruction MSE. On val it is a null: t=0.5 5.4142 | t=0.75 5.4123 |
t=0.9 5.4151 (`logs/rule_thresh.json`, micro/wt2, 700 steps, 3 seeds). Second MSE-optimal that failed to
move val, after the closed-form `gamma*`. No further row-statistic dead-zone fits.

P21.2 ANSWERED: NOT a quantisation effect. `aug` in plain fp32 beats Adam by -0.0891 (se 0.0148) with no
ternary weights and no int8 acts (`logs/rule_fp32.json`), the same size as the ternary result. The
mechanism is stale second moments, so the claim is a general optimizer one and fp16 is the replication
that matters.

### The 200-step protocol (user's framing, now named)

Every arm in this repo can be judged from 200 steps: train 200, take the tail-mean of the loss curve,
and the paired delta against a control predicts the 700-step delta to 0.032 nats (measured across 87
runs; `bench/trajectory.py`), which is the size of the gates used here. A lab with one card can
reproduce the whole method with 200-step dumps: fit the update rule on a dump, price a candidate on an
early curve, and only pay for the horizon that survives. That is a protocol contribution in its own
right and it needs to be stated as one in the paper (P19.3).

### P21.5 results: post-hoc ternary of a real fp16 checkpoint (MEASURED, do not retry)

Harness: `bench/hfmodel.py` (dependency-light GPT-NeoX, validated against
`GPTNeoXForCausalLM` at 3.683138 vs 3.683132 nats/token), `bench/pythia_ppl.py` (full
WikiText-2 test, 286,720 tokens, 62 s/arm), `bench/pythia_damage.py` (per-module and
per-layer attribution), `bench/pythia_obs.py` (best-possible-solver bound).

Ladder, Pythia-160M: fp32 26.759 | int8 per-row 26.906 | int4 91.139 | ternary absmean
142,036.8 | ternary-ls 322,919.3 | ternary-gain 34,145.9 | ternary-g134 35,525.5 |
l0 int8 23,501.9 | l0-l1 int8 22,285.5 | l0-l2 int8 9,846.7.

Attribution (16,384-token slice, fp32 slice base 26.657): attn.dense 46.19 | qkv 2,976.8 |
dense_h_to_4h 540.9 | dense_4h_to_h 6,538.5. Layer 0 alone 690.1; every later layer alone
1.3-3.1x. Cumulative is super-multiplicative up to 673,383.

Solver bound: OBS greedy error feedback on the exact calibration Hessian gains 1.04-1.16x
output error on layer 0's three largest modules -> PPL ceiling ~1.3x against a 5,300x
collapse. Output error is flat across modules (0.4788-0.5647) while damage spans 1.7x-245x,
so weight rounding cannot rank damage; role + depth position do.

CLOSED: post-hoc ternary of a real fp16 model, by any solver (OBS/GPTQ, MSE-optimal scale,
gamma polish). Fifth instance of "MSE-optimal scale is worse on loss". The only remaining
routes are (a) QAT conversion during training, priced at 4 h (`bench/pythia_qat.py`, dry run
14.6 s/step on this card because fp32 masters + Adam state + per-step ternary copies thrash
the 4 GB card), or (b) keep 8 bits, which costs 0.55% PPL. Route (b) is the one to default.
