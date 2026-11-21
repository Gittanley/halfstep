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

## Definition of done for this plan

Tier 1 finished with a table of results in `docs/MEASURED.md`; T2.1 answered, because it currently
makes an existing number (the ternary gap) undefendable. Tiers 2 (rest) and 3 are candidates, not
commitments, and each is launched only after its cost and gate are stated.
