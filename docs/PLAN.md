# The plan: one file, ordered by what it costs to start

This replaces the three earlier plan files as the working order. Those files stay in place as
decision records and are not to be edited again:

- `docs/superpowers/plans/2026-11-19-bitnet-integer-training.md` -- the integer-training decision record.
- `docs/superpowers/plans/2026-11-19-tinystories-edge-training.md` -- the original implementation plan.
- `docs/superpowers/plans/2026-11-20-post-ladder-experiments.md` -- tiers T1-T21 and P19, with the
  measured result of every arm that ran.

Closed work lives in `docs/GRAVEYARD.md`. Nothing in this file is repeated from there; if an idea
is not here, the graveyard says why it is dead.

## How the tiers are ordered

The ordering rule is the one that actually bites on this box: a GPU arm costs an hour before it
returns anything, and a CPU derivation costs minutes. So:

| tier | what it costs to start | when to spend it |
|---|---|---|
| T0 | no GPU, under an hour of CPU | today, in any gap |
| T1 | under 20 min of GPU | while the card is free |
| T2 | 30-90 min of GPU | one per session, after T0/T1 are empty |
| T3 | 2-3 h of GPU or quota | only when the item changes what ships |
| T4 | 6 h+ local, or weeks of quota | needs an explicit decision, and a written gate first |
| T5 | speculative, blocked, or low value | do not start |

Rules that apply to every tier (from `AGENTS.md`, repeated here because they were each learned by
losing a run):

1. Quote the cost in minutes before launching. Dry-run 20 steps of anything new.
2. Check the expected effect size against the gate of the rung before launching. A sweep that must
   come back null is not measurement, and a knob measured below its gate twice is done.
3. One GPU job at a time. `python -m tools.jobs doctor` before paying; it now runs `tools/bench_lint.py`.
4. Never start a run the user did not ask for.
5. Verify a metric can see a known positive before believing its null.
6. Every claim carries its protocol (`--batches 512` for nats; the rung and seed count for deltas).

---

## T0 -- no GPU, cheap, do first

### T0.1 Finish the docs spine
`docs/GRAVEYARD.md` and this file exist; link both from `docs/INDEX.md` and `README.md`, regenerate
`python -m tools.skeleton`, confirm ASCII-only, commit. Cost: 15 min.
Gate: `tools/bench_lint.py` clean, 0 non-ASCII characters in either new file.

### T0.2 Assemble the paper (P19.3)
`docs/PAPER.md` already has 357 lines: abstract, rung table, the 512-batch protocol statement, update
distillation, the rule table, controls, boundary width, composition, reference table, log-domain Adam,
depth sharing, limitations, reproduction commands, artifact table. Work left is submission shape, not
new results. Cost: 1-2 days of CPU. Gate: every number in it appears in `docs/MEASURED.md` with the
same protocol, and no claim appears that has no measured line.

### T0.3 The checker bench (T13.8)
`bench/checker.py`: given a proposed claim, find the measurement that would refute it and price it.
Pure CPU, no GPU, no new dependency. Cost: ~1 day. Gate: it flags the three historical wrong claims
(the 18.63 T-ops/s mixed-unit sum, the "20-40% from batch tuning" projection, and the transfer of the
ladder alpha) from their own text alone.

### T0.4 Flip-rate bit allocation vs Fisher (P21.3)
CPU only: recompute the per-matrix damage table from the `build` stage of `bench/symbolic.py` (the
1.6-2.0x gamma multipliers were printed once and never saved), then correlate damage with the flip
rate from `logs/diag_gym.json`. Cost: ~1 h. Gate: `|corr| >= 0.6` across 34 matrices, otherwise the
flip rate is not a bit allocator and the entry closes.

### T0.5 Derive before you run (standing)
Whenever a T1-T3 item is proposed, first write the closed form or the falsifier. Three of the last
five "obvious" levers (repetition penalty, depth-dependent boundary width, embedding damage) were
killed on CPU in under an hour. Cost: minutes. Every time.

---

## T1 -- under 20 min of GPU

### T1.1 Fit the deployed scales (T11.5, the cheap half)
Build the script (1 h CPU): hold codes fixed, fit the 45,568 block gammas and the 8,192 embedding row
steps with 200 Adam steps on `data/shards_full`, score valid only. Then 15 min of GPU.
Gate: paired delta `<= -0.0010` nats on the 512-batch protocol. Expected slack is `<= 0.005` nats total,
so this is the last cheap artifact win that exists.

### T1.2 Ternary vs fp16 gradient noise scale (P21.7)
20 min: run `bench/gns.py` on the int path and the fp32 path at the same rung. Answers whether the
ternary loss surface is measurably noisier, which decides whether batch 8 is optimal *because of*
quantisation. Gate: report `B_noise` for both with the seed count; a difference inside the estimator
spread is a null.

### T1.3 147M probe (T13.7a)
9 min of Kaggle quota: one short arm at d=1024, 11 layers, ffn 4096, 16 heads, vocab 8192 to confirm
the endpoint trains at all at 147,372,032 params within 16 GB. Gate: it runs 50 steps without OOM and
the step time is within 15% of the projection.

### T1.4 One-step curvature check on the current artifact
40 min is the priced cost (P21.4); the cheap half is one Hutchinson trace per tensor on the shipped
codes: does the ternary artifact sit in a flat minimum, and by how much versus fp32 masters? Gate: a
relative trace difference outside the estimator spread, reported with its own standard error.

---

## T2 -- 30-90 min of GPU

### T2.1 GQA at the reference rung (t12.6-gqa), 49 min
Three seeds, n_kv=2 vs 8, already known to save 12.5% params and 75 MiB for +1.5% step time. Gate:
paired `<= +0.02` nats, i.e. it must not cost quality, because the point is bytes.

### T2.2 Variance term F1 (T8.1), 53.5 min
The only falsifier that can RAISE the projected ceiling: does the `S*N*(Dref/D)` ridge term exist?
Three seeds, paired. Gate: the term is kept only if it predicts the loop4 miss better than the
2-term law does (predicted +0.0649 against measured +0.0191).

### T2.3 Memorisation A/B (T8.5), 61 min
Only worth running if a 2-epoch artifact is ever planned: at 64 samples, does a 3-pass model's
overlap with training text beat a 1-pass model beyond the binomial standard error? Gate as written.

### T2.4 Vocabulary 4096 (T10.3), 1 h build + 1 arm
The only untested tokenizer direction: it hands back ~4M embedding params at some token cost. Gate:
bytes `-1 MiB` and nats `<= +0.01`, otherwise 8192 stands.

### T2.5 RoPE, one arm (T10.4)
Buys context, not quality. Gate: `<= +0.02` nats at 512, and the 1024-window prose distinct-5 must
beat 0.564 (the measured 2048 window on a 512 model). If it fails either, the 512 wall stays.

### T2.6 Depth-sharing placement (P21.6), 30 min
Three placements of the 4 shared blocks among 8 depths at micro, 3 seeds. Gate: any placement beating
the current `loop4` by `>= 0.05` nats; otherwise the uniform placement stands and the item closes.

### T2.7 Doc-length filtering, ~1 h
Cheap, plausible, and cheap to be wrong about: filter TinyStories documents shorter than some
threshold, one micro arm. Gate: `<= -0.05` nats paired, else the corpus stays.

---

## T3 -- 2-3 h of GPU or quota, when it changes what ships

Everything here is Kaggle quota, because 3.1 h of quota is 3-4 days of local wall clock.

### T3.1 Combo retrain (T10.2) -- 3.1 h, the only item that changes the artifact
`{"layers": 4, "depth": 8, "share_attn": true}` = 13,902,848 params (-53.1%), projected 5.81 MiB at
emb8 (3.72 at emb4). Measured backing: loop4 alone is +0.0191 nats and -11% step time; shared
attention alone is a null at -24.8% block params; the composition rule measured 90-93% additive on
two other stacks. Gate: paired `<= +0.03` nats against the shipped 1.5050 on the 512-batch protocol,
and the quota cost must be stated before push. Order: this before T3.2, because T3.2 can be run on
the combo weights afterwards.

### T3.2 Embedding trained at 4 bits (T10.1) -- 3.1 h
The post-hoc q4 export lost coherence (distinct-3 0.879), which is exactly the failure mode that
training at 4 bits is supposed to remove. Backing: the q4 file is 6.82 MiB, and the trained
9-level/3-bit arms are the two data points on either side. Gate: `<= +0.01` nats AND distinct-3
`>= 0.96` on `bench/coherence.py`. Interaction: if T3.1 lands first, run this on the combo config
and the two savings multiply into the same file.

### T3.3 `aug` at TinyStories reference (P19.2) -- 3.1 h
The searched rule is Adam plus a bounded gradient term; it won at micro (-0.0923), wt2 small
(-0.0896), wt2 reference (-0.1035), and TinyStories small (-0.0425). Nothing has measured it at the
reference rung on TinyStories. Gate: each arm beats AdamW paired by `> 0.02` nats on the 512-batch
protocol. Interaction: it is free to combine with T3.1 (composition measured 93%), so the strongest
single Kaggle push is combo + aug in one kernel, with the additive rule as the stated assumption.

### T3.4 SwiGLU reference confirmation -- 3.25 h
Micro `-0.0516` fp32 and `-0.0295` under the int path, small `-0.0546`; the int-path gain halving is a
1.4-sigma result, which is why this is Tier 3 and not Tier 1. Gate: `>= -0.02` nats at reference with
the throughput cost measured in the same run.

### T3.5 Alpha-transfer F3 (T8.3), 105 min per seed
Third falsifier of the ladder law. Lower priority than F1 because it cannot raise the ceiling; it can
only stop a projection being quoted.

---

## T4 -- 6 h+ local, or weeks of quota, needs a written gate first

### T4.1 Fused CUDA transformer step, decode included
The only remaining large speed lever: 1.23-1.61x, ~1,500 lines, 6-12 sessions. It must cover the
decode loop's fixed buffers, because that is where the measured launch bound is (9.4 ms/step at T=1).
Gate: end-to-end step time on the reference rung, faithful to 7.6e-05 against eager, before any
throughput number is quoted.

### T4.2 Ternary QAT of a real fp16 checkpoint
4 h locally at 14.6 s/step for 1,000 steps. The only route left after the OBS bound (~1.3x PPL
ceiling against a 5,300x collapse). Gate: Pythia-160M WikiText-2 PPL, measured against the 26.759
baseline, on the same 286,720-token protocol. A 0.5-nat-class result is a success here, not a loss.

### T4.3 Long native context
Needs RoPE first (T2.5). Then a ~100M-token arm, 4-5 h. Gate: the 1024-window prose distinct-5 must
beat the 0.564 measured at 2048, and nats at 512 must not move by more than 0.02.

### T4.4 The dense 147M endpoint (T13.7)
8 weeks of quota at 3.0B tokens. Gate is already written: it must beat an equal-quota 60M/7.35B
control by `>= 0.02` nats. Do not start without T1.3 and a decision on whether quota is better spent
on renting.

### T4.5 Pipelined tensor-core int8 GEMM (T13.6)
The only $0 arithmetic path to 300-500M parameters, and it measured 0.73 T-MAC/s = 1.1% of peak in
its naive form. Weeks. Gate: beats the local dp4a path (4.6 T-MAC/s) on a T4 before any model work.

---

## T5 -- speculative, blocked, or low value. Do not start these.

- **MoE** at fixed parameters: 3.6-12x cost per active FLOP, and bytes track total params at ~2.5
  bits/param, so the artifact cannot shrink. Blocked on a grouped-GEMM kernel that does not fix the
  byte accounting.
- **Post-hoc int4 on an open 0.5-1B model (T13.1)**: needs a 1B model this account cannot train.
- **QLoRA (T13.2) and GRPO (T13.3)**: both need a reliable decode loop, which is T4.1.
- **Latent recurrence (T13.10)**: interesting, priced, no cheap falsifier.
- **Escape rows for block sides (T9.1)**: predicted inside noise by its own pricing.
- **Epoch 2 on TinyStories**: measured to be worth ~0.01 nats for 12 h.
- **`torch.compile max-autotune`**: 30 min, and the compile axis is already at 1.155x with the
  remaining headroom locked behind ctypes graph breaks.
- **1B parameters locally**: 363 weeks of quota. Rent or nothing.
- **Byte-level tokenizer**: needs a shard rebuild for an expected null.

---

## Interactions, kept explicit

- **P19.1 gates every capability claim.** No benchmark number may be quoted until the harness
  reproduces 1.5050 nats on the shipped artifact. It is T2-class work (eval only) and it is the
  cheapest way to convert a year of measurement into a claim a reader outside this repo can check.
- **T3.1 and T3.2 multiply.** Both shrink the same file: combo is -53% params, emb4 is -1.4 MiB.
  If both land, the artifact is ~4 MiB at roughly +0.03 nats, which changes the bytes-per-quality
  frontier rather than moving along it.
- **T3.3 stacks on T3.1** at the measured 90-93% additivity. One Kaggle push can carry combo + aug.
- **T2.4 (vocab 4096) changes the embedding size**, so it interacts with T3.1's byte projection. Run
  it before, or account for both.
- **T2.5 (RoPE) is a prerequisite for T4.3** and nothing else.
- **T1.1 (fit the scales) is independent** of every architecture item and cheap enough to always
  precede a shippable artifact.
- **T0.3 (checker)** is the only item that makes the other tiers cheaper; it should exist before the
  next T3 spend.

## Standing gates (copy verbatim into any new arm)

- nats: `--batches 512`, paired, 3 seeds; micro/wt2 gate 0.2, wt2 reference 0.05, TinyStories 0.01.
- Artifact: smallest file within 0.005 nats of the shipped 1.5050.
- Speed: end-to-end step time on the reference rung, and a faithfulness number in the same answer.
- Bytes: nats per MiB, computed from a measured pair, never from a closed form alone.
