# The plan: one file, ordered by what it costs to start

This replaces the three earlier plan files as the working order. Those files stay in place as
decision records and are not to be edited again:

- `docs/superpowers/plans/2026-11-19-bitnet-integer-training.md` -- the integer-training decision record.
- `docs/superpowers/plans/2026-11-19-tinystories-edge-training.md` -- the original implementation plan.
- `docs/superpowers/plans/2026-11-20-post-ladder-experiments.md` -- tiers T1-T21 and P19, with the
  measured result of every arm that ran.

Closed work lives in `docs/GRAVEYARD.md`. Nothing in this file is repeated from there; if an idea
is not here, the graveyard says why it is dead.

## Contents

Part I (below) is the cost-ordered execution plan, T0 through T5. Part II is the NN axis,
Part III the math axis split into settled / priced / speculative, Part IV the KV and efficiency
axis plus a ledger of every axis against its bound, Part V the items added on review: derived
constants, mechanism tests, and the missing axes.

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

### T1.1 Fit the deployed scales (T11.5) -- DONE, PASSES
`bench/fit_scales.py` holds every code fixed and fits 54,272 row scales (45,568 block gammas + 8,192
embedding + 512 position) on `data/shards_full`, scored on `data/shards_valid` at 512 batches.
Measured: 200 steps -0.0109 nats, 200 steps clamped +-5% -0.0123, 600 steps +-5% -0.0152, **1500 steps
+-5% -0.0158 nats and 0.5105 BPB against 0.5159, top-1 60.93% -> 61.28%, at identical bytes**
(`patch_npz` rewrites only the scale arrays: +610 bytes of zlib shuffle). Gate was -0.0010. Greedy
coherence drops (distinct-3 0.980 -> 0.865) but a random +-1.2% jitter that scores 0.0015 nats WORSE
drops it to 0.924 too, and under top-k sampling both arms are neutral, so the greedy number is chaos.
Kept as `model_ref_scales_d0.05_1500.npz`; the shipped name is unchanged until the deployment answer
is given. Section in `docs/MEASURED.md`.

### T1.1b Low-rank delta patch (T11.6) -- DONE, PASSES both controls
`bench/patch_delta.py` fits int8 factors `A (r x k)` and `B (r x n)` per block weight on top of the
fitted scales, so `W_eff = gamma * code + (A B) * dscale`. Measured: rank 8 over 32 block weights,
149 s fit, 0.500 MiB patch, **1.4828 nats at 512 batches against the fitted base 1.4893** (-0.0065,
gate -0.0010), 7.92 MiB file, 0.0222 nats better than the shipped artifact.
Controls (T1.1's lesson applied): a magnitude-matched null (same int8 shapes, same per-tensor std, fit
replaced by noise) scores **1.4989, i.e. 0.0162 worse than the fitted patch and 0.0097 worse than no
patch**, and a temperature sweep puts both files at T = 1.00 with the patch ahead by 0.0048-0.0075 at
every T, so the gain is neither a regularising perturbation nor global sharpening.
Rate: 0.0282 nats per MiB, the best bytes-for-nats exchange measured in this project.
`--check` re-runs both controls without fitting. Ship decision is the owner's; the shipped name is
unchanged until it is given.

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

DONE, FAILS. `data/tokenizer/wt2_4k.model` (BPE, 4096, byte_fallback) and shards
`data/shards_wt2_v4k` (3,234,216 tokens, 0.29567 tokens/byte) against 8192's 2,727,674 / 0.24936.
`trainer/configs.py::with_vocab` plus `bench/rule_screen.py --vocab 4096` gave the arm a real 4096 head
(without it the model carries 4,096 dead rows and the comparison is void). Arm: micro/wt2_v4k, 700
steps, 3 seeds -> val 4.9320. Metric is BPB at equal steps (`nats * tokens_per_byte / ln2`), since at a
fixed step budget the smaller vocabulary fragments the same text into more tokens and so reads LESS
text per step (3.38 bytes/token against 4.01): **2.1038 BPB against 8192's 1.9435**, i.e. 0.16 BPB
worse, and the whole prize was ~1 MiB of tied embedding, worth about 0.008 nats on the byte ladder.
CLOSED. An equal-bytes run would need 19% more steps and would have to win more than 0.008 nats to
matter, which the equal-step gap makes implausible.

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

### T3.0 Every Kaggle kernel runs `--batch 4` per rank (global batch 8) -- mandatory
`--batch` is per process, so the two runs already spent used a global batch of 16 and each scored
0.27 nats behind the local file at 1.52x the tokens (Kaggle v24 artifact 1.7731 vs shipped 1.5050,
`docs/MEASURED.md`). The local control reproduces it with no Kaggle involved: the same recipe at
`--batch 16` reads val 2.3057 at 32.8M tokens where the batch-8 baseline is ~2.06, i.e. +0.25 nats
and 35% slower. Global 8 on 2xT4 is 94,000 steps x 4,096 tok = 385M tokens, about 3.8 wall-hours, and
`kaggle/kernel/cfg_v25.json` must be edited to it before it is pushed.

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

---

# Part II -- the NN axis (wish 1: small networks that supercharge every axis)

The measured record decides what an NN is allowed to be here, so it comes first.

**Where an NN already wins.** `bench/proposer_loop.py` in live mode ran 12 proposals, made 12
correct kills and 0 keeps, for about 3.4x less GPU than measuring each arm fully. `bench/advisor.py`
predicts an arm's final nats from its own first 200 steps at leave-one-arm-out MAE 0.0144 (the
`diag_summary` form), 0.0153 for a seen arm, 0.0188 from its own partial curve only. The 200-step
tail-mean delta predicts the 700-step delta to 0.032 nats across 105 runs (`bench/trajectory.py`).

**Where an NN loses, and why.** From metadata alone (rung, rule, batch, knobs) a ridge scores 0.4257,
worse than predicting the mean (0.3987): the metadata carries no law. Predicting a delta from settings
without a curve scores 0.0501 against a delta sd of 0.0677, which is no signal at all. Raw enriched
diagnostics (192 numbers) overfit at 0.0246, worse than the 6-feature baseline. A neural chooser loses
to a two-term closed form (`bench/symbolic_chooser.py`: 0.0133 law vs 0.0169 OLS vs 0.025 net).

**The rule this gives.** An NN earns its place when its input is the arm's own early trajectory; it
does not when the question is "compare these settings" or "fit this smooth function". Every item below
respects that.

| id | what | tier | cost | gate |
|---|---|---|---|---|
| N1 | **Free training data**: make `diag_every=25` the default in `bench/rule_screen.py`, so every arm ever run adds a full enriched trace instead of being thrown away | T0 | 20 lines | the next arm's JSON carries 96 diag keys; `test_diag` still passes |
| N2 | **Kill-rule calibration**: measure `early_pred` against the true 700-step delta at K = 100/150/200/300 over the banked runs, and set the KEEP/KILL thresholds from the measured MAE per K | T0 | 30 min CPU | MAE at the chosen K `<= 0.032` nats, otherwise K stays 200 |
| N3 | **Trajectory model v2**: refit the advisor with per-layer flip/near as separate inputs rather than aggregates, and with flip drift over the first 100 steps | T0 | 1 h CPU | own-curve LOO `<= 0.0114` (a 0.003 gain), else the summary stands |
| N4 | **Active choice of the next arm**: let the advisor pick the 6 arms with the largest predicted information gain instead of the smallest predicted loss | T1 | 21 min GPU (6 arms x 3 seeds x 65 s) | at least one of the 6 beats the current corner by `>= 0.05` nats; if all 6 land inside 0.03 the surface is explored and this closes |
| N5 | **Closed-loop controller**: a small policy over (a, c, lr) evaluated every 50 steps, trained on the trajectory database | T2 | 45 min GPU | must beat the static corner at the **small** rung by `>= 0.03`; ramp_a's micro win (-0.0942) did not transfer (-0.0040), so micro cannot settle it |
| N6 | **Per-tensor, per-step c**: predict the `aug` constant from (flip, near, step_frac) instead of using the measured plateau 0.1119 | T1 | 20 min GPU | beats static c by `>= 0.02` at micro, then repeated at small before it is quoted |
| N7 | **Damage predictor for bit allocation**: a small net over row statistics predicting measured quantisation damage | T0 | 2 h CPU | `|corr| >= 0.6` against the measured damage table; the same table and gate as T0.4, so the two run together |
| N8 | **Loss-law surrogate** L(N, D) to answer rung questions without GPU | T5 | 1 h CPU | leave-one-rung-out `<= 0.01` nats; with 6 rungs this is unlikely, and it should be built only if a 7th rung exists |
| N9 | **Learned document filter** ahead of training | T5 | 1 h | SLM/RHO-1 at equal size was +0.1800; a filter must first beat the plain control by 0.05, and cheap filters have failed twice |
| N10 | **Speculative drafter** for decode | T5 | needs T4.1 | decode is launch-bound at 9.4 ms/step, so a drafter cannot pay until the loop is fused |

Intertwining: N1 feeds N2, N3, N5 and N6 with free data, so it is first by construction. N7 shares its
measurement with T0.4 and both close together. N10 is not an NN problem until T4.1 exists.

# Part III -- the math axis (wish 2: settled, needs work, may not exist)

Three classes. The point of the split is that class A is never re-derived, class B has a known route
and a price, and class C is not promised to anyone.

## A. Settled here, with the measurement that settles it

| claim | form | evidence |
|---|---|---|
| the searched update rule | `u = (a + c*x)/sqrt(1 + (x/b)^2)` with `x = g/sqrt(v)`, `a = m/sqrt(v)`; v cancels; `r = u/a` has r(0)=1, r(inf)=c*b=0.4702, peak 1.1050 at x=1.976 | numeric identity against `trainer/steopt.py`; `tests/test_rule_math.py` |
| the rule's approximation | `aug` (no b) ties the fitted form: 5.3257 vs 5.3279 | `logs/rule_aug.json` |
| the rule's constant | plateau 0.06-0.25, collapse above 0.3; not derivable from an Adam dump (c* = -0.00003) | `logs/rule_caug.json` |
| flip rate | `flip = 0.3555 * near^0.826 * (1-tau)^0.671`, LOO MAE 0.0241 | `logs/depth_law.json` |
| depth invariance of the bump | V_l(s) spans 1.03x across 34 matrices | same |
| nats to bytes | 1 nat = 0.3428 BPB (0.237621 tok/byte) | `bench/artifact_bpb.py` |
| byte allocation | Lagrange on measured curves puts the shipped allocation at the corner | `docs/MEASURED.md` |
| compute law | repetition adds nothing in 1-3 passes; only tokens matter | 2.4241 / 2.1278 / 2.0128 |
| chunked CE | exact, -21% VRAM, +18.6% step on the int path | `tests/test_chunked_ce.py` |
| static attention shift | inadmissible: the bound is loose by up to 345 binades | `bench/attn_bound.py` |
| MSE-optimal scale is worse on loss | four independent instances (gamma*, t*, LS gain, Pythia 1.34x) | `docs/GRAVEYARD.md` section 2 |
| the transfer floor of a corpus is measurable without a model | nearest-neighbour template transfer, self excluded: 0.015 EM top-1, 0.044 top-5 oracle, 0.012 majority, on 3,302 distinct expressions in 4,171 rows; a 13M model's 0.02 held-out sits AT this floor | `bench/knn_math.py`, self-leak 4,171/4,171 and permuted-template control |
| an exact closed form for a measured constant is not identifiable at our precision | RIES-class enumeration matches a 3-node form for every 4-digit constant at 1e-3, and the same search matches **12/12 random targets** at that tolerance; at 1e-6 and 1e-9 it matches none, and none can be found, because the constants are not known to those digits. Identifiability needs the constant known to more digits than the search tolerance | `bench/ries.py --control 12` |
| two approximate laws survive exhaustive enumeration, nothing better does | quantiser `MRE ~ 94/sqrt(L) - 8.8` (12.9% rel rmse) and transfer `EM ~ 0.98 - 0.115*log S` (15.5%); every form above 3 nodes fits better and is algebraically meaningless; shuffled-target control 0.45-0.46 rel rmse; GP (second engine family) matches the plateau on the first table (0.052 vs 0.049) and is **worse** on the second (0.223 vs 0.155) | `bench/sym_search.py`, `logs/sym_search.json` |

## B. Derivable, needs work, and the work is priced

| id | what | route | cost | gate | result |
|---|---|---|---|---|---|
| M1 | **Why MSE-optimal loses**: loss weights coordinates by H_ii while MSE weights them uniformly, so an MSE-optimal scalar under-weights high-curvature rows | correlate H_ii with w^2 per row on the shipped model, using the existing Fisher code | 40 min CPU | mean per-row corr `>= 0.3`; if it is about 0 the theory is wrong and the four instances stay unexplained | CLOSED-NEGATIVE: mean per-row corr(w^2,g^2) **+0.012** (range -0.175..+0.290) against a 0.300 gate, corr(|w|,|g|) +0.015, so diagonal curvature is orthogonal to weight magnitude and the four instances stay a QAT effect, not a curvature effect (`bench/quant_law.py`).
| M2 | **Optimal batch from the noise scale**: B* proportional to B_noise (McCandlish et al.); B_noise is measured at both rungs and the batch optimum at b8 | derive B*(D), compare against the measured b4/b8/b16 optimum | 20 min CPU | the predicted optimum lands at 8 +- 1 bucket, else the theory does not explain our own measurement | MEASURED, CONSISTENT at the scale where the batch is chosen: early noise 2.3 predicts bucket 4, measured best 8 with 4 tied; late noise ~40 predicts 32, which measures WORSE (b32 +0.1880 at fixed tokens), so the law holds while the moments are still noise-dominated and not at convergence (`bench/math_b.py::m2_batch`).
| M3 | **Escape the diagonal bound**: the Fisher ratio drifts 9.8x to 0.33x because it ignores off-diagonal terms; test a block-diagonal (per-row) bound | implement per-row H blocks, compare predicted/measured ratio stability | 2 h CPU | ratio spread narrows to within 2x across masks; only then may it price bytes | not started.
| M4 | **Flatness at equal loss**: Hutchinson trace of H on the shipped codes against the fp32 masters | extension of `bench/hess_bound.py` | 40 min GPU | relative trace difference outside the estimator spread, reported with its own se | not started.
| M5 | **Variance/ridge term in the loss law** (F1) | three seeds, paired, prediction against measurement | 53.5 min GPU | keep the term only if it predicts the loop4 miss better than the 2-term law | not started.
| M6 | **LayerNorm scale invariance, stated formally**: a per-row gain cannot propagate through depth, so a weight-level gain has no depth effect | short proof plus a numeric check on a 2-block model | 30 min CPU | the check reproduces the measured 1.6e6-vs-0.559 falsification | MEASURED, NO COMPOUNDING: scalar scale absorbed to 1.24e-05; one block moves the logits 0.6046, three blocks 0.6517 (ratio 1.078) against a naive compounding prediction of 16.32 (`bench/math_b.py::m6_layernorm`). This is the 1.6e6-vs-0.559 falsification reproduced in one line.
| M7 | **KV memory law**: bytes/token `= 2 * L * n_kv * hd * b`, plus the quality cost of lowering b | formula now, measurement in K3 | 10 min | the formula matches the measured allocator difference at two settings | FORMULA CONFIRMED per element (2,048/4,096/8,192/16,384 B per token at n_kv 1/2/4/8); the allocator difference at the GQA arm is **1.56x** the formula (78.6 MB vs 50.3 MB) because saved-tensor buffers ride along, so the formula prices the cache and not the peak (`bench/math_b.py::m7_kv`).
| M9 | **Structure-diversity law for transfer**: transferable accuracy is a function of how often the same STRUCTURE repeats, not of row count. Let S be distinct symbolic structures in n rows; conjecture `EM <= 1 - S/n` up to a fitted constant, so a corpus that is 79% structurally unique cannot transfer | build subcorpora of fixed n = 4,171 rows at controlled redundancy (synthetic families repeated 1, 8, 64, 512 times), measure the same parameter-free transfer EM on each, then check the real corpus's 0.79 uniqueness against its measured 0.015 | 40 min CPU | monotone in redundancy AND the fitted curve predicts the real corpus within 0.05 EM; if the curve is flat the law does not exist and T22.12 loses its arithmetic | MEASURED, LAW EXISTS IN TREND, ONE PERSISTENT INVERSION. Fixed n = 4,171 rows, distinct structures S = 1/8/32/128/512/3302/4171, top-1 template transfer EM = **0.989 / 0.766 / 0.595 / 0.301 / 0.319 / 0.042 / 0.039** (three seeds, spread < 0.02); the 128 to 512 step is +0.017 on every seed. The real corpus (S = 3,302 in 4,171 rows, one structure per question) measures 0.015 and the S = 3,302 point predicts 0.042, inside the 0.05 gate. Reading: a corpus at 79% structural uniqueness cannot be learned by transfer, which is why the 13M model's 0.02 sits at the floor (`bench/math_b.py::m9_diversity`, `logs/math_b.json`).
| M8 | **Effective step size**: `lr * ||m/sqrt(v)||` explains why `aug` helps without an lr change | compute on the banked dump and compare against the lr-matched control (+0.0020) | 30 min CPU | the effective step of `aug` differs from Adam's by the amount that predicts -0.09 | CLOSED-NEGATIVE, NOT EXPLAINED BY STEP SIZE: `||m + c*g||/||sqrt(v)||` over the 36 dumped tensors is **1.1121** (1.0728-1.1249) against Adam's 1.0, which prices +0.0011 nats at the measured lr slope of 0.01 nats per unit of lr scale, against a measured **-0.0851**. The `aug` gain is directional, not a larger step (`bench/math_b.py::m8_step`).

## C. Speculative: may not exist, do not promise

- A uP/muP transfer law at 30M. Three rungs, and the ladder alpha does not transfer (predicted +0.0649
  against +0.0191). A 4th rung is the minimum needed to even ask.
- A closed form for optimal depth, or for optimal sharing, under ternary QAT. Nothing measured links
  depth to a coefficient except the flatness of V_l.
- A convergence guarantee for ternary QAT. What exists is the STE and steady-state analysis in the
  literature; nothing here tests them.
- Edge-of-stability or superconvergence prediction of the lr. The lr response is +-0.03 across a 0.8x
  to 1.2x change, too flat to identify any instability boundary.
- "Loss = information" as an exact accounting. The bits-per-byte conversion is exact (class A); the
  claim that a model's loss equals the corpus's mutual information has no measurable form here.
- KV quantisation below 4 bits. No measurement, and 2-bit KV has a failure mode in the literature
  that we have not reproduced.

## D. Levers that make math possible, ranked by value per hour

Every one of these converts a question math cannot answer into one it can. The list exists because
the closed-form search is finished (`docs/MATH.md`, tier 1): the constants are not identifiable, the
loss is not analytic in the knob, and the decoder is chaotic. These are the ways around each.

| # | lever | what it converts | cheapest falsifier | cost |
|---|---|---|---|---|
| 1 | **Enumerate candidates, then rank.** The output space becomes a closed set the model orders, instead of a sequence it generates. | "learn the structure" becomes a 128-way choice | gold coverage of enumerated trees at k=32/128/512 on `data/math/gsm8k_sym.txt` | **MEASURED, see T22.11 below: coverage 0.917 but ambiguity 0.764 at a median set of 4,064, so the ranker is the whole problem** |
| 2 | **Hessian-vector product instead of the diagonal Fisher bound**, for coherent groups. For a whole-row scale `u = s*e` the exact second-order prediction is `0.5*s^2*e'He`, one HVP. | predicting the SIZE of a damage instead of only its order | predict the measured -0.0158 of the deployed-scale fit; 32 groups = 32 backward passes | 30 min GPU **DONE, PASSES** (`bench/hess_scale.py`): predicted -0.01549 against measured -0.01555 on the deployed scale fit, 16 batches, one HVP; a row-shuffled control is rejected by +0.0487, and a test pins the break at a 60% perturbation. The linear term alone is 1.84x too large and curvature cancels 47.9%, which is why the diagonal bound had the wrong sign. **Boundary measured** (`bench/newton_scales.py`): CG on the same HVPs prices its own step at -0.04538 and the true change is -0.00113, 40x off, because CG follows the surrogate's lowest-curvature directions (sample noise at 16,384 tokens). An HVP prices a candidate, it does not find one; a second-order step needs a Hessian over as many tokens as the decision. |
| 3 | **Statistics instead of constants**: `c -> c* * E[abs(g)]/rms(g)`, LARS-style trust ratio `||w||/||u||`. | a fitted plateau constant becomes a measured dimensionless number, which is identifiable | recompute the `aug` gain on `data/ste_dump.npz` with the dimensionless form; `E[abs(g)]/rms(g) = sqrt(2/pi)` for a Gaussian | 1 h CPU --> **MEASURED, CLOSED: the statistic spans 2.71x (mean 0.5869, a Gaussian gives 0.7979) while `c` can move 4.2x (0.06 to 0.25) for 0.019 nats, so the statistic is narrower than the plateau it would replace and any reparameterisation of `c` is unmeasurable by construction** |
| 4 | **A smooth diversity metric** in place of distinct-n. | CLOSED, see below | the premise was that distinct-n saturates or goes chaotic; measured, it does saturate: at 400 tokens distinct-5 reads 0.978 and distinct-3 0.920, so its headroom is 1-2% and the 4-bit embedding's measured +0.0120-nat damage moves it by less than 0.1%. 64 paired samples give t +0.3 on distinct-3 and the sign is not stable at 16, while the 8-sample 'gap' that started this item was noise. `bench/diversity.py` ships the metric with a bootstrap se and a jitter control; do not retry at this scale | done |
| 5 | **CLOSED.** A surrogate objective that ranks already exists (`bench/advisor.py::loo`) and measures arm spearman **0.543 at micro (MAE 0.160 vs arm spread 0.133)**, 0.771 small, 0.943 reference, 0.582 mixed 163 rows. It cannot resolve arms at micro because its error exceeds the whole spread there; the quadratic-in-theta form is the wrong instrument anyway (a HVP prices a candidate, it does not find one). See `docs/MEASURED.md` "Lever 5 closed". | - | gate unreachable in the cheap regime | 0 (already built) |
| 6 | **Paired-eval identifiability**: determinism ON, identical batches, `data/shards_probe` (5,740,189 tokens). | constants known to 2 digits become known to ~1e-3 | does a fitted constant reproduce to 3 digits across two seeds | 2 h |
| 7 | **Delete unidentifiable knobs.** `aug` did this to `b`: the fitted value buys nothing over the searched form. | an impossible question becomes an unnecessary one | already done for `b`; the remaining candidate is the ternary boundary width `s`, corpus-dependent | 0 |
| 8 | **Exhaust the declared space**: 6 knobs x 3 levels = 729 cells, 1.5-sigma kill gate, control cache. | "which corner is right" becomes a table lookup | does the measured best cell beat the current corner by more than the gate | 8 h GPU |
| 9 | **Raise the multiplier** (a cutlass-grade int8 GEMM), so a nat costs less wall clock. | the quota ceiling, not the math | today 0.73 T-MAC/s = 1.1% of the T4 int8 peak | weeks |
| 10 | **A law-designed corpus** (structure redundancy per M9). | the data wall | a redundant corpus transfers inside its own structure world and still scores ~0 on real GSM8K, whose S/n is 0.79. Redundancy is not coverage | 1 day + one Kaggle session |

Order of spending among these: 1 (measured, and it reorders 10), 4, 3, 2, 6, 5, 8, 9. Lever 10 is
blocked by its own reading: real GSM8K is structurally unique per row, so a redundant corpus cannot
substitute for coverage, and coverage needs either capacity or annotation that does not exist here.

# Part IV -- the KV and efficiency axis (wish 3)

## What is already measured

- The cache is exact: prefill last logit diff 0.00e+00, one cached step 9.54e-07, static cache
  1.13e-06, greedy text identical.
- It buys no speed on this box: eager 105 tok/s without cache, 93 with; with a 128-token prompt 95
  against 99. Forward at T=1 costs 9.366 ms and at T=256 costs 9.137 ms, so the step is launch-bound,
  not attention-bound.
- torch cannot capture a decode loop: an in-place cache is skipped as a mutated input, an out-of-place
  cache builds one graph per size, and `cudagraph_mark_step_begin` re-records at 62 ms/step.
- KV bytes per token `= 2 * L * n_kv * hd * b`. Reference shape with 8 kv heads at fp16 is 16 KB/token
  (8 MB at 512 tokens); with `n_kv=2` it is 4 KB/token (2 MB).
- Depth sharing does not shrink the cache: each depth step needs its own K and V even when the weights
  are shared.
- GQA is a parameter lever (-12.5% params, -75 MiB) at +1.5% step time, not a speed lever.

## Items

| id | what | tier | cost | gate |
|---|---|---|---|---|
| K1 | **KV ledger** in the serving path: bytes/token and total at n_kv = 8/4/2/1 and b = 16/8/4, from the same code that builds the cache | T0 | 20 min CPU | numbers match the formula and the measured allocator delta |
| K2 | **Cache speedup curve**: tok/s and ms/step against prompt length 128/256/512, cached and uncached, one process per measurement | T1 | 15 min GPU | reported as a curve; the conclusion is known but the curve is what makes "launch-bound" quotable |
| K3 | **int8 KV**: per-token absmax on K and V, score nats at 512 context | T2 | 40 min GPU | `<= +0.01` nats paired AND -50% KV bytes | CLOSED PASS (`bench/kv_int8.py`): kv8 +0.000033 nats at -74% bytes, kv4 +0.002729 at -86% (both pass), kv3 +0.0186 fails; 1-bit control +0.346 |
| K4 | **4-bit KV** with the same protocol | T3 | 60 min GPU | `<= +0.03` nats; below 4 bits stays class C in Part III until measured |
| K5 | **KV eviction / sliding window** | T5 | - | worthless at 512 context; only exists past RoPE (T2.5) |
| K6 | **Fixed-buffer decode loop**, the only real decode lever | T4.1 | part of the fused step | end-to-end decode tok/s, token-identical to eager, faithful step within 1e-5 |

Intertwining: K1 precedes K3/K4, because "-50% bytes" cannot be quoted without a ledger. K3/K4 are the
cheapest remaining VRAM lever that does not touch training-time quality, which is why they sit above
the training-side VRAM items. K6 belongs to the fused step and must not be scheduled separately.

## The efficiency ledger: every axis, its number, and its bound

The PySR result is not a one-off; it is one instance of a pattern here -- a measured efficiency gap,
then a derived or searched rule that closes part of it. So every axis gets a row.

| axis | current measured | the bound it is measured against | efficiency | next lever |
|---|---|---|---|---|
| integer GEMM | 4.13 T-MAC/s | 9.66 T-MAC/s (`dp4a` peak) | 42.7% | none cheap; K=512 cannot amortise the epilogue |
| fp32 matmul | 1.69 TFLOP/s | 1.878 TFLOP/s (cuBLAS) | 90% | none on this card |
| training step | 1,026 ms reference | no better reference exists | - | fused step (T4.1), 1.23-1.61x |
| host tax | 9,538 tok/s eager | 11,016 tok/s compiled | 1.155x in hand | compiled is used where it pays |
| artifact bytes | 7.45 MiB, 0.5159 BPB | ternary block floor 0.1981 B/param | near floor | embedding bits (T3.1/T3.2) |
| training VRAM | 2,078 MiB | 4,096 MiB available | 51% | checkpointing 952 MiB; Adam8 -164 MiB; chunked CE -422 MiB |
| decode | 47.7-117 tok/s | launch-bound, not arithmetic-bound | - | K6 only |
| data | 386M tokens, one pass | 3.0B tokens for the 147M endpoint | 12.9% | quota, not maths |
| nats | 1.5050 | corpus entropy is the floor | 0.5159 BPB | T3.1 + T3.3 together |

The honest reading: three axes are within 10% of their bound (fp32, artifact bytes, nats per byte given
the corpus) and one is at 42.7% with no cheap route found (integer GEMM). The others are limited by
quota. But quota limits only how large a model can be trained; it does not limit how often a cheap
rule can be found. `aug` is the proof: a four-token change to AdamW measured -0.0923 nats, and it
cost 12 minutes of GPU. Part V collects that class of work, and it is the cheapest thing in this file.
---

# Part V -- added on review: new items, placed by tier

The ledger's closing line was wrong. `aug` -- `(m + 0.1119*g)/sqrt(v)` -- is a four-token change to
AdamW that measured -0.0923 nats, found by search rather than by quota. So the honest statement is:
quota limits how LARGE a model we can train, and it does not limit how often a cheap rule can be
found. The items below are that class of work: each is derivable or measurable for under an hour of
CPU or twenty minutes of GPU, and each attacks efficiency on one axis.

## Tier 0 (no GPU)

| id | what | why it can pay | cost | gate |
|---|---|---|---|---|
| A1 | **Optimal kill gate, derived**: the loop keeps an arm if its predicted gain beats a fixed 0.02. With a predictor of measured MAE e, a kill costs K steps and a full run costs N, so the gate is a decision-theory problem: keep if `pred_gain > k*e` with `k = sqrt(2*ln(K/(N-K)))`. Replay over the 105-run database | the loop already works; this makes its threshold a number instead of a constant | 40 min | on replay it saves arm-equivalents against the fixed 0.02 gate with zero lost true keeps |
| A2 | **Calibrated uncertainty**: the delta net's ensemble spread collapsed to 0.0000, which made it useless as a confidence. Fit the spread against the realised absolute error on held-out arms | a kill rule that uses uncertainty needs a spread that means something | 40 min | Spearman `>= 0.4` between predicted sd and absolute error |
| A3 | **The zlib calibration**: compress the held-out bytes with zlib and compare its BPB with the model's 0.5159 | it is a hard, assumption-free reference for "is this model actually good on these bytes" | 15 min | report both numbers; if zlib is at or below the model, every quality claim in the repo needs that sentence attached |
| A4 | **Loss-curve shape law**: fit `L(t) = Linf + (L0-Linf)*exp(-t/tau)` per setting on the banked curves, three parameters, and predict steps-to-target from the first 100 steps | turns "we must run 700 steps to know" into arithmetic; the 200-step protocol currently gets 0.032 by regressing on endpoints, not on shape | 1 h | LOO on final val `<= 0.01` nats AND steps-to-target error `<= 10%` |

## Tier 1 (under 20 min of GPU)

| id | what | why it can pay | cost | gate |
|---|---|---|---|---|
| A5 | **Curvature-optimal trust region**: `aug` applies `m + c*g`. On the local quadratic `dL(c) = -lr*g.u(c) + (lr^2/2)*u(c)'H u(c)`, dL is quadratic in c, so `c*` has a closed form from three Hessian-vector products per tensor. Compare it with the measured plateau 0.1119 | the constant is currently a measured by-product; this makes it a derived quantity, and the same argument generalises to any rule parameter | 15 min GPU (3 HVPs/tensor on the small rung) | `|c*_predicted - 0.1119| <= 0.05`, or c* wins a micro arm against static c |
| A6 | **Schedule the trust region, not the boundary**: the flip law says flips are front-loaded as `(1-tau)^0.671`. So `c(t) = c0*(1-tau)^0.671` is the one shape that a *different* measurement already justifies. Ramp shape failed on the boundary amplitude (-0.0040 at small); this schedule changes the update direction instead | one of the few schedules with a measured exponent behind it rather than a guess | 12 min GPU (3 arms x 65 s) | `<= -0.02` nats at micro, then the same delta at small before it is quoted |
| A7 | **Denominator exponent family**: the searched form has `sqrt(v + (g/b)^2)`, an effective exponent between 1/2 and 1. Sweep `p` in `sqrt(v + eps*|g|^2)^p` at p = 0.4/0.5/0.6 with c fixed | tests whether the fitted `b` was really a partial step toward a different exponent, which is a mechanism, not a constant | 12 min GPU | any p beating 0.5 by `>= 0.03`; if all tie, the Adam normaliser is exact and the entry closes |
| A8 | **Energy per token** -- ANSWERED (`bench/energy.py`) | idle 23.5-24.4 W; int path **6.586 mJ/token total, 3.378 mJ marginal**, lever stack 6.680/3.775; a 385M-token epoch = 0.36 kWh | done | J/token with its 0.5 s interval; no J/nat (needs a loss rate), no cross-machine claim |

## Tier 2 (30-90 min of GPU)

| id | what | why it can pay | cost | gate |
|---|---|---|---|---|
| A9 | **Low-rank KV** -- decay MEASURED (`bench/kv_rank.py`), gate HALF-PASSES | K 99% energy at rank **10 of 64** (95% at rank 1); V 99% at **40 of 64**; layer-0 K truncated to r=16 moves the score matrix 0.13% | rank-r arm for the K half only (40 min) | K passes r `<= hd/2`, V fails it; nats still unpriced, so no arm has been paid |
| A10 | **Ternary-readiness diagnostic**: perturb each layer's weights by a fixed relative amount, run one forward, and measure output drift. A model trained ternary should drift little; Pythia should drift a lot | it is a minutes-long test that predicts whether post-hoc ternary can work at all, and it would have saved the Pythia experiment | 20 min GPU + CPU analysis | shipped model drift `<= 0.3x` of Pythia's at equal perturbation; if not, the diagnostic is invalid | CLOSED FAIL (`bench/ready.py`) -- the ternary model drifts 26-32x MORE at small sigma, the ratio is flat over two decades (drift is linear in sigma), and at sigma 0.4 the ordering reverses (shipped +5.0% NLL vs Pythia +12.2%). Drift measures how many terms average the noise, not the code grid. |
| A11 | **Difficulty curriculum**: order documents by first-epoch per-document loss, train easy-to-hard in two arms | cheap, and the one data-order lever not yet tried; repetition already showed ordering can matter at -0.52 nats | 60 min GPU | `<= -0.05` nats paired at micro, then small |

## Tier 4 (price first, do not start)

| id | what | why | cost |
|---|---|---|---|
| A12 | **Step traffic audit** with Nsight Compute: actual DRAM bytes/s and per-kernel arithmetic intensity against the 192 GB/s spec | the ledger says integer GEMM is 42.7% of peak and "no cheap route"; a traffic measurement is the only way to know whether that is arithmetic-bound or bandwidth-bound, and the two have different fixes | 30 min to install and run, then a report |

## Why these and not more

Every item above either (a) turns a constant the project already uses into a derived number, (b) tests
a mechanism rather than a knob, or (c) measures an axis the ledger is missing. Nothing here repeats a
graveyard entry, and every gate is a number that can come back negative.
---

# Part VI -- methodology: making the harness cheaper and more trustworthy

The measured record now has enough runs (75 paired arms, 105 runs, all with full 700-step curves) to
audit the harness itself. Two of its defaults turned out to be expensive in the wrong place, and both
fixes are CPU-only re-analysis of data already on disk: `bench/windows.py`, `logs/windows.json`.

## The three-window read, adopted

The screen used to read one number at step K: the mean loss over the last 25 steps. It now reads the
mean of each of three equal windows inside those first K steps. Measured leave-one-pair-out over the
75 banked pairs:

| K | protocol | features | MAE | p90 | corr |
|---|---|---|---:|---:|---:|
| 200 | one window | 2 | 0.0312 | 0.0806 | 0.939 |
| 200 | **three windows** | 4 | **0.0280** | **0.0691** | 0.957 |
| 300 | one window | 2 | 0.0187 | 0.0510 | 0.982 |
| 300 | **three windows** | 4 | **0.0181** | **0.0386** | 0.983 |
| 400 | one window | 2 | 0.0144 | 0.0353 | 0.988 |
| 400 | **three windows** | 4 | **0.0128** | **0.0282** | 0.991 |

The gain is modest in MAE and large in the tail (p90 down 14-24%), which is the region where a kill
decision goes wrong. Window slopes were tested and add nothing: they are exact linear combinations of
the three means.

A mechanism result comes with it. Over the 58 pairs the gate keeps, the gap is already 86% formed in
the first seventh of the run and grows only from -0.0942 to -0.1098 -- so an early kill reads a real
effect rather than an extrapolation. Windows 1-7 of the kept arms: -0.0942, -0.0996, -0.0959, -0.0973,
-0.1023, -0.1065, -0.1098.

## Seeds: two is enough, three only near the gate

Same dataset, asking how often a 1- or 2-seed subsample would make the same keep/kill call as the
three-seed mean at a 0.05 gate:

| seeds | wrong call (all 25 arms) | mean abs error | wrong call, arms within one gate of the threshold |
|---|---:|---:|---:|
| 1 | 1.3% | 0.0175 | **6.7%** (1 of 15) |
| 2 | 0.0% | 0.0088 | **0.0%** (0 of 15) |
| 3 | 0.0% | 0.0000 | 0.0% |

So a single seed is nearly always right, and the 6.7% it gets wrong is exactly the class of arm the
screen exists to judge. Two seeds are free of that failure on this data. **Rule: two seeds screen, three
seeds for any arm landing within one gate width of the threshold.** A screen costs 33% less than before.

The harness's own repeatability floor is 0.008 nats: the same arm (`aug` c=0.1119) measured in two
separate processes gave paired deltas -0.0851 and -0.0930. No claim smaller than that is real.

## New methodology items

| id | item | why | cost | gate |
|---|---|---|---|---|
| M1 | **Adopt the three-window read** as the standard screen log format | done: it is a better prediction at every K, and the mechanism check is free | 0 (re-analysis) | already measured above |
| M2 | **Two-seed default, three near the gate** | 33% cheaper screens with no measurable loss of correct calls | 0 (rule change) | revisit if a 2-seed screen ever reports a delta within 0.01 of the gate |
| M3 | **Pre-registration line**: before an arm launches, write the predicted delta, its interval, and the number that kills it | the predictor's absolute level was biased -0.20 and nobody noticed for weeks because nothing compared prediction to outcome | 10 min per arm, CPU | over 20 arms, mean signed bias `< 0.02` and MAE `<= 0.05` |
| M4 | **Two-rung bracket** for every mechanism arm: micro (65 s) and small (7 min) in one batch | rung transfer has failed three times (ramp_a 24x smaller at small; MSE-optimal scale; depth-sharing projection) and each failure cost a full arm plus a retraction | 8 min per arm | catches a rung loss for under 8 minutes; if a bracket agrees twice, quote the small rung |
| M5 | **Arm-equivalents as the cost unit**: report every methodology change as nats per 100 GPU-minutes | tools are currently justified by opinion; this makes them compete on one axis | 0 (reporting) | any new tool must state its nats/100min |
| M6 | **Selection-overfitting check**: split the valid set in half, screen on A, confirm on B, count verdicts that flip | the same 329k-token valid set has judged 100+ arms; nobody has measured how much of each win is selection | 10 lines in `bench/rule_screen.py` + one re-screen | flip rate `<= 10%`; above that, the valid pool must rotate |
| M7 | **Interaction registry**: any two levers proposed for shipping need a measured joint arm first | combo x emb4 and aug x combo are assumed multiplicative on 90-93% additivity found on other pairs | 0 (rule) | no exceptions; an unmeasured joint is not shipped |
| M8 | **Falsifier-first**: no arm launches without the number that would kill it written down | already true in practice, never stated as a rule | 0 | a run without a gate is not a run |

### M9 -- control reuse, adopted (`bench/control_cache.py`)

A screen pays for its control every time. Measured cost of that habit: **44,505 banked control
seed-steps = 63.6 arm-equivalents of 700 steps**. The same micro control config was trained **8
separate times** with means 5.4050 / 5.4073 / 5.4076 / 5.4098 / 5.4106 / 5.4108 / 5.4112 / 5.4142
-- **spread 0.0092 nats, sd 0.0027**. The screens chase 0.02-0.05 nats, so that spread was paid
twice: once in GPU time, once in decision noise.

Adopted, with the number that made it safe:

| knob | result |
|---|---|
| determinism off, two identical 60-step runs | val 6.816665 vs 6.822371 (0.0057 apart), curve max diff 0.1896, mean 0.0075 |
| determinism on, same two runs | val 6.834272 both, **curves bit-identical** |
| determinism on vs off, 200-step 2-seed micro | 6.0800 vs 6.0685 (**+0.0115 systematic**) |
| cached vs fresh control, determinism on, 4 seed-runs | identical vals, wall clock 28 s -> **6 s** |

Rules that follow:

- `bench/rule_screen.py` now enables determinism by default (`--no-deterministic` opts out) and caches
  every seed-run by signature in `logs/controls.json` (`--fresh` recomputes, `--cache ""` disables).
- `deterministic` is IN the signature: a det-on row can never be reused by a det-off run. Absolute vals
  are not comparable across the flag; paired deltas inside one run share it and are unaffected.
- The cache does not average out start-up variation, it removes the source (reduction order). A cached
  control is exact, not an estimate of one.

## What the harness still cannot do

- It cannot price an arm in nats/MB without a measured mask: the diagonal Fisher bound ranks but does
  not price (ratio drifts 9.8x to 0.33x).
- It has no benchmark axis, so every capability claim is a BPB claim (P19.1 is the fix).
- It cannot see a 0.008-nat effect, and half the plan's items claim less than that.
- All 75 pairs come from two corpora and three rungs; a fourth rung or a third corpus family would
  cost more than the entire measurement budget so far.

### M10 -- bounded telemetry: a sketch instead of a stream (`trainer/sketch.py`, built)

Per-tensor per-step gradients are the most informative object the harness could keep and the one it
cannot: at the reference rung a single `g` is 118 MB and a 700-step run is **83 GB**. The run now keeps a
fixed +-1 projection instead.

| measurement | value |
|---|---|
| cosine error, one pair, k=16 / 32 / 64 | median 0.056 / 0.044 / 0.027 |
| mean of 32 independent blocks of a wide sketch | within 0.02 of the exact cosine |
| sketch pass, micro / small / reference | 9.99 / 15.37 / 22.06 ms per diag step |
| storage, 200-step micro, 8 diag rows, 18 tensors | 131 KB -> 792 KB JSON (0.66 MB/run) |
| end-to-end effect on vals and paired deltas | none (identical), as expected: read-only |
| first new measurement: `cos(g_25, g_50)` per tensor | mean -0.066, range -0.311..+0.301 |

Adopted as `--sketch K` (needs `--diag-every N`), tests `tests/test_sketch.py`. Parking rule: it is a
CANDIDATE feature source, not a result.

- **M10.1 payoff test** (22 min GPU, 1 job): re-collect the 18 `diag_gym` arms with `--sketch 32` and ask
  whether sketch features (per-tensor cross-step cosine profile, its decay with lag) beat
  `diag_summary`'s own-curve LOO of 0.0144. Gate: LOO <= 0.0125, i.e. at least a 0.002 improvement, and
  the gain must survive leave-one-ARM-out, not just leave-one-run-out. If it fails, the sketch stays a
  capability (it is cheap and answers questions nothing else can) and never becomes a feature source.
- **M10.2 streaming law fits** (`Normal`/`fit_decay`, built, untested in a run): a run can fit its own
  decay `L(t) = Linf + (L0-Linf)exp(-t/tau)` from three numbers per step instead of storing the curve.
  Gate on the already-banked curves: tau recovered within 1.2x of the full-series fit, on >= 20 runs,
  which is free (CPU over `logs/*.json`).

M10.2 RESULT (measured, CPU): the exponential is the wrong form. Over 138 banked curves the power law
`a + b*t**-p` fits at 0.1892 of curve sd against the exponential's 0.3354, and tau from a prefix does not
predict the full-run tau (0% match at 50/100/200 steps, mean |log2 ratio| 3.49/2.93/1.85). So the streaming
fit to ship is the power law, and there is no 100-step forecast -- the reason the 200-step read works is
that the curve is not yet asymptotic there. `bench/decay_law.py`, `logs/decay_law.json`.

A1 RESULT (measured, CPU): the kill gate has a frontier, not an optimum. Over 25 banked arms (19-20 of
them true wins at 0.02-0.05) the three-window read at K=200 keeps every true win at every multiplier
m in 0..3 of the seed standard error, while the arms kept that will NOT win fall 3 -> 0 between m=0 and
m=1.5 at the 0.05 gate, and spend falls 22.86 -> 20.71 arm-equivalents (-9.4%). So `keep if
delta_hat < -1.5*se` is free, and the proposer's fixed KEEP_GATE 0.02 was paying for 3 bad arms.
Caveat: the banked sample is win-heavy, so the "lost wins" column is measured well and "kept bad" poorly.
`bench/kill_gate.py`, `logs/kill_gate.json`, tests `tests/test_kill_gate.py`.

A3 RESULT (measured, CPU): the artifact is not a good compressor. On the exact 8,825,617 bytes it scores,
lzma -9 reaches 0.2049 BPB against the model's 0.5159 -- xz beats it by 2.52x. TinyStories is
template-dense and LZ has unlimited context, so this is a corpus result, not a model defect; it is the
assumption-free floor any future BPB claim must be quoted beside.

M10.1 RESULT (measured, 18-run re-collect, 26 min GPU): the sketch FAILS its gate and closes as
capability only. K=200 leave-run-out / leave-arm-out: curve+diag 0.0255/0.0285 | curve+sketch
0.0296/0.0311 | sketch alone 0.2978/0.2924 | curve+diag+sketch 0.0228/0.0253. Real but small (+0.0032,
~11% relative) and it survives arm-out, so it is not row-level overfitting; the pre-declared gate was
LOO <= 0.0125. Keep the channel (0.66 MB/run, read-only), do not move it into the advisor.

M10.3 (new, priced): activation telemetry. `trainer/diag.py::resid_stats` adds h_std{i}/h_spike{i} per
depth step, wired behind `bench/rule_screen.py --acts`. One extra forward (already paid on diag steps),
plus 2 numbers per block. Needs one 22-min re-collect to be judged by the M10.1 protocol; until then it
is built, not measured.

### M10.4 -- the telemetry block (built, one re-collect to judge)

`trainer/diag.py` now carries a trust-ratio census (`x_mean`, `x_hi` at the 5.07 crossover, `x_lo`, `sr`), prediction confidence (`p_max`, `p_ent`), per-group relative update (`dw_mean`, `dw_max`, `dw_spread`), signed flip balance (`fb`), per-group gradient heavy tail (`t{g}`, `gtail`) and `s{g} = ||sqrt(v)||` (without which the trust ratio was not computable).

Cost: one 18-run re-collect with `--acts --sketch 32`, ~22 min GPU, shares the activation channel's run. Gate, declared before the run: diag_gym `all` model LOO <= 0.0200 (currently 0.0228) AND leave-one-arm-out <= 0.0225 (currently 0.0253); if it misses, the block stays capability-only and is not plumbed into `bench/advisor.py`.

Deprioritised in the same review: weight kurtosis (no mechanism attached) and attention entropy (SDPA hides the weights, so it costs an 8 MB/step recompute).

### A1 RESULT -- the kill gate scales with the paired se (adopted)

Measured over the 25 banked paired arms (`logs/kill_gate.json`): at the 0.05 gate every true win is kept for all margins 0..3, kept-bad arms fall 3 (m=0) -> 2 -> 1 -> **0 at m=1.5**, spend 22.86 -> 20.71 arm-equivalents (-9.4%). `bench/proposer_loop.py` now uses `keep_threshold(deltas) = min(KEEP_CAP, max(KEEP_GATE, 1.5*se))` with `KEEP_CAP = 0.05`, because an uncapped 1.5*se of a three-seed single-window read reached 0.173 and would kill genuine 0.10 wins. The banked sample is win-heavy, so "kept bad" is weakly measured; "lost wins" is not.

### A2 RESULT -- calibration passes only on the summary features (measured)

k=100 summary features: Spearman(spread, |error|) **+0.441** (gate 0.4), spread 0.0260, MAE 0.0530. Raw diag at k=100: -0.018. k=200 summary: +0.362. The ensemble spread is usable as an error bar exactly where the early kill runs.

### A3 RESULT -- the model is 3.2x better per byte than xz on held-out text (measured)

Scored prefix 8,825,617 B: model 0.5159 bits/byte; lzma -9 1.6389, bz2 -9 1.6482, zlib -9 2.3888. The generic-compressor floor is now quoted beside every BPB number.

### M1 RESULT -- curvature vs magnitude is closed negative (measured)

corr(w^2, g^2) mean +0.012 over 36 tensors (median -0.000, range -0.175..+0.290); gate >= +0.300 FAIL. Diagonal curvature does not follow weight magnitude, which explains every "MSE-optimal scale loses on val" result in this repo. Any future quantiser objective has to be measured on validation, not derived from reconstruction error.

### A4 RESULT -- the shape law loses to the ridge (measured, closed)

138 banked curves, power form fitted on a prefix. Paired-delta MAE 0.0758 at K=100 and 0.0366 at K=200 against the ridge's 0.0517 / 0.0320, with a -0.055 bias at K=100 that vanishes by K=400. Describing a curve and extrapolating a prefix are different problems; early reads stay with `bench/trajectory.py`.

### A6 / A7 RESULT -- both closed, the schedule decay is a null and the square root stands

- **A6 `aug_sched`**: the gradient term of `aug` decays as `c(t) = 0.1119 * (1 - tau)**0.671`, the exponent T18.2 measured on 18 runs (flip mass is front-loaded; 63% of a run's code changes fall in its first seventh). A constant `c` presses hardest while the schedule is still exploring. Gate: paired <= -0.02 nats against `aug` at micro/wt2, 3 seeds.
- **A7 `aug_p3` / `aug_p4`**: the same rule with `vh**(1/p)` in place of `sqrt(vh)`. `aug_p2` is registered as the exact control so the family differs only in the normaliser. Gate: any p beats p2 by >= 0.02 nats paired, else the square root stands.
- Both are one line of arithmetic inside `trainer/steopt.py::RuleAdamW`, reachable from `bench/rule_screen.py --rules`, and unit tested (`tests/test_steopt_rules.py`: p2 equals `aug`, p4 differs, the schedule starts at `aug` and ends at plain Adam).
- MEASURED (700 steps, micro/wt2, 3 paired seeds): `aug_sched` 5.3364 vs `aug` 5.3223 = +0.0140 (se 0.0161),
  a null -- the gradient term pays at a level, not front-loaded. `aug_p3` 6.1021 = +0.7797 (se 0.0128), so
  Adam's `sqrt(v)` is not a free normaliser parameter. Both closed; the plain `aug` form stands.
- Cost paid: 12 runs x ~95 s = 18 min, one GPU job.

### A8 RESULT -- rule + tight boundary stack, confirmed at two rungs (small rung measured)

micro/wt2 700 steps: grad -0.0748, boundary(a 0.5, s 0.05) -0.0872, stacked -0.1535 (se 0.0049).
small/wt2 1335 steps, 2 paired seeds: grad -0.1005 (se 0.0021), boundary -0.1051 (se 0.0008), stacked
**-0.1861 (se 0.0006)**, steps-to-target 1281 -> 871. Additive within 0.02 nats at both rungs, so the two
levers are independent. The narrow width is the effect: a 0.05 amplitude at the default 0.25 width gives
-0.0226 alone / -0.1151 stacked.
Remaining gate before it can alter a shipped artifact: a reference-rung arm (wt2 reference, 1335 steps,
2 seeds) and, if that holds, a full reference retrain with both levers on.

# Part VII -- the thinking axis (wish 4: answer fast, think when it pays, tools when it must)

Target from the user: high accuracy on GSM8K and GSM8K-symbolic at maximum effective speed on every axis
(accuracy, latency, tokens, VRAM), with tool assistance and real `think` behaviour, by RL/GRPO or any
other means. The four named compressions (latent KV, linear-recurrent state, adaptive halt, int8/int4
scratchpad) are placed below by what they can actually move here.

## The honest floor first (measured, not assumed)

The shipped artifact is 29,639,680 parameters trained on TinyStories. Its lm-eval row is chance: piqa
0.545, arc_easy 0.185, winogrande 0.470, lambada acc 0.175 / ppl 2201 at 200 samples (P19.1). A model
that has never seen a number line does not solve `Natalia sold clips`. Two consequences, both load
bearing:

- **GSM8K EM at 29.6M is expected 0.000, and at the 13.5M combo body 0.000.** No compression makes it
  non-zero. The first deliverable is therefore a measured floor plus a harness, not a training run.
- What CAN be non-zero at this size, in order of leverage: (1) the arithmetic is moved out of the model
  into a tool, so the model only has to write an expression; (2) candidates are ranked by a verifier, so
  pass@k coverage is spent instead of pass@1; (3) the body is fine-tuned on synthetic GSM8K-symbolic,
  which is unbounded and free to generate. Each of those is cheap and testable before anything is wired
  into a training loop.

Reference for the ceiling of route (2): Brown et al., arXiv 2407.21787, measure Pythia-160M at 0.27%
GSM8K pass@1 and 57% coverage at 10,000 samples -- search closes PROCEDURAL gaps (a valid trajectory
exists) and cannot create facts. Our body is 5x smaller, so the reachable target is
**GSM8K-symbolic with tool use and a verifier**, and the score to optimise is the
accuracy/latency curve, never accuracy alone.

## Tier 0 -- no GPU, build and measure the floor (this comes first, ~3 h)

- **T22.1 `bench/gsm8k.py`**: harness over `openai/gsm8k` (main + `socratic` not needed) and
  `reasoning-machines/gsm8k-symbolic` if it resolves, else the same questions with symbolic numbers
  substituted by generator. Metrics, all pre-declared before the first run: exact-match (EM) on the
  final number, strict-match, pass@k coverage at k = 1/4/16/64 (temperature 0.8, top-p 0.95),
  tokens per question, seconds per question p50/p90, and EM per token spent. Answer extraction is
  `#### <number>` with a regex, then a numeric compare with 1e-3 tolerance.
  Gate: the harness must reproduce a known-positive before its floor is believed -- self-test on a
  hand-written correct solution set (EM 1.0) and on a shuffled-label copy (EM ~0.0). Trap 78 in a new
  place: a broken extractor reads as a model at chance.
  DONE. Self-test 1.00/0.00. Shipped artifact, 64 questions greedy: EM 0.000, 160 tokens/q, 1.44 s/q.
  Same artifact, 8 samples at temp 0.8: coverage 0.031 (2/64) = chance number coincidence.
  The harness's own first cut read `#### 1,280` as 1.0 -- thousands separators, found by its test.
- **T22.2 tool-assisted decoding**: constrain the output grammar to `EXPR: <python-safe arithmetic>`
  then `ANSWER: <number>`. The tool evaluates EXPR with a whitelist AST (numbers, + - * / **, parens,
  unary minus -- no names, no calls), and the model copies the result. The model never does arithmetic.
  Gate: EM on GSM8K-symbolic must rise by at least 5 points over plain greedy at an equal token budget,
  else the tool route is priced out.
  DONE on synthetic data: `bench/gsm8k.py --tool` turns EM 0.010 into **0.990** on 100 held-out
  questions at the same 48 tokens. Mechanism measured, not assumed: the micro arm's own `EXPR:`
  evaluates to the gold 80/80 while its `ANSWER:` is wrong 80/80. Re-gated on real GSM8K after T22.4:
  the same model scores 0.000 there with the tool on, because six templates do not transfer.
  Remaining work is data shape, not arithmetic: `bench/symbolic_math.py` families are symbolic only.
- **T22.3 verifier-guided selection**: enumerate k candidate expressions (k = 8/32/128) and accept the
  one whose value satisfies the question's own constraints (magnitude/unit/last-line agreement, and
  when available the checker from T13.8). Gate: EM at k=32 must beat greedy EM by 3x, and the cost per
  solved question must stay under 3x greedy tokens.

## Tier 1 -- GPU, proven on practice (short arms first, one job at a time)

- **T22.4 SFT on GSM8K-symbolic with the tool format** (Kaggle, ~1.5 h wall = ~1.5 quota-h of the 12.6 left;
  local pre-check on 200 steps, ~10 min). Not RL: a reward-hacked 13.5M model burns GPU and teaches
  nothing. Data: synthetic, generated locally with exact solutions so no leakage; format is the T22.2
  grammar. Gate: +10 points EM on held-out symbolic questions over T22.1's floor. Keep `--opt rule_grad
  --boundary 0.5 0.05 --int`, because the levers are measured and this is a fine-tune.
- **T22.5 fast-first, think-on-demand** (the user's actual product requirement): two decoders over one
  model -- (a) an immediate answer with no reasoning, emitted when a cheap confidence signal fires
  (top-1 probability of the answer token, or an entropy probe from `trainer/diag.py::pred_stats`);
  (b) the tool/CoT path only when (a) is unconfident. The deliverable is a curve: EM vs mean seconds per
  question, swept by the threshold. Gate: at 90% of full-CoT EM, mean latency must fall by at least 40%.
  This is measurable at ~100 tokens/s here, so it is cheap; do it before any architecture work.

## Tier 2 -- the four compressions, priced by what they can move

Each of these is a real multi-day build. Their ordering is decided by our own measurements, not by their
popularity:

- **T22.9 adaptive halt on the loop we already have** (`ModelCfg.depth` applies one block at several
  depths; measured -42.5% params for +0.019 nats at reference scale, and it is the body of the combo
  shard). A per-token halt head (PonderNet/ACT style, trained with a ponder cost) is ~1 day and is the
  only one of the four that directly serves "3x faster on easy tokens" ON THIS HARDWARE, because our
  decode is launch-bound (T=1 forward 9.37 ms vs T=256 9.14 ms; KV cache gave no speedup at all --
  bench/kv_cache.py). Gate: equal EM at mean loops <= 0.6 of fixed-depth, else it is a curiosity.
  Ordering: after T22.4/T22.5, before any KV work.
- **T22.6 int8/int4 activation scratchpad**: only after a float loop actually helps; the quantised
  scratchpad is a memory-footprint change on top of a path that does not exist yet here. Priced at 1 day
  of kernel work with gates on loop-path VRAM, never on the main path (the main path is already ternary
  and its activation channel is measured).
- **T22.7 MLA-style latent KV**: compresses KV 4-8x. On this box that buys nothing today: we measured a
  naive KV cache at exact 9.5e-07 fidelity and ZERO speedup, because the step is launch-overhead bound
  (docs/GRAVEYARD.md section 6). It pays only with a serving case at batch >= 16 and traces in the
  thousands of tokens. Gate before building: a decode benchmark showing the KV tensor is a measured
  fraction of step time at that batch. Until then: priced, not started.
- **T22.8 linear-recurrent working memory (Mamba/DeltaNet/GLA hybrid)**: replaces O(T) KV with a fixed
  state. This is a new body, i.e. weeks, and every one of our compression results says the body is not
  where the nats are at this size (capacity lives in the FFN; depth sharing is the one architecture
  lever that paid). Gate: needs a task whose accuracy depends on 4k+ token memory, which no current
  benchmark here does. Keep it as the long-horizon item, not the next one.
- **T22.10 RL / GRPO**: last, by construction. It needs a verifier that cannot be gamed, a non-zero
  floor from T22.4, and a decode loop that can afford k rollouts (our decode speed in torch is unpaved:
  the same compiled code measured 227 then 45 tok/s; a hand-written decode loop with fixed buffers is
  the prerequisite, and that is the fused-kernel body of work). Gate: EM gain over SFT at equal samples,
  measured on held-out symbolic questions, two seeds.

## Tier 2b -- three routes past the language-to-expression wall (added after the retrieval floor)

Measured context (`bench/knn_math.py`, `docs/MEASURED.md`): the 4,171 distilled real GSM8K rows hold
3,302 distinct expressions, so parameter-free nearest-neighbour template transfer scores EM 0.015
(top-1) and 0.044 (top-5 oracle) against a 0.012 majority baseline. The 13M symbolic fine-tune scores
0.02 held out, i.e. it is AT the retrieval floor of this data, not under its capacity. A 5.3M model
reaches tool EM 1.000 on the synthetic corpus because that corpus has eight families, i.e. repeated
structure. Therefore the wall is data structure or output-space size, not parameters. These three are
listed in cost order and none of them needs a bigger model.

- **T22.11 candidate enumeration + checker (smallest output space).** Do not generate free-form
  expressions: enumerate a finite set of candidate expression trees over the question's own numbers
  (depth <= 3, the four operators, the k question numbers in order) and let the model RANK or SCORE
  them, then take the argmax. This is T13.8's checker used at decode time. What is needed: the
  enumerator (CPU only, no GPU), the scoring path (one forward pass per candidate, or one pass with
  candidates packed as extra rows), and a held-out protocol on `data/math/gsm8k_eval.jsonl`. Measure
  the parameter-free baseline first: what fraction of held-out questions have their gold expression in
  the candidate set at k = 32/128/512. If coverage is below ~0.2 the route dies before any model work.
  Gate: EM at k=128 must beat greedy generation by 3x at <= 3x tokens (same gate as T22.3, which this
  supersedes for the structured case). Cost: 1 day CPU, then one short GPU arm.
  **MEASURED AND RE-SPECIFIED (`bench/enum_math.py`, 2 min CPU).** Coverage is not the problem: a
  formula of at most 2 nodes over the question's own numbers plus `{0..6,10,12,60,100}` reaches the
  gold value in **91.7%** of 4,171 rows. The problems are size and ambiguity. The candidate set has a
  **median of 4,064 distinct values per row** (400-row uncapped probe: median 4,064, max 14,482), so
  the cap is near the true size and coverage is measured on a near-complete set, and **76.4% of rows
  have a wrong answer reachable in the same set** (each operand +1 recomputed). 22% of hits are
  trivial (the gold equals a number already in the question). Value coverage also overstates
  structural coverage by 2x: only 44.3% of golds are themselves 2 nodes or fewer. Consequence: the
  ranker is the whole problem, and a ranker at this size is a different project from T22.11 as
  written. The gate is therefore unchanged (3x greedy EM at <= 3x tokens) but the first step becomes
  a ranker measurement, not an enumerator: does any cheap scorer (candidate length, agreement with a
  kNN-retrieved template, model log-prob) put the gold answer in its top 8 of 4,064?
  **RANKER MEASURED, ROUTE STILL ALIVE (`bench/enum_rank.py`, 57 s CPU).** Three parameter-free sort
  keys over the same 4,000-wide set, 731 of 800 rows scored: recall@1 / @8 / @32 = knn 0.0123 /
  **0.1341** / **0.3995**, trivial 0.0014 / 0.1395 / 0.3926, plausible 0.0178 / 0.0807 / 0.2298, both
  0.0233 / 0.0903 / 0.3037, random 0.0003 / 0.0023 / 0.0092. So the cheapest possible ranker keeps the
  gold inside 32 candidates for 40% of rows (43x random), and the kill gate (coverage < 0.2) is not
  triggered. knn recall@1 = 0.0123 brackets the independent 0.015 retrieval floor, which is the
  self-check that the ordering is wired right. A perfect ranker of that top 32 would score 0.40 EM
  against the 0.015 greedy floor, so the remaining question is narrow and stated: can any scorer beat
  a one-neighbour heuristic at ordering a 32-wide set (gate: EM at k=32 beats greedy 3x). Removing the
  11 constants shrinks the set to a median of 102 and lifts every ranker (knn 0.0229 / 0.1298 /
  0.5267), so the constants, not the arithmetic, are what make the pool wide.
  **RANK LAW (`bench/enum_rank.py`, free).** The head of these curves is one-parameter: fitting the
  geometric rate `p` at k=32 predicts recall@1 and recall@8 to within 0.012-0.022 absolute for all five
  rankers (knn p 0.0158, trivial 0.0155, plausible 0.0081, both 0.0112, random 0.0003), so rankers
  compare by `p` and the gate can be read at one k. The tail is heavier than geometric when the pool is
  wide (mean rank 228 measured against 63 predicted at 4,000 values; 58 against 43 at 102), and that
  mean rank is the size of the real search problem: the knn ranker concentrates 4,000 values into about
  230 plausible slots. The next step is therefore a log-prob scorer over a few hundred candidates per
  question, not over four thousand.
- **T22.12 repeat the structure in the data (largest data change).** The existing pipeline already
  resamples numbers (`bench/gsm8k_aug.py`, measured: number resampling alone does NOT help, 0.00 held
  out, because the structure is what does not repeat). The untested change is structural paraphrase:
  each annotated real question yields many sentences with the same skeleton and different entities,
  items, containers and units. Sources to price in order: our own generator extended to real-English
  skeletons, then TinyGSM and OpenMathInstruct-2 (50k-2M rows). Gate: held-out EM on
  `data/math/gsm8k_eval.jsonl` above the 0.02 retrieval floor by >= 5 points, at the same 13M rung and
  the same tool. Cost: 1 day to extend the generator or 2 h to fetch and shard an external set, then
  one Kaggle session.
- **T22.13 two-stage parse (structure first, then numbers).** Split the task the way the failure splits
  it: emit the expression over symbols only (already measured to be grammar-perfect, valid 1.00), and
  fill the numbers by a separate, trivially checkable step (the tool already does this). The open
  question this isolates is whether the model can pick the STRUCTURE when it is not also asked to
  reproduce long digit strings. Cheap diagnostic, not a new model: score the same checkpoints with
  digit reproduction removed from the target and see whether held-out structure accuracy moves. Gate:
  structure accuracy on held-out questions above the 0.005 parameter-free level by >= 10 points, else
  the structure itself is not being learned and T22.11/T22.12 are the only routes left. Cost: 2 h, no
  training.
  **MODEL SCORER MEASURED (`bench/enum_score.py`, 11 min GPU).** Teacher-forced log-prob of `EXPR:
  <expr>` orders the same set better than the cheap keys at mid rank and worse at the top: over 122
  rows (mean set 1,295) recall@1/@8/@32 = model 0.0164 / 0.2049 / 0.4508, knn 0.0246 / 0.1311 /
  0.3525, plausible 0.0164 / 0.1393 / 0.4180; pooled to the plausible head of 32 (50 rows) model
  0.0400 / 0.5600, knn 0.0800 / 0.3800. So the model doubles the mid-rank and has no top-1 skill, and
  the gate above (3x greedy EM) needs @1. Verdict: T22.11 as an argmax is CLOSED at this checkpoint;
  the route that survives is T22.3's search-plus-check shape, where the same measurement gives a
  perfect-ranker ceiling of 0.4508 EM at k=32 against the 0.015 floor. Not to be retried at this size
  without a scorer that differs by more than a forward pass over the enumerated strings.


Ordering among the three: T22.13 first (2 h, pure diagnostic, decides whether structure is learnable
here at all), then T22.11 (coverage is a CPU measurement that can kill it in an hour), then T22.12
(the most expensive and the only one that changes the corpus).

## Order of spending

1. T22.1 floor + harness (CPU, 3 h). Its number decides whether anything downstream is worth a GPU-hour.
2. T22.2 tool + T22.3 verifier (CPU, 2-3 h). Cheapest route to non-zero EM.
3. T22.4 SFT on Kaggle (1.5 h wall) -- only if 1 and 2 show a non-zero floor.
4. T22.5 fast-first curve (local GPU, 1 h).
5. T22.13 structure diagnostic (2 h, no training), then T22.11 candidate coverage (1 h CPU) and
   T22.12 data repetition (1 day + one Kaggle session) as coverage and diagnostics allow.
6. T22.9 halt gate (1 day build, short GPU arms).
7. T22.6, then T22.7 behind its gate, then T22.8 (weeks), then T22.10 once decode is hand-written.

Every gate above is pre-declared, every result goes to `docs/MEASURED.md` with its protocol, and a term
that fails its gate is retired in writing in `docs/GRAVEYARD.md` rather than retried.
  **ENUMERATOR PRICED (`bench/enum_real.py`, CPU).** Real solutions are deep: median 7 nodes, 0.112 of
  4,171 golds are <= 3 nodes, 0.677 <= 7. Cheapest-possible search over the question's own numbers
  reaches 0.146 / 0.562 / 0.771 of golds at depth 1 / 2 / 3 with median candidate sets 21 / 910 /
  2,016,922. So the depth where pure search becomes unaffordable (2M values) is the depth where it
  would finally start to matter, and a quarter of questions stay out of reach at depth 3. T22.12
  (repeat the structure in the data) is therefore the only route left in this family.
  **VRAM IDENTITY MEASURED (`bench/vram_law.py`).** Peak = 12.1 B/param + 65.0 B per activation element + 15.9 B per logit + 20 MiB, leave-one-out 18.3 MiB over 10 plain arms up to 70.4M params (0.6%). The 147M endpoint (d 1024, 11 layers, context 512) predicts 2,567 / 3,409 / 5,094 MiB at global batch 2 / 4 / 8 against 3,600 MiB usable, so it trains without checkpointing only at batch 4, which costs about 0.05 nats at a fixed token budget; checkpointing saves 960 MiB at reference scale and buys the batch back in speed rather than quality.
  **TOKENS LAW MEASURED (`bench/tokens_law.py`).** `nats(D) = 0.6134 + 2.4417 * D^-0.1514` (D in millions) on the reference rung, leave-one-out 0.018 nats above 82M tokens; a doubling is worth -0.128 at 100M and -0.103 at 400M. The LR anneal sits off this curve and is worth 0.120 nats at 368M - larger than the whole lever stack (0.11). Consequence: epoch 2 on the shipped 385M-token run is a ~0.10 nats prediction (12 h local, ~2 h Kaggle), the cheapest remaining change that alters the artefact. Three points cannot identify a saturation law (LOO 0.17), so any new arm needs five points over 4x in D.
  **TIME IDENTITY MEASURED (`bench/speed_law.py`).** Two lines, one per arithmetic. fp32 torch: ms/step = 0.483 per G-MAC + 10.02 per k-token + 15 (leave-one-out 31.8 ms over nine arms 5.3M-70.4M params). Integer recipe (dp4a + QAT + boundary): 0.233 per G-MAC + 1.26 + 92.7, i.e. 0.485 of the fp32 slope and an intercept that is entirely quantiser launches (37% of a reference step) - the fused-kernel lever, priced. The 147M endpoint costs 14.5 days for 3.0B tokens on fp32 but 8.4 days on the integer recipe at batch 4. A real run measures 1.73x the harness step (determinism 22%, `rule_grad` 10%, loop 5%), so T3.1 = attribute and reclaim that 1.73x before any new kernel: it is the largest local speed lever left and it changes nothing the model learns.

# Part VIII -- third suggestion set, triaged against the measurements already in hand

Thirteen items arrived in three groups (zero-byte training algorithms, architecture, inference and
math). Each is placed below as ALREADY CLOSED (with the number that closed it, so it is not bought
twice), CHEAP (under an hour of GPU), or PRICED (hours), and every open one carries a pre-declared
gate. The general rule of this plan applies unchanged: a term that fails its gate is retired in
`docs/GRAVEYARD.md`, not retried with another seed.

## A. Training algorithms that cost zero export bytes

| item | status | the number | cost | gate |
|---|---|---|---|---|
| MTP (predict t+2, t+3, delete at export) | **CLOSED, do not re-run** | micro/wt2 700 steps, paired seeds 0-2: base 5.5456 vs mtp (lambda 0.3) 7.5955 = **+2.0499** (sd 0.3074); lambda 0.1 also worse (+0.6792). +10.6% params, +12.5% compute | - | - |
| EMA / SWA over the last 10% of masters | OPEN, no code | - | 40 min | paired <= -0.005 nats, exported and scored, not read from the trainer's own val |
| LayerDrop / stochastic depth, p 0.05-0.10 annealed to 0 | OPEN, no code | - | 1 h build + 2 x 20 min | paired <= -0.02 at the small rung; step time reported separately |
| Self-distillation from the champion | **CLOSED at equal size** | T2.3: soft student +0.0355. Nothing transferred | - | - |
| Curriculum: first 25% at seq 128 for faster steps | **FALSIFIED as a speed claim** | seq sweep at equal tokens: ctx 128 b32 9,661 tok/s vs ctx 256 b16 9,973 vs ctx 512 b8 9,634. Short context is not faster here | - | - |
| Curriculum: difficulty ordering / entropy warmup | OPEN as A11 (unrun) | late `p_ent` correlates with the arm delta at r +0.945 (p 0.001, n=10 policies) | 1 h build + 2 arms | paired <= -0.02 at the small rung |

**EMA is the one worth buying first.** The reason is arithmetic, not fashion: the ternary grid is
23.4x coarser than the smallest weight change that helps (`docs/MATH.md` tier-0 row 0.18), so the
sign of every coordinate is decided by late-step jitter, and averaging the masters before
`quantize_ternary` is the only zero-byte operation that touches that decision. One trap: the fp32
masters of a ternary-QAT model are not deployable on their own (they score ~7 nats, trap 59), so the
arm must average masters and then re-quantise, never score the average directly.

**LayerDrop interacts with depth sharing.** The champion shape already applies 4 unique blocks twice
(`layers=4, depth=8`), so "skip a residual block" means something different than it does on 8 unique
blocks. Run it on the plain 8-block arm only, and do not stack the two without a separate control.

## B. Architecture

| item | status | cost | gate |
|---|---|---|---|
| SubLN (RMSNorm before `W_o` and `W_down`) | OPEN, no code | 45 min build + 2 x 20 min | paired <= -0.02 at the RMSNorm budget |
| RoPE + YaRN / NTK scaling | OPEN as T2.5, unchanged | 2 h build + 1 arm | 1024-window prose distinct-5 must clear 0.90, and no loss regression at 512 |
| Differential attention (two softmaxes, lambda) | OPEN, no code | 2 h build + 2 x 20 min | paired <= -0.02 at the small rung |
| Gated attention output (sigmoid, rank 16) | OPEN, no code | 1 h build + 2 x 20 min | paired <= -0.02 at the small rung |
| Cross-layer KV sharing (share K/V over block pairs) | OPEN, no code | 2 h build + 1 arm | bytes halve at <= +0.005 nats |

Two calibration notes, both measured, that set expectations:

- **SubLN's headroom is small here.** The activation quantiser is already 2.9% relative L2 at the head
  (`_tmp/hstats.py`) and int8 KV survives 10.7% K/V error at +0.000033 nats; the cost curve is
  quadratic in logit drift with the knee between 10% and 24%. A variance fix therefore has to move
  something other than quantiser error to beat the gate.
- **KV sharing is a bytes lever, not a speed lever.** Decode is launch-overhead bound (T=1 9.366 ms
  against T=256 9.137 ms), so halving KV bytes changes nothing about generation speed on this box. It
  pays only for long-context batched decoding, which is the same place int8 KV pays.

## C. Inference, post-training, math

| item | status | cost | gate |
|---|---|---|---|
| Asymmetric K8 / V4 KV quantisation | OPEN, 3-line change | 20 min | <= +0.005 nats against kv8, bytes 1,088 -> 816 per token per layer |
| Self-speculative decoding (draft on layers 0-3, verify with 8) | PRICED, predicted null | 3 h | 1.5x tokens/s at identical output; not worth starting before a hand-written decode loop exists |
| TinyGSM / MetaMathQA warm start + GRPO with a calculator reward | PARTIALLY FALSIFIED, one shape open | 2 h wiring + one Kaggle session | held-out EM > 0.045 (3x the 0.015 floor) with no in-domain gain unless held-out gain moves too |

- **Asymmetric K/V is the cheapest item in this whole part.** `bench/kv_int8.py::QuantKV` takes one
  `levels` for both sides, so it needs `levels_k` / `levels_v`. The shipped ladder already brackets the
  answer: kv8 +0.000033, kv4 +0.002729, so K8/V4 must land between them, and the measurement itself is
  the check that K is the sensitive side rather than V.
- **Self-speculative decoding is priced against a measured wall, not a guessed one.** A draft pass on
  4 layers still pays ~6 ms of kernel launches (the step is launch bound, not FLOP bound), so the
  accept rate would have to carry the whole 1.5x. The 1.5-1.9x in the suggestion assumes a decode loop
  whose cost is arithmetic; ours is not, until the fused step exists.
- **The GRPO route is narrowed, not dead.** Warm-starting the 29.6M English checkpoint on real GSM8K
  tool grammar already failed (0.000 EM, it recites and fabricates), and distil-to-math did not
  transfer at 13-17M tokens. What has never been tried is a reward computed by the calculator over the
  model's own `EXPR:` on the tool grammar, which is exactly the search-plus-check shape the
  enumeration work leaves standing (its own `EXPR` evaluated to gold 80/80 on the synthetic arm). The
  verifier is `bench/symbolic_math.py::evaluate`; the gate is held-out EM, never in-domain EM.

## Order of spending in this part

1. Asymmetric K8/V4 (20 min, CPU-side change plus one GPU arm). Cheapest real number in the part.
2. EMA over the last 10% of masters (40 min). The only zero-byte item with an arithmetic reason.
3. Gated attention output (1 h build + 40 min). Cheapest quality candidate in group B.
4. SubLN (45 min + 40 min), on the RMSNorm budget so it answers the same question that arm did.
5. GRPO reward wiring (2 h) before any GPU spend, because the gate is held-out EM and the corpus is
   already built.
6. KV sharing (2 h) and differential attention (2 h) last among the architecture items.
7. LayerDrop only on the plain 8-block arm. Self-speculative decoding only after a hand-written
   decode loop exists, which is the same body of work as the fused transformer step.

## D. Corrections and twists on the three closed items (checked, not accepted as given)

**1. Cross-capacity distillation is blocked by the tokenizer, not by the idea.**
The suggestion proposes a 160M FP16 teacher into the 26M ternary student, and flags the tokenizer
caveat. Measured: Pythia-160M carries `vocab_size 50304` (`data/hf/pythia-160m/config.json`) against
our `8192` (`data/tokenizer/ts8k.model`). Logit-level distillation is therefore undefined, because a
teacher distribution over 50,304 rows cannot be compared with a student distribution over 8,192. The
only same-vocabulary teacher that exists is our own 29.6M model, which is the equal-size arm already
measured at +0.0355.
Two routes remain, both priced and neither started:
- **Text-level (sequence) distillation**, which is vocabulary-agnostic: sample from the teacher with
  its own tokenizer, train the student on the resulting text with ours. Price: one generation probe to
  measure tok/s for a 160M fp32 model on this 4 GB card (20 min, no training), then the corpus build.
  Gate: paired <= -0.02 nats at the small rung against the same-token budget from real text; a
  teacher's text that is less diverse than TinyStories cannot beat TinyStories.
- **A larger in-house FP32 teacher on our tokenizer.** The capacity screen's 66M arm was not saved,
  so this costs one full arm before any distillation spend. Gate: the teacher must first beat 1.5050
  nats by more than 0.05, or it has nothing to teach.

**2. Short-sequence warmup is dead as a speed lever, permanently.** Confirmed and the reason
recorded: at T <= 512 the quadratic attention term is small next to the linear GEMMs and the 1,095
launches per step, and the seq sweep at equal tokens shows ctx 128 b32 = 9,661 tok/s against ctx 256
b16 = 9,973. No further seq-128 experiment is worth GPU time on this card; it stays in the graveyard
as a launch-bound result, not a corpus result.

**3. MTP: two of the three proposed mechanisms do not apply to our arm, and the third is testable.**
- *"Missing MTP transformer block, raw linear head on h_t"* -- **falsified by our own implementation.**
  `ModelCfg.mtp` adds a full extra `Block` fed by the trunk output and predicts t+2 through the same
  tied head (`docs/MEASURED.md`), which is the same shape Gloeckle et al. use ("n separate
  transformer-layer heads"). So this is not the cause. The published threshold is also wider than the
  suggestion states: the paper's own summary is that multi-token models underperform next-token
  baselines below roughly 1-3B parameters, studied over 300M-13B (Gloeckle et al., ICML 2024).
- *"Noisy t+2 gradients overwhelm the clean t+1 signal"* -- **supported by our own data**: the penalty
  is monotone in the auxiliary weight, +0.6792 at lambda 0.1 against +2.0499 at lambda 0.3 (micro,
  wt2, 700 steps, 3 paired seeds). Monotone in lambda is what gradient interference predicts and what a
  capacity collision alone does not.
- *"Capacity collision at micro scale, so it may flip sign at scale"* -- **testable for 32 minutes**:
  two reference-rung arms on wt2 (3 epochs, 16 min each, gate 0.05 per arm). Gate for the idea to
  survive: the reference-rung MTP penalty must be **below +0.5 nats**, i.e. a 4x shrink like the one
  depth sharing showed between rungs. Our largest rung is 29.6M, still well below the published
  threshold, so the honest expectation is that the gate fails; the run is worth its 32 minutes only
  because a 4x shrink would make a 1B-scale retrain argument, and it is the only claim in this set
  that the local card can settle.

## Part IX -- Math methodology: the inverse problem, and why a null here is not a null there

Written after the user's correction (2026-11-26): math here was used almost only as LOO/LOA
validation, and a tool was dropped after a single null on a single database. Two things were wrong
with that. LOO and LOA are checks on an instrument, not the objective; and one null in a database
where the knobs were not even recorded is not evidence against the package.

### IX.0 The two objectives, stated separately

- **A. Forward prediction.** From the first K steps plus telemetry, predict a full-run metric (delta
  nats, seconds, peak MiB). Validation = leave-one-run-out / leave-one-arm-out MAE. Built:
  `bench/tel_mine.py`, `bench/advisor.py`, `bench/windows.py`, `bench/trajectory.py`.
- **B. The inverse problem, end of the road.** Given a target, return the knob vector without
  training it: **"train once, get the parameters you want"**, plus an accurate prediction of the
  metric at that knob vector. Validation = the recovered optimum against the measured best, and the
  regret of one confirming run.

Every package below is assigned to A, B, or both, with one named job, one positive control and one
numeric gate. A method is never judged outside the role it was assigned.

### IX.1 The blocking gap: the databases do not store the knobs

Measured this session. Every banked arm database stores outcomes and telemetry only --
`label, rule, seed, val, curve, diag, sec` in `logs/diag_gym_all.json` (36 runs),
`logs/diag_gym_tel{,2,3}.json`, `logs/diag_sweep.json` (20 rows) and `logs/ctrl*.json`. Full knob
vectors exist only in `logs/controls.json` (71 entries, `bench/control_cache.py::KEY_FIELDS`).

An inverse problem with no design matrix is not posed. That, and not the choice of finder, is why
roughly 170 banked runs have produced no knob law. The earlier "telemetry closed" verdicts were
tests of the forward instrument against a target the knobs never entered.

**T23.1 ArmRecord (the fix).** One record per run, written by every bench that trains:

- knobs: `rung, train, steps, batch, seq, seed, rule, qat_on, thresh, lr_scale, grad_c, grad_b,
  boundary (a, s, kind), diag_every, band, deterministic, sketch_k, acts`
- dims, derived from the rung rather than trusted from the label: `params, d, layers, depth, ffn,
  heads, n_kv, ctx, vocab`
- targets: `val, sec, tok_per_s, peak_mib, final_train_loss`
- features: the existing `bench/advisor.py::diag_summary` block plus the curve summary

Storage: `logs/arms.jsonl`, one line per run, schema versioned. Historical rows are back-filled by
parsing labels only where unambiguous and marked `inferred: true`. **Inferred rows may train a
surrogate; they may never support a published law.**

### IX.2 Telemetry extension (descriptor channels)

The 129 measured channels describe how a run went; they do not describe what was being asked. Add
descriptor channels so one matrix carries both: standardised knobs and dims as `x1..xk`. Add four
measured channels that the inverse problem needs and that cost one extra pass per diag step
(~9 ms at micro):

- `grad_noise` -- cosine spread between gradients of three micro-batches at the same step. The
  quantity that separates "this knob changed the signal" from "this knob changed the noise".
- `k_lr_min` -- the step at which the lr reaches `min_lr_frac`, so the schedule is a feature.
- `t_plateau` -- piecewise-linear breakpoint of the loss curve (`ruptures`), a knob-sensitive scalar.
- `tok_per_s` per diag step, so throughput is a target and not only a log line.

### IX.3 Method assignment: one job, one control, one gate each

| package | assigned job | positive control | gate |
|---|---|---|---|
| `lightgbm` | global surrogate `delta ~ knobs + early curve`; the workhorse for B | synthetic delta = known quadratic in (c, a) | MAE <= 0.008 nats (harness floor) and correct sign on 8 of 8 held-out knob values |
| `interpret` (EBM) | glassbox additive per-knob effect; answers "which knob dominates" | same synthetic, must recover the injected knob's shape | rank corr of partial effect vs injected >= 0.9 |
| `pygam` | additive GAM with monotone constraints on lr and c; the only model worth trusting off-grid | injected monotone law | off-grid MAE <= 1.5x on-grid MAE |
| `shap` | per-run attribution of a delta to knobs, for reporting only, never for a law | shuffled labels give ~0 mean absolute attribution | no gate; used only inside a report |
| `pysr`, `gplearn` | symbolic law on the surrogate residual -- the only route to an extrapolating rule, and the route that produced `aug` | drop-and-recover a known 2-term law | R2 >= 0.95 on held-out knob values |
| `imodels` (RuleFit, FIGS) | human-readable thresholds on knobs: "boundary s below X is safe" | injected step in one knob | the rule is found with its threshold within one grid step |
| `mlxtend` | knob co-occurrence; settles additive versus interaction (does `a` only pay when `s` is small) | one planted interaction | lift > 1.5 on the planted pair and not on the others |
| `stumpy` | curve motif/discord as a *feature* and a regime detector; already ranks arms (rho -0.944 at n=36), so reuse instead of retiring | injected bump | discord found at the injected index |
| `ruptures` | change point and piecewise-linear fit of the curve, giving `t_plateau` | synthetic 2-segment curve with known break | breakpoint within 3 steps |
| `tsfresh` | feature bank over the 28-point curve, then *selection*; the 200-dim raw failure says select, never dump | shuffled target | the selected set contains the injected feature |
| `hdbscan`, `umap-learn` | archetypes in KNOB space: which knob families behave alike. Previously tested only as an arm classifier, which is not its job | three planted clusters in knob space | ARI >= 0.6 on the planted clusters |
| `causal-learn`, `dowhy` | we own real interventions (batch 8 vs 16, rule, lr, boundary s), so knobs -> delta is identifiable by design; `dowhy` refuters (placebo treatment, random cause, subset) are the missing check on every causal claim | injected cause plus a placebo knob | refuters pass and the placebo is rejected |
| `statsmodels` | OLS with interactions plus Wald tests on collected data, and the honest interval on every knob effect | known coefficients | coefficients recovered inside their CI |

### IX.4 The "train once" pipeline, staged with costs

- **S1 design matrix** -- `logs/arms.jsonl` from all existing logs plus the new records. CPU, ~1 h, no GPU.
- **S2 surrogate + three holdouts** -- lightgbm/EBM/pygam family, leave-one-run-out, leave-one-arm-out,
  leave-one-KNOB-VALUE-out. CPU, ~1 h.
- **S3 symbolic law** -- `pysr`/`gplearn` on the surrogate residual, with the symmetric self-test.
  CPU, ~2 h.
- **S4 knob-space optimisation** -- maximise the surrogate over the knob box (`scipy.optimize.
  differential_evolution`), objective `delta nats + lambda * seconds`, returning a Pareto set rather
  than one point. CPU, ~30 min.
- **S5 one confirming run** -- a single GPU arm at the proposed setting, cost quoted before it starts.

Gates for the pipeline as a whole: the confirming run lands within **0.02 nats** of the surrogate's
prediction and within **0.02** of the best measured setting. If the surrogate proposes a setting the
grid never visited, that setting must beat the best visited setting by **>= 0.02 nats**, or the
extrapolation claim is withdrawn and the Pareto point is reported as interpolation only.

### IX.5 Validation rules that replace LOO-everywhere

- **Three holdouts, in increasing severity**: leave-one-RUN-out (does the instrument work),
  leave-one-ARM-out (does it generalise across configs), leave-one-KNOB-VALUE-out (does it
  extrapolate). A tool that passes only the first has learned the arm, which is exactly what the
  RuleFit result showed.
- **A positive control per task**, built from a known law with the real feature shapes and real noise.
  A null whose control failed is a void result, not a negative.
- **Retirement rule.** A package is retired only after it fails on its assigned task, with its control
  passing, twice. One null in a database without knobs is not evidence against the package.
- **Seed rule.** Two seeds minimum for any recomputed metric; three when the effect is within one
  gate width (measured: one seed makes the wrong call 6.7% of the time near the threshold).

### IX.6 What math discovery has to produce

- **D1** a knob law whose extrapolation was tested one grid step off the data.
- **D2** a metric predictor at or below the 0.008-nat harness floor at K=200.
- **D3** a Pareto front over (nats, seconds, MiB), each point one confirming run away.

### IX.7 Status (what of this has landed)

- **S1 DONE** -- `bench/knob_table.py` + `logs/arms.jsonl`; the sweep tables added 64 rows, 227 in
  total, 156 with a val. Full knob vectors are recorded, which is what the banked design matrix
  lacked.
- **S2 DONE, FAIL** -- `bench/knob_fit.py` beats the baseline on leave-one-run-out (0.2123 vs 0.2970)
  and on leaving out an unseen `a` (0.0976 -> 0.0995) but still misses the 0.008-nat gate; positive
  control passes, so the fail is valid. Reason, in one number: the gate needs **11 rows per knob
  value** at seed noise 0.0092 and the banked matrix holds 2.
- **The dense-sweep route DONE, and it is the one that works.** `bench/knob_sweep.py` runs a designed
  Latin-hypercube table; `bench/knob_law.py` reads it with a quadratic, a GAM, a tree and PySR under
  leave-one-POINT-out, gated by a synthetic surface with a known interior optimum.
  - One knob priced exactly (`a`): linear, leave-one-point-out MAE 0.0062-0.0063, PASS.
  - Two knobs: **the surface is a plane**, `loss = 5.5211 - 0.0732*a + 0.2199*s`, residual sd 0.0096
    at a seed gap of 0.0084; `t(a) -7.17`, `t(s) +6.93`; each knob worth ~0.062 nats over its
    measured range. The width `s` had never been priced and ships as a hardcoded 0.05.
  - Guard added after a wasted 32-arm table: `check_live` refuses a knob the chosen rule ignores, and
    `boundary_ok` refuses `a > 1` before any point is paid for.
- **Still open**: S3 (symbolic law over the residual), S4 (Pareto over the box), S5 (one confirming
  run at the plane's corner). And the amplitude slope does not reproduce between two tables of the
  same protocol (-0.1290 vs -0.0732), so S4's objective must be fitted on the enlarged matrix, not on
  one table.

### IX.8 The setting the surface proposes, and what it must survive

Fitted on the 64 boundary arms (`loss = 5.5343 - 0.1013*a + 0.2339*s`, resid sd 0.0116) the corner of
the measured box is `a = 1.0, s = 0.014`, and the shipped lever stack sits at `(0.5, 0.05)`. The
predicted gain of moving to the corner, at the 500-step micro protocol where it was fitted, is
**0.053 nats** (0.05 from `a`, 0.008 from `s`).

**The amplitude alone is the lever; the width only acts through it.** Refitting the same 16 points with
an interaction gives `val = 5.5487 - 0.1130*a + 0.0163*s + 0.2937*a*s` (t(a) -6.33, t(s) +0.19 null,
t(a*s) +2.54, residual sd 0.0077 below the 0.0084 seed gap), so the additive plane's `+0.22*s` was the
interaction under another name and the width's real cost is `0.016 + 0.294*a` per unit. Confirmation
arms must therefore vary `a` at fixed `s` rather than treating `s` as an independent knob, which is what
`logs/knob_sweep_s_confirm.json` (a=0.9, s 0.01/0.02/0.05/0.20) and `logs/knob_sweep_gain.json` (three
equal-`G` pairs plus one high-`G` control) do.

**The corner is falsified, and the surface is one hump in one scalar.** A 700-step a-curve
(`logs/knob_sweep_a_curve.json`) falls monotonically to `a = 0.9` (5.2591) and then rises **0.204
nats at `a = 1.0`** (5.4633); the cliff table puts the optimum at `a = 0.95` (5.2495). Read against
the amplification `G` from `bench/qat_guard.py::boundary_gain`, every 700-step arm from three tables
lands on one curve with an optimum between `G` 11 and 16 and a cliff above 21, and `rule=grad` is
0.03 better than adam at the same `G`. The three equal-`G` arms agree to 0.0165 (2x the seed gap),
so near the optimum one scalar orders the arms; it is not exact (a 0.05 spread at fixed `G` in the
steep left of the box, interaction `t(a*s) +2.54`).

**What the confirmations changed.** Under the shipped rule, `s = 0.05` beats `s = 0.02` by 0.027 and
`s = 0.01` by 0.041, because both narrower widths push `a = 0.9` past the optimum `G`; so the plane's
"smaller `s` is better" was an artefact of staying on the low side of the hump. `grad_c` is a dead
knob under `rule=grad` in 0..0.5 (`t -0.25`, interaction `t -0.99`, 32 arms): the 0.03-0.08 nats the
cross-rule matrix gave it was the boundary moving with it. The `a` ordering and the cliff are
identical at 200, 500 and 700 steps on a matched protocol, so there is no horizon drift to anneal.

At the wt2 small rung (1,335 steps, 2 seeds) `a=0.95` measures -0.1219 (se 0.0181) against -0.1051
(se 0.0008) for `a=0.5`: 0.017 better, inside one se, so the micro ordering does not invert at 180x
the parameters. **The setting that survives is `(a 0.95, s 0.05)`**, and the adoption test is the
TinyStories small arm already running: `logs/a_ts_small.json`, `(a 0.5, 0.95)` x 2 seeds x 3,000
steps, cached adam control 2.2191.
- **D4** for every formula: its domain of validity, stated. Extrapolation outside that domain is a
  claim, not a result.

### IX.9 Where the compute goes while the Kaggle quota is exhausted until Monday

CPU only, and it is the right phase for it: T23.1 design matrix from every existing log, T23.2
S2/S3, T23.3 the positive-control suite for all thirteen packages (this alone decides which tools
were wrongly retired). GPU later, one arm at a time and only on request: the S5 confirming runs,
MTP at the reference rung (32 min), asymmetric K8/V4 (20 min).

**T23.3 DONE** (`bench/tool_controls.py`, `logs/tool_controls.json`, 489 s of a 900 s budget it
computes and refuses to exceed). Power per effect shape, 8 seeds, 19 permutations: ridge 0.00 on an
interaction while 1.00 on a linear effect, ridge+products 0.88/0.88, kernel ridge 0.62 interaction
and 0.00 linear. So the tools are not ranked by quality but by shape, and every earlier ridge null
is evidence against ADDITIVE relations only. `bench/tel_pairs.py` then re-asked the telemetry
question with 28 products over eight pre-declared aggregates: leave-one-ARM-out additive 0.0806 best
against 0.0914 for the best pairwise model, so that blind spot was hiding no channel and the ceiling
there is the number of arms. RuleFit is excluded on price (8.47 s per fit = 93 min at the resolution
that can resolve p <= 0.05), not on quality.

## Part X -- MegaAlgo: one recipe from the measured levers, and the corner audit (m18512)

The user's request (m18512) has two halves: (a) derive as many closed forms as the training process
admits, then (b) build one "MegaAlgo" that improves **every** axis -- speed, nats, training VRAM,
artifact bytes -- on the current stack, and (c) treat the stack itself as the object to examine, so that
corners which cost nothing get cut ("we can remove somewhere on square root without losing anything").

Nothing in Part X is new behaviour. Every lever in X.1 is already measured and every number has its
protocol in `docs/MEASURED.md`; the part is a composition order, an inventory of what is NOT yet in the
recipe, and the audit in X.3 that decided which algebraic corners are free.

### X.1 The recipe, in the order the levers were measured

| axis | lever | measured gain / cost | state |
|---|---|---|---|
| nats | update rule `aug` (`u = (mh + c*g)/(sqrt(vh) + 1e-8)`, c=0.1119) | -0.0851 micro/wt2, -0.0896 wt2 small, -0.1035 wt2 reference | ships |
| speed | fused rule kernel `trainer/csrc/rule_step.cu` | step 280.8 -> 204.3 ms (1.37x), launches 5,488 -> 1,095 | ships |
| nats | GQA `n_kv=2` | -0.0114 TinyStories small, -12.5% params, 0-1.5% step | ships |
| params | depth sharing `layers=4, depth=8` (loop4) | -42.5% params, -11% step, +0.0191 nats at reference | candidate |
| nats | boundary `(a, s)` direction change | -0.0861 TinyStories small at a=0.5; a=0.95 DIVERGES there | a=0.5 only |
| speed | int8 path (`--int`) | 2x tokens/s, head cache keyed on the fused-kernel epoch | ships |
| VRAM | activation checkpointing | 2,078 -> 952 MiB (-54%), 429 -> 565 ms | optional |
| bytes | ternary codes + fitted scales | 7.451 MiB free; -0.0091 nats (rank-2 delta) or -0.0205 (scales) | user decision |
| bytes | int8 embedding + int8 positional table | 12.68 -> 8.86 MiB for 0.0001 nats at reference | ships |
| nats | batch 8, never 16 | +0.083 nats at equal tokens for global 16 | rule T3.0 |
| nats | determinism off | -0.0115 level shift, no quality claim | cache key only |

Composition order that keeps the walls equal: rule + fused kernel first (both walls drop together),
then `--int` (drops the GPU wall, CPU wall unchanged), then checkpointing only if VRAM is the binding
constraint. Depth sharing is the one lever that changes the artifact, so it is a ship decision, not a
speed decision.

Still missing from the recipe, in cost order: `torch.compile` on the float path only (1.155x, rejected on
the int path at 1.53x slower); a hand-written decode loop with fixed buffers (the only decode speed path
that measured stable); a fused transformer step with attention backward (~1,500 lines, 1.23-1.61x
headroom, the only remaining large speed lever).

### X.2 What "improve everything" can and cannot mean

The four axes are not independent, and the measurements say which pairs trade:

- VRAM <-> speed is the only true trade measured (checkpointing: -54% VRAM for +32% step).
- bytes <-> nats is nearly free down to 8-bit tables and then stops (4-bit embedding +0.0120 nats,
  3-bit +0.0759, 2-bit +2.9009).
- params <-> nats is favourable for depth sharing at reference scale and unfavourable for width.
- speed <-> nats has one free win (the rule), one free win (the fused kernel), and then nothing: the
  step is at 90% of what cuBLAS fp32 reaches on this card, and both walls are equal.

So MegaAlgo improves every axis except in the two places where the measurements say an axis must be
paid for, and the recipe states the price rather than hiding it.

### X.3 The corner audit: which algebraic simplifications are free

`bench/exact_simplify.py` evaluates each candidate pair on the 921,600 real coordinates of
`data/ste_dump.npz` and grades it EXACT (<= 2 float64 ulp), FREE (an exact identity, reordered under
float32), or PRICED (a measured error). Run: `python -m bench.exact_simplify`.

| case | result |
|---|---|
| E1 normaliser from `mean(g)` instead of `mean(k)` | EXACT (1.0 ulp) |
| E2 bias corrections fold into one scalar per step | FREE (rel 4.6e-12, 5 orders under float32 eps) |
| E3 the bump radius IS `abs(w/gamma)` | EXACT (0.0 ulp) -- applied in `trainer/qat.py` |
| E4 drop `(g/b)^2` under the sqrt | **PRICED, rejected**: free for 0.28% of coords, >1% error for 47.2% |
| E5 first-order sqrt expansion `sqrt(v)(1+q/2v)` | PRICED: `q/v` is unbounded where `v -> 0` |
| E6 triangular bump instead of gaussian | PRICED: max abs diff 0.318 (only 3.5e-5 of coords exceed 1e-2) |

The square-root corner the user asked about is E4 and E5, and both are rejected by measurement: the
`(g/b)^2` term is exactly the term that carries the rule's direction, and `v` reaches zero often enough
that no expansion in `q/v` exists uniformly. E2 is the free win instead: the fused kernel should not
divide by `(1-b1^t)` and `(1-b2^t)` per element at all, because both fold into one scalar multiplied
into the step size.

### X.4 The formula program: what is left, and what shape of answer is possible

`docs/MATH.md` separates what is counted from what is measured. The remaining derivations, with the
reason each is still open:

1. A rank-1 law for the loss surface in the boundary knobs. Measured: one hump in
   `G = (1+a)/(1+a(2p-1))`, optimum 11-16, cliff above ~21. Open: why the hump sits exactly there (the
   pole at `a=1` explains the cliff, not the interior optimum).
2. `p` as a function of training time. Measured: `p(s)` is stable to 3 decimals inside a run at fixed
   width. Open: the law by which a corpus sets `p`, which is what makes `a=0.95` safe on wt2 and
   divergent on TinyStories.
3. A pricing law for a perturbation that does not need an HVP. Measured: the quadratic form is exact to
   4e-03, and CG-Newton on it is 40x mispriced -- so the instrument prices, it does not search.
4. The one that would change what ships: a zero-byte repair finer than `gamma`. Closed by arithmetic
   (grid 23.4x too coarse), so only bytes can buy it.

Each is a derivation attempt, not a run; the cost is CPU time and the gate is "does it predict a number
already measured, better than the ridge".

### X.5 Muon, second pass (m18633): the coefficient triple and the step count are one object

v1 verdict stood: -0.1877 nats (sd 0.0027) at equal STEPS, 23% slower per step, tie at equal WALL CLOCK.
Second pass splits "can it be improved" into two measurable halves and prices both.

**Free maths first (`bench/ns_poly.py`, cost: seconds of CPU).** Per singular value the Newton-Schulz step is
`f(s) = a s + b s^3 + c s^5`, so quality depends on `(a, b, c)` AND the step count together. Stock
(3.4445, -4.7750, 2.0315): band 0.9656 / 0.8816 / 0.5999 / 0.3182 / 0.3182 at 1..5 steps - the fifth
iteration is dead. Refit per step count: 4 steps 0.1206, 5 steps 0.0290, and 61% of directions land within 1%
of a unit singular value against 2% for stock. A four-step refit therefore costs 80% of the stock five-step
chain and is 2.6x tighter. Dropping the quintic term (2 matmuls/iteration) needs a sign-flipped `a` and stalls
at band 0.6281, so that cheaper family is closed.

**Equal-wall-clock table (`bench/muon2.py`, ~45 min GPU, micro/wt2, 240 s per arm-seed).** Arms: `adam`,
`muon_stock5`, `muon_refit4`, `muon_refit5`, `muon_refit5_half`. Reported as nats at the same number of seconds,
because that is the axis v1 tied on.

**Fusion is not the lever.** The NS chain is 5 x (3 matmuls) per 2-D weight = 170 kernels, but the fused rule
kernel already showed launch count is not the wall: `train_step` is 204 ms with GPU-busy 196 and CPU-busy 197,
and the cost of NS is arithmetic, not launches. A batched cuBLAS call would save the launch count and none of
the MACs. What changes the arithmetic is the refit (fewer, better iterations), which is why it is the arm that
matters.
