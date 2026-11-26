# Graveyard: every closed path, the number that closed it, and where a second angle exists

Rule for reading this file: an entry is dead only in the form that was measured. The
"angle" column holds the one re-try that the measurement does not rule out; where it says
none, the number closed the whole family and a re-run would be a waste of GPU time.

Protocol reminder: a paired delta needs 3 seeds. Gate by rung: micro/wt2 0.2 nats, wt2
reference 0.05, TinyStories reference 0.01. A result inside those numbers is a null.

## 1. Arithmetic and kernels

| idea | closed by | angle for a re-try |
|---|---|---|
| Tensor cores on this GPU | TU116 has none; an emulated `mma.sync` on a T4 measured 0.73 T-MAC/s = 1.1% of peak, 6x slower than `dp4a` | Rent a T4 and write a pipelined kernel (T13.6, weeks). Not a local lever |
| Co-residency of fp16 and int pipes | 18.63 T-ops/s was a mixed-unit sum; real co-residency gains +0.5% | none |
| Fused attention forward | correct to 4.77e-07 but 3.028 ms vs SDPA 1.370 ms (0.35 vs 0.79 T-MAC/s) | A backward kernel is the only profitable half, and it needs 0.45+ T-MAC/s. Unbuilt |
| Fused attention backward | never built; the forward lost by 2.2x | needs a forward that wins first |
| SDPA backend selection (`--sdpa efficient`) | 1,046.3 vs 1,053.8 ms end to end: a no-op | none |
| `torch.compile` on the integer path | 969.6 vs 975.6 ms: inductor graph-breaks at the ctypes call | Only a fully-torch int path could compile; not worth the rewrite |
| CUDA graphs for the training step | launch gaps are 2.7% of the step (kernel time 944 of 970 ms) | none |
| CPU thread pinning | rejected: host is shared and noisy | none |
| Kernel-level quantiser fusion | `intqmax_dev`+`intqfixed_dev` 0.230 ms vs fused 0.078 ms, but ~16 calls/step caps the win at 2.4 ms of 1,026 ms (0.24%) | Re-open only inside a fused-layer rewrite |
| Loader speed, `torch.zeros` allocation | loader 0.40 ms warm (first 171 ms was cold page faults) | none |
| Larger GEMM tiles (beyond 4x8) | 4x8 per thread at BM 64 is optimal at model shapes (2.88 T-MAC/s); the gap is K=512 | none |
| dp4a attention | all-in 62.83 ms vs SDPA forward 14.07 ms = 4.5x slower | none without fusing quantisation into the producer |
| Hand-written decode loop | attempted four ways (`bench/decode_speed.py`); same compiled code measured 227 then 45 tok/s | A real fixed-buffer loop is the same work as the fused kernel; not cheap |

## 2. Compression, quantisation, artifact bytes

| idea | closed by | angle for a re-try |
|---|---|---|
| Entropy coding the ternary block | 0.1988 B/param base-243 vs 0.1981 bound vs 0.2004 plain 2-bit: the whole prize is ~40 KB of 7.45 MiB | none |
| Zero-byte skipping in dp4a | all-zero-byte rate 0.0119 -> 1.19% of the GEMM; a 4-bit code cannot index ternary 4-tuples (81 patterns, 6.34 bits) | none |
| Per-channel learned gamma | 44.8% vs 44.4% MRE | none |
| MSE-optimal ternary scale `gamma*` | `sum|w|/n_nonzero` gains 15% reconstruction MSE and takes val from 1.5042 to 3.7277 | Only inside QAT as part of training; post-hoc is dead |
| Ternary dead zone from an MSE fit | t*=0.897 (18.2% MSE gain) is val-null: 5.4142 / 5.4123 / 5.4151 at t=0.5/0.75/0.9 | none |
| Post-hoc ternary of a real fp16 checkpoint (Pythia-160M) | PPL 26.759 -> 142,036.8; OBS/GPTQ solver ceiling ~1.3x, so capacity-bound not solver-bound | QAT conversion during training (4 h locally, priced) |
| 4-bit embedding as the shipping form | 6.82 MiB but distinct-3 0.972 -> 0.879 with 5-gram repeats | Train at 4 bits from step 0 (T10.1, 3.1 h Kaggle) |
| 3-bit and 2-bit embedding | 6.47 MiB +0.0759; 6.09 MiB +2.9009 | none |
| Additive codebook embedding | K=4 M=2048 at 4,227,072 B gives val 2.3943 vs 1.4911 | none: the table has no cluster structure |
| Rank-reduced embedding (96) | +0.614 | none |
| Three closed forms for embedding damage | first order -0.000000 vs +0.0009 measured; second order 5.99e-11 vs 9.0e-04; gradient ranking +0.0011 (2 s.e. worse) | none: the tied row is also an input vector, no closed form exists |
| Symbolic search on embedding damage | PySR R^2 0.178 on a row split; priced +0.0237 nats vs a -0.0010 gate | none |
| Fisher diagonal as a *pricing* tool | ranks arms, predicts absolutes wrong by 9.8x to 0.33x | fine as a ranker inside one mask family |
| Layer-wise bit allocation from row stats | same symbolic result; the coefficient is not row-local | none |
| 8-bit Adam state | uint8 sqrt(v) diverges, block scales 13.4714, log-domain v still 1.032x off; fp8-m + log2-v reaches 0.999 fidelity only | Adam8 kept as the OOM rescue, not as a default |
| int8 optimiser state as a speed lever | -164 MiB for +26% step time | capacity lever only |
| Ternary tied head | +0.4265 nats: head dlogits ~1e-4 and a per-tensor int8 scale annihilates them | none |
| Post-hoc repair of ternary masters | best 0.60 -> 2.2853; per-row 7.6362 | none |
| Re-export idempotence bug | fixed (perfect ternary row was deflated by its zero fraction) | fixed, test exists |

## 3. Architecture and capacity

| idea | closed by | angle for a re-try |
|---|---|---|
| MoE at fixed total params | 3.6-12x cost per active FLOP: 4 experts top-1 2,847 tok/s, top-2 839 tok/s at 4,045 MiB | A grouped-GEMM kernel, and bytes track total params at ~2.5 bits/param, so the artifact cannot shrink |
| Unstructured sparsity / sparse FFN | same 3.6-12x per active FLOP in torch | structured sparsity with retrain, unmeasured |
| Ternary embedding QAT | +0.547 micro, +0.360 small | none |
| QK-norm | +0.104 base, +0.311 at 2x LR | none |
| RMSNorm | +0.0107 (a null at the 0.2 gate) | none as quality; it is required for exact Hadamard rotation |
| SwiGLU at 2/3 width | micro -0.0516 fp32 / -0.0295 int path; small -0.0546; costs 2-15% throughput | Reference-scale confirmation unrun (P19.2 could carry it) |
| Depth sharing (loop4) | MEASURED GOOD: reference +0.0191 nats, -42.5% params, -11% time. Not dead, listed for contrast | Retrain with combo (T10.2) |
| Post-hoc block merging | base 1.4914 -> best merged 7.5228 (stride/rowmax); all rules lose 6+ nats | none: depth sharing must be trained in |
| KV cache for decode speed | correct (9.5e-07) and 0 speedup: T=1 9.37 ms vs T=256 9.14 ms (launch-bound) | Keep for batching and future KV quantisation only |
| GQA as a speed lever | n_kv=2 saves 12.5% params and 75 MiB, costs 1.5% time | A parameter lever, measured free-to-better on two corpora (-0.1503 wt2 reference, -0.0114 TinyStories small); adopt it |
| RoPE | never run | It is the only route past the 512-token wall; a bytes-for-context trade, not quality |
| Vocab 16k | -0.6% tokens for -26% throughput on TinyStories | Vocabulary 4096 is the untested direction (T10.3) |
| Byte-level tokenizer | never screened | hands back ~4M params at ~1.3x sequence length |
| MTP-2 auxiliary head | +2.0499 nats at lambda 0.3, +0.6792 at 0.1; throughput 42.5k -> 27.8k | none |
| 1B parameters | 16.0 GB of state before activations on a 16 GB T4; Chinchilla-ish 20B tokens ~3,000 device-hours | rent, or the 147M endpoint (T13.7) |
| Kaggle as the big-GPU path | live but quota-bound: 30 h/week, 34,507 tok/s aggregate, 124M tokens per wall-hour | buy quota or rent only |

## 4. Optimiser, update rule, schedule

| idea | closed by | angle for a re-try |
|---|---|---|
| Lion | +1.2553 at lr 1, +0.3955 retuned, +0.2725 at 3 epochs | none at this scale |
| SGD+Nesterov | 7.1916 vs AdamW 4.9673 (3 epochs, wt2) | none |
| Muon | -0.1877 nats (sd 0.0027) but 23% slower steps: a tie per second | Re-open only if step time drops |
| `mix` rule (half sign of gradient) | ranked best by a first-order screen (2.9106) and nobody would train it | none; the screen cannot decide a rule |
| Distinguishing the searched rule by fitting | `aug` + c*g/sqrt(v) ties it (5.3257 vs 5.3279); the fitted `b` buys nothing | none for the form |
| Deriving the rule's constant from an Adam dump | the dump was recorded from AdamW: least squares returns c* = -0.00003; replay residual 5.78e-05 vs 6.99e-02 for the grad form | c must be measured on val; never derived |
| lr as the source of the rule's win | lr-matched control gives +0.0020 against -0.0923: the win is the direction | none |
| Wider c | c=0.5 gives +0.3132 and never reaches target; plateau 0.06-0.25 | none |
| Ramp/schedule shape as a lever | micro -0.0942 (24 sigma) but small rung -0.0040 (se 0.0017): shape does not transfer | Schedule VALUE (grad rule, boundary) transfers; shape does not |
| lr control in the loop | 0.8x/1.2x/delayed all within +-0.03 of the corner | a longer smooth perturbation trace first |
| Gradient noise scale as a batch schedule | B_noise moves 2.3 -> 34.7 within a run; b8 already optimal at a fixed token budget | equal-wall-clock batching is a different, still-open question |
| Gradient accumulation ramp | 8/16/32 ramp is dominated (+0.0905 vs b16, more updates) | none |
| Batch 32 at a fixed token budget | +0.1880 vs b16 (350 vs 700 updates); equal WALL CLOCK, b32 wins -0.0661 | keep both rules distinct: tokens -> b8, clock -> biggest that fits |
| `bigbatch` arm | premise unachievable (accum 3 measured 1.333x, later fixed to 1.0000) | the bug is fixed; the lever is untested but low value |
| 8-bit Adam as quality | micro -0.0583 (se 0.0621, null) for +26% step | none |
| Muon-style orthogonalisation of the exported codes | n/a | unmeasured, no theory link to ternary |
| Scheduler decay inside the rule (`aug_sched`, exponent 0.671) | +0.0140 (se 0.0161): the gradient term is not a front-loaded bonus | none |
| `sqrt(v)` replaced by a cube root (`aug_p3`) | +0.7797 (se 0.0128): Adam's second-moment root is not a free parameter | none |
| Deriving the rule constant from 1-step loss curvature (A5) | the quadratic through the loss probes has its vertex at c < 0 while val wants c ~ 0.11: the gradient term pays by leaving stale second-moment geometry over hundreds of steps | a multi-step objective, not a 1-step one |

## 5. Data, corpus, tokenizer

| idea | closed by | angle for a re-try |
|---|---|---|
| Near-duplicate removal | <0.03% remain after exact dedup (detector self-tested J=0.925 on a 5%-edited copy) | none |
| Exact dedup as a quality lever | 15.11% removed; valid leakage 30.02% fixed by rebuilding valid | done once; no remaining lever |
| Repetition penalty in a loss law | 2 passes -0.2964, 3 passes 2.0128, 24M fresh ties 12M twice: pure compute law | retired; all projections are single-pass |
| 16k vocab | -0.6% tokens, -26% throughput | 4096 |
| 4096 vocab | 2.1038 BPB against 8192's 1.9435 at equal steps (`data/shards_wt2_v4k`, micro, 3 seeds); the prize was ~0.008 nats of bytes | An equal-bytes run needs +19% steps and must win >0.008 nats to matter |
| Doc-boundary masking | never run | needs a shard rebuild; ~1 h |

## 6. Decoding, generation, long context

| idea | closed by | angle for a re-try |
|---|---|---|
| DoLa early-exit contrast | 5.27 / 5.47 / 6.29 / 7.79 nats vs base 1.4919 (3.8-6.3 nats worse) | none |
| KV cache speedup | correct, zero speed gain on this box | a hand-written decode loop with fixed buffers |
| CUDA graphs across a decode loop | in-place cache "skipping cudagraphs due to mutated inputs"; `cudagraph_mark_step_begin` re-records at 62 ms/step; python-int offset specialises per position | none in torch |
| Speculative decoding locally | decode is launch-bound at 9.4 ms/step, so a drafter cannot pay | full fused decode kernel only |
| 4k-window prose | distinct-5 0.847 at 512 -> 0.279 at 4k, but the tail stays grammatical: variety dies, not syntax | Longer NATIVE context (RoPE) is the only real fix |
| Context 1024 windowed eval | the pos table has exactly 512 rows | same |

## 7. Meta: supervisors, symbolic search, tooling

| idea | closed by | angle for a re-try |
|---|---|---|
| RHO-1 / SLM token masking | ctrl 4.9914 vs slm 5.1714: +0.1800 (se 0.0061), worse every seed | none; the frozen reference discards needed tokens |
| Distillation at equal size | soft student +0.0355 | none |
| Metadata-only arm prediction | ridge LOO 0.4257, worse than predicting zero (0.3987) | curve-conditioned prediction works (0.025) |
| Settings-only delta prediction | MAE 0.0501 vs delta sd 0.0677: no signal | diag-summary-conditioned, and only inside the measured box |
| Raw enriched diag features (192) | own-curve LOO 0.0246, worse than the 6 old features (0.0188); more shrinkage worse (0.0306) | `diag_summary` 15 aggregates: 0.0144 |
| nn chooser as a black box | lost to a 2-term law: 0.0169 OLS / 0.0133 law vs 0.025 net | keep the law; nets only inside the measured box |
| PySR on a fabricated target (`optimize_bitnet.py`) | the target contains no quantiser and no train/test split | it was rebuilt on measured targets twice; both times the derived form failed the gate |
| pykan / gplearn / pyoperon on the update dump | R2 0.1576 / 0.1577 / constant collapse, against 1.0000 for an exact replay | none: the update rule is recoverable exactly, so this is the wrong target for them |
| SMT proof of integer bounds | the bounds were already static-safe (`ACC_SAFE_K=16384`) | none |
| Greenfield search for a uP law | the rule form contains no N, d or T and v cancels: no law to fit | measure gain per rung instead |
| Depth-dependent boundary width s(l) | V_l(s) spans 1.03x across 34 matrices; equalising returns a_l 0.496-0.497 | none |
| Scale-transfer (eta*, c*) from 50+ runs | not identifiable from 3 rungs; the fitted ladder law misses loop4 by 3.4x | a 4th rung, or none |
| Fitting a curve shape on a prefix (A4) | power law fitted on a 25-400 step prefix: paired-delta MAE 0.358/0.092/0.076/0.037/0.019 against the ridge's 0.052 at K=100 and 0.032 at K=200 | the ridge read already does this; describing a curve is not extrapolating it |
| Telemetry channels as a per-seed predictor (12 arms) | early train loss +0.992, late `dw_spread` -0.984, `p_ent` +0.993, but partly-held controls -0.963/+0.989 and within-arm (36 rows) -0.003/+0.088: both survivors are relabelled curve position | arm-level only, and already inside the 15 `diag_summary` features |
| A 10-policy knob sweep at 200 steps (`bench/diag_sweep.py`) | per-step diagnostic work dominates at 200 steps: 856 s cumulative against a 90 s estimate for 2 of 10 policies | arm-diverse re-collection at 700 steps costs the same GPU time and resolves more |

## 8. Second angles worth an actual run (ranked, with cost)

Kept deliberately short: these are the only re-tries the graveyard justifies.

1. **Combo retrain (T10.2), ~3.1 h Kaggle.** loop4 + shared attention = 13,902,848 params
   (-53.1%), projected 5.81 MiB. The only pending item that changes what ships.
2. **Embedding trained at 4 bits (T10.1), ~3.1 h Kaggle.** The q4 loss was a coherence loss on a
   post-hoc export; training at 4 bits is untested.
3. **`aug` at the reference rung (P19.2), ~3.1 h Kaggle.** The rule wins at three rungs but has
   never been measured on TinyStories at reference scale with a control.
4. **Benchmark axis (P19.1), ~1 day, no GPU training.** Every capability statement in this repo
   is unmeasured by any public benchmark; the harness must reproduce 1.5050 nats first.
5. **Ternary QAT of a real checkpoint, ~4 h here.** The only route left after the OBS bound; post-hoc
   *codes* are closed, post-hoc *row scales* are not - refitting them is measured at -0.0158 nats for
   zero bytes (PLAN T1.1, `bench/fit_scales.py`).
6. **Vocab 4096 (T10.3), ~1 h build + 1 arm.** The only untested tokenizer direction.
7. **RoPE, one arm.** Only if a longer context is wanted; it buys context, not quality.

| refit the ternary codes post hoc (2-bit grid, zero bytes) | flips move a weight by `gamma` = 0.041964 mean, the correction that helps is mean|dW| = 0.001793 -> 23.4x too coarse; with a line search val 1.4703 -> 3.6715 while batch loss falls | only reachable during QAT, where `gamma` is trained together with the codes |
