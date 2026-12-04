# The halfstep training playbook

Our own version of *The Smol Training Playbook* (Ben Allal et al., Hugging Face, Oct 30 2025), rewritten for
what this repo actually has: ternary weights from birth, a 4 GB card, 30 Kaggle GPU-hours a week, and an
artifact that has to run in a browser tab. Every number below is measured here unless it is marked
**borrowed** (a competitor's published result) or **estimate** (arithmetic on a measured rate).

Vocabulary, settled here so it stops drifting:

| term | means |
|---|---|
| **Ternary V1.5** | what exists now: ternary weights + QAT + int kernels, rung `micro`/`small`, 8,192 vocab, one 4 GB card |
| **Training 2.0** | the campaign in this file: borrow a strong base, 32k vocab, tool grammar, Kaggle, gates |
| **the artifact** | the shipped thing: a `.bin` the WASM kernel eats, plus its measured sizes and speeds |

## 0. The training compass, at our scale

The Smol playbook opens by asking *why pretrain at all*. Our answer is already recorded in their own numbers:

| model | tokens | HellaSwag | PIQA | ARC | TriviaQA |
|---|---:|---:|---:|---:|---:|
| Gemma 3 270M (268M params) | 6T | 40.9 | 67.7 | 29.0 (c) | **15.4** |
| SmolLM2-135M | 2T | 42.1 | 68.4 | 43.9 | -- |

**Borrowed.** The best 270M-class model in the world, after 6 trillion tokens, scores 15.4 on TriviaQA.
World knowledge at this size is capacity-bound, not data-bound, so a from-scratch run cannot win on
knowledge and must not be planned as if it could. What a small model can own is behaviour: format, tool
calls, exact copying, error recovery. That is the compass setting for everything below.

Three axes we can win, in order of how cheap the proof is:

1. **Bytes on disk.** 4.245 bits/param measured on the 5.3M artifact; 130M projects to ~69 MB.
2. **Verified tool use.** EM 0.990 with the evaluator in the harness, at 5.3M params.
3. **Runs anywhere.** 105 tok/s generation in a tab on a 29.6M model, 114 B/s compression.

## 1. The budget, and the ablation rule

Their compute breakdown, for scale (**borrowed**):

| phase | GPUs | days | GPU-hours |
|---|---:|---:|---:|
| main pretraining run | 384 | 30 | 276,480 |
| pretraining ablations | 192 | 15 | 69,120 |
| mid-training ablations | 192 | 10 | 46,080 |
| reset / debugging | 384/192 | 3/4 | 46,080 |
| total | | | 437,760 |

Ablations plus debugging cost more than half the main run. Ours is the same rule at a different scale, and it
lands differently: an arm at `small` (13M) for 6,000 steps costs 1,955-3,695 s measured, so **one Kaggle week
(30 h) buys 8-15 ablation arms**. That is the whole advantage of being small, and it is the reason this
playbook is ablation-first.

| our path | measured | use for |
|---|---|---|
| `--rung tiny`, 200 steps | 31 ms/step, 153 MiB | does the code path run |
| `--rung micro --no-deterministic` | 16 ms/step | pipeline, tokenizer, LR sanity |
| `--rung reference` (deterministic) | 470 ms/step, 8,725 tok/s | the number we quote |
| `small`, 6,000 steps, ctx 512 b12 | 1,955 s | one ablation arm |
| 130M, 2xT4 Kaggle | 0.780 GFLOP/token, ~30,000 tok/s | the flagship: 3.5B tokens/week |
| 130M, this card | 2,167 tok/s (1.69 TFLOP/s) | ablations only, never the run |

**The rule:** at least 1:1 ablation-to-run hours, planned before the run starts, and every arm quoted in
minutes before it is launched (repo rule).

## 2. Rules of engagement

Their four rules, adopted with our own history attached:

1. **Validate the eval suite by reproducing a published number.** Their version: "make sure your evaluation
   suite can reproduce the published results of models you will compare against." We have zero third-party
   evals today, only our own bits/token, so this is the first gate in this playbook (P12.1). If our harness
   scores SmolLM2-135M at 38 on HellaSwag when the card says 42.1, our numbers are not comparable and
   nothing downstream means anything.
2. **Change one thing at a time.** We have paid for this: `--boundary` without `--qat` trained a bit-identical
   duplicate arm and looked like a result. Guards now live in `trainer/train.py::_refuse_silent_flags`.
3. **Train long enough for the question.** Measured in T2: a 3,000-step horizon sits in a flat phase and
   understates the 30,000-step final by **0.85 nats**. Any arm compared at 3k steps is measuring the
   schedule, not the change.
4. **Be paranoid about what "held-out" means.** We coded training prose at 0.66 bits/byte and nearly
   called it a breakthrough. Held-out text must come from a different part of the corpus, and the split
   has to be named in the section that reports it.

Two more of ours, learned the hard way:

5. **A metric must see a known positive before its null is believed.** Self-test on an edited copy.
6. **Never edit an old number in `docs/MEASURED.md`.** Append a new section with its protocol.

## 3. Stage P0 -- harness truth (1-2 days, gate: |delta| <= 2 points)

Before any training run, our harness must reproduce these **borrowed** numbers:

| model | HellaSwag | ARC | PIQA |
|---|---:|---:|---:|
| SmolLM2-135M | 42.1 | 43.9 | 68.4 |
| Gemma 3 270M | 40.9 | 29.0 (ARC-c) | 67.7 |

Also needed here, because they are the failure modes our current harness hides: a generative benchmark
inspected by hand (STEM-style, free-form), a bits/token number that ships with its split name, and a
zero-shot harness that refuses to run when the tokenizer is not the model's own. Cheap, and it is the
difference between a benchmark and a feeling.

## 4. Stage P1 -- tokenizer (2-3 days, gate: gate the next 100M tokens of work)

8,192 vocab makes a small model spend layers spelling names, and our own arithmetic result says capacity goes
to the parse. Train 32k BPE on our corpus, then measure, on the same held-out prose:

- tokens per word (English), and bytes per token;
- entity coverage: fraction of held-out named entities that are a **single** token;
- arithmetic token length on `bench/symbolic_math.py` output;
- the artifact cost of the embedding table at 4.245 bits/param (32k x 576 is 18.4M params of the 135M budget).

Their **borrowed** warning applies: vocabulary is not free, and a larger vocab makes rare-token handling
better while making the embedding a bigger share of a small model. This stage kills itself if entity coverage
does not move.

## 5. Stage P2 -- architecture, only what we can measure

Their findings, treated as priors we verify at our scale or adopt outright:

| change | their result (**borrowed**) | our action |
|---|---|---|
| GQA over MHA | wins on throughput, small quality cost | adopt; our `ModelCfg.n_kv` supports it |
| embedding sharing | wins at small scale | already `tied=True` |
| document masking | packing across documents hurts | **missing in our loader**; add it |
| RoPE + ABF for long context | required past 8k | needed for a 32k-vocab flagship at ctx 2048 |
| attention sinks | stabilises long context | defer until a spike demands it |
| MoE / linear attention | large-model levers | out of scope at 135M |

The one real gap: `trainer/data.py::Shards.batch` draws shard and offset independently, so documents are
mixed across the sequence and there is no boundary to mask. `EpochShardSource` fixes the epoch definition but
not document masking. Gate: at `small`, 6,000 steps, document-masked vs not, both at epoch order, seeded
three times; promote only on a delta above the paired sd (0.16-0.20).

## 6. Stage P3 -- hyperparameters

Order, cheapest first, each at 13-30M and 6,000+ steps:

1. **LR sweep** (their gate is 0.02 nats; ours is the paired sd). Keep the sweep at 5 points, not 15.
2. **WSD vs cosine.** Their measurement says WSD matches cosine and is worth it for checkpoint reuse,
   which for us is worth more: Kaggle sessions end at 12 h and a WSD decay tail can be spent at the end of
   the campaign rather than surviving a restart.
3. **Batch size at fixed tokens.** We already know the trap: batch chosen to fit memory is not batch chosen
   for speed, and a bigger tile bought nothing on the reference rung (9,588 tok/s at 8, 9,486 at 12).
4. **Warmup.** 1-2% of steps, no more ablations than that.

Do not sweep weight decay: the effect is below this harness's resolution, which we have already measured.

## 7. Stage P4 -- data, where our own negative results live

- **Mixtures beat best-single-source, but only when the new source is not drowned.** Arm D saw 4% real rows
  and the synthetic mode still won the argmax; the fix is mixture weight, not more steps.
- **A curriculum needs a stage plan before it needs data.** Their mid-training stages 2/3 recipe (**borrowed**)
  is: keep the base mixture, add the new source at increasing weight, decay LR across the stage.
- **Scope every claim to a domain.** Measured: our enwik8 model loses 27% to an order-1 coder on a
  uniform-digit file. Prose claims say prose.
- **Deduplicate, then shard, then count.** Our MIDI prep dropped 51,829 exact duplicates from 39,898 files;
  the token count moved by 0.1% and the epoch definition became meaningful.
- **Getting tokens is the part nobody can copy from a paper, and on this box it is the binding constraint.**
  Measured 2026-12-02: `huggingface.co` is unreachable directly (curl times out) and works through the local
  proxy at 107 kB/s; `data.statmt.org/cc-100/en.txt.xz` (17.4 GB xz, ~15B tokens of cleaned web text) is
  reachable directly at **770 kB/s sustained**. The pipeline that follows from that, in the order that keeps
  the disk small:

      curl -sS --noproxy '*' 'https://data.statmt.org/cc-100/en.txt.xz' | xz -dc | head -c 2000000000 > _tmp/cc100_en_2g.txt

  2 GB of text takes ~43 min and is ~0.5B tokens at the 32k vocab (0.25 tokens/byte measured). Then
  `bench/dedup.py`, then `trainer.data.write_shards` with the 32k tokenizer. Budget arithmetic for the
  flagship stands: a 130M model wants 10-30B tokens, which is 20-60 GB of this stream, i.e. days of
  bandwidth here and minutes on Kaggle.

## 8. Stage P5 -- the marathon (Kaggle)

Constraints that change the plan: 30 GPU-h/week, 12 h max per session, two T4s, no fast interconnect.

- Checkpoint every 500 steps and on a wall-clock timer, not at "the end" (`trainer/train.py --save` plus
  `tools/sched.py`, whose launch path is now lock-protected).
- Resume must be bit-exact in the loss line; `tests/test_resume_contract.py` pins the contract.
- Loss spikes: their account says build stability in before the spike. Ours: `qk_norm`, warmup at 2%, and
  clipped gradient norm are already in the model config; the recovery lever is "roll back to the last
  checkpoint and skip the batch window", not "lower the LR and hope".
- Expect the throughput surprise, not the algorithm, to cost the week: measure tok/s in the first 200 steps
  and compare with the estimate before trusting an ETA.

## 9. Stage P6 -- mid-training

Short and specific for us: (a) embedding resize to 32k before the run, never mid-run; (b) long-context
extension only if a task needs it, done as a separate stage with ABF and a long-context eval; (c) the
`--epoch-order` source exists precisely so "epoch 2" has a definition -- use it for the mid-training stage
and report epoch-1 vs epoch-2 at matched tokens.

## 10. Stage P7 -- post-training is the tool grammar, not a chat vibe

This is where a 135M becomes interesting. Their lesson (**borrowed**): validate evals, handle ambiguous
instructions, decontaminate, prioritise.

Our grammar, with the harness owning everything the model cannot be trusted with:

| token | who produces it | rule |
|---|---|---|
| `<calc>`, `<python>`, `<z3>` | model picks, harness runs | whitelisted AST / sandbox / SMT |
| `<think>` | model | capped budget; measure value per 100 tokens |
| `<obs>`, `<err>` | harness | first error line, the failing line, one hint |
| `<vars>`, `<mem>` | **harness**, from the real namespace | model never writes its own memory |
| `<ask>`, `<clarify>` | model | rare and gated; report false-ask rate |
| `<lean4>` | -- | out of scope at 135M |

Training rules that follow from the measured 0.000 on real GSM8K: mask user turns, 1-3 epochs, LR in the
1e-5..1e-4 band, and always keep a general-text replay slice so the model does not forget how to read.

## 11. Stage P8 -- ternarisation

Two orders, and the measurement decides:

1. **QAT from a strong fp base** (the product route): `apply_qat` then 0.5-1B tokens of STE fine-tuning with
   replay. Measured cost at this family of sizes: +0.0096 nats (29.6M) and +0.0170 nats (5.3M), with -39%
   throughput (micro rung, 28,776 vs 47,377 tok/s).
2. **Ternary from birth** (the research route): the 130M from-scratch arm.

The finding nobody has at this size is the difference between those two at matched tokens and matched params.
That is the publishable part; the product comes from route 1.

Also settle the vocabulary honestly: our artifact is **4.245 bits per parameter**, not 2. The name is
ternary weights; the file is what it is.

## 12. Stage P9 -- export and ship

Parity before prose: exported logits vs PyTorch (`max|d|` on a fixed prompt), tokenizer round trip, and the
artifact's size, bits/param, bytes/s, tok/s written into `docs/MEASURED.md` in the same turn it is measured.
The kernel's current limits are real and must be stated, not discovered by a user: `wasm/hst.c` has no RoPE
and no grouped K/V, so an adapted LLaMA-family base needs those added (P12.7) before it can run in a tab.

## 13. What we deliberately do not do

- **No 2T-token plan.** 2T at 130M is 580 Kaggle weeks. Borrow the base instead.
- **No MoE, no linear attention, no 1B.** Every one is a different repo's project, not a lever at 135M.
- **No DPO/GRPO.** No reward data, no verifier worth its name at this size, and their own numbers show how
  much of it is reward hacking.
- **No lean4, no free-form long chain-of-thought.** Capacity fiction at 135M; we measured where the capacity
  goes (84/84 parse, 0/84 arithmetic).
- **No claim without its gate output** in the same file, and no chart whose data is not in `docs/MEASURED.md`.

## 14. The gate table, one screen

| # | stage | cost | gate | kills what |
|---|---|---|---|---|
| P12.1 | eval truth | 1-2 d | reproduce SmolLM2-135M 42.1 / 43.9 / 68.4 within 2 pts | every comparison after it |
| P12.2 | tokenizer 32k | 2-3 d | entity single-token coverage up, tokens/word down | the 130M run |
| P12.3 | document masking | 3 arms, 6 h | delta above paired sd | the packing recipe |
| P12.4 | arch + HP ablations | 8-15 arms/wk | 1 change, 6,000+ steps, 3 seeds | the flagship recipe |
| P12.5 | tool-grammar SFT on a borrowed base | 2-3 d | real GSM8K with tool > 0.02, no HellaSwag loss | the whole tool thesis |
| P12.6 | QAT to ternary | ~9 h | <= 0.02 nats loss at 4.245 bits/param | the artifact |
| P12.7 | RoPE + GQA in `hst.c` | 1-2 d | logits parity vs PyTorch, then in-tab tok/s | the in-tab delivery |
| P12.8 | 130M from-scratch ternary, 30B tokens | 9 Kaggle wk | beats OPT-125M / GPT-Neo-125M / Pythia-160M, 3 seeds | the research claim |
| P12.9 | publish | 1 wk | every number has a command and a CI | the release |
