# What Kaggle buys in a week, a month, two months

Estimates, not measurements. Every number below is derived from a measured constant (listed in
section 1) plus one assumption that is named. Nothing here is a promise about benchmark scores.

Scope: the general-purpose English model, trained on a Cosmopedia v2 + FineWeb-Edu + math + python
mix. TinyStories stays behind as the test corpus for code changes; it is not the target.

## 1. The measured constants

| constant | value | where it came from |
|---|---|---|
| quota | 30 GPU-h/week, resets Saturday 00:00 UTC | `python -m kaggle quota` (25.51 h left this week) |
| GPUs | 2x Tesla T4, 14.56 GB each, sm 7.5 | `kaggle/tc_probe` |
| throughput | 34,507 tok/s aggregate = 124.2M tokens per wall-hour | Kaggle v16, 0.385B tokens in 3.10 h |
| one session | 2 GPUs, so 30 GPU-h = **15 wall-hours**, and the batch limit is 9 h per push | two sessions per week, `--resume` between them |
| arithmetic | 3.07 of the 4.6 T-MAC/s dp4a ceiling at 29.6M params | local step profile |
| int8 tensor cores | 0.73 T-MAC/s = 1.1% of peak, 6x slower than dp4a | `bench/tc_gemm.cu` |

Throughput falls as params rise, because a token costs 6N MACs. At 100M+ the dp4a path reaches
~85% of its ceiling instead of 67%, which softens the fall:

    tokens per wall-hour  ~=  158M * (29.6 / N_in_millions)

At N=30M this predicts 156M/h against the measured 124M/h, so treat it as an optimistic ceiling and
the table as a best case. Two GPUs, one global batch, no model parallelism: each GPU holds the whole
model, so 14.56 GB per GPU is the size wall (see section 5).

## 2. The assumption that everything below rests on

There is no loss anchor on this mix. Every quality number this project owns was measured on
TinyStories (29.6M params / 385M tokens = 1.5042 nats = 0.5157 BPB), and the one external anchor
(Kybern, 58.9M / 1.552B = 1.329 nats) is TinyStories too. Web + math + code is harder per byte, so
absolute BPB on the mix will be **higher** by an offset nobody has measured.

Week 1 exists to measure that offset. Until it lands, all quality columns are projections of the
form "0.30-0.35 nats per decade of extra compute", which is the tokens exponent the two external
anchors support (beta 0.30 fits Kybern to -0.0007; beta 0.5 is rejected).

The measured fact that makes long training on few tokens safe: three passes over one 12M stream beat
one pass by 0.411 nats (2.4241 -> 2.0128) and tied a 24M fresh stream (2.1252 vs 2.1278). Loss tracks
compute, not unique tokens, in this range. So a week of quota is a week of loss reduction whatever the
data order.

## 3. Week by week

Tokens are what the quota can actually push at that param count. "GPU-h" is quota spent on training;
the rest of the week stays free for probes.

| when | params | tokens | D/N | GPU-h | wall-h | what it settles |
|---|---:|---:|---:|---:|---:|---|
| week 1 | 30M | 0.25B | 8 | 4 | 2 | the corpus offset: one 30M rung on 250M mixed tokens, scored on held-out mix. Also tok/byte for an 8k vs 32k vocabulary. 26 GPU-h stay free for data-pipeline work |
| week 2 | 60M | 1.0B | 17 | 26 | 13 | first real contender. Is the mix learnable at all, and does the QAT/export path survive it |
| week 3 | 60M | +0.8B | 30 | 21 | 10 | the same run continued. Repetition is allowed here (F2b), so passing over good data twice is fine |
| week 4 | 60M | +0.8B | 43 | 21 | 10 | month-1 artifact: ~60M params, ~2.6B tokens, ternary blocks + int8 embedding, ~15 MB at 2.5 bits/param. Scored on the mix, not on TinyStories |
| week 5 | 150M | 0.45B | 3 | 15 | 7 | the ultimate run starts. Warmup + first tokens; measure step time and VRAM at this size before committing the rest |
| week 6 | 150M | +0.45B | 6 | 15 | 7 | continues. 2 sessions with `--resume` |
| week 7 | 150M | +0.45B | 9 | 15 | 7 | continues |
| week 8 | 150M | +0.45B | 12 | 15 | 7 | 1.8B tokens in. Decide: stop at 150M/1.8B (D/N 12, starved) or extend |
| week 9-10 | 150M | +0.9B | 18 | 30 | 15 | reaches D/N 18, near Chinchilla. This is the first point where the ultimate model is not obviously undertrained |

Two months is 8.7 weeks, so weeks 9-10 are the sliver past the eight-week mark: the honest two-month
answer is **150M params at ~2.0-2.7B tokens, D/N 13-18**, i.e. still on the starved side of
compute-optimal.

If you would rather have one model that is properly trained than a bigger one that is not:

| alternative | params | tokens | D/N | two months |
|---|---:|---:|---:|---|
| single run, no restart | 110M | 5.0B | 45 | fits, spends ~10 GPU-h on probes and the rest on one run |
| Chinchilla-shaped | 150M | 3.0B | 20 | fits only if weeks 1-4 are not spent on a 60M model |

## 4. What the quality actually looks like

Projection, in the scale the two anchors support: 0.30-0.35 nats per decade of compute.

| model | vs the 29.6M TinyStories point | expected behaviour |
|---|---|---|
| 30M / 0.25B | anchor, unmeasured on the mix | short clean paragraphs, no reliable knowledge |
| 60M / 2.6B | -0.4 to -0.5 nats | coherent multi-paragraph English; follows a 2-3 step instruction; Python at "syntax-shaped" level |
| 150M / 2.0B | -0.5 to -0.6 nats | the same plus better long-range consistency and more code/math surface |
| 150M / 3.0B | -0.6 to -0.7 nats | as above, marginally better |

Benchmarks, stated bluntly because a 150M model invites over-reading: MMLU will sit near chance,
HellaSwag and ARC-easy above chance, and GSM8K at zero. A 150M model is a demonstration that the
stack trains and ships a coherent general model. Published small-model results agree: knowledge
tasks need billions of params, not billions of tokens. Any claim stronger than "coherent, follows
short instructions, some code" is unearned at this size.

## 5. The size wall, so nobody discovers it on day 5

Each GPU holds the whole model (DDP, not model parallel). VRAM per param:

| state | bytes/param | 150M model | 300M model |
|---|---:|---:|---:|
| fp32 master + AdamW m,v | 16 | 2.4 GB | 4.8 GB |
| fp32 master + Adam8 (fp8 m, log2 v) | 6.2 | 0.93 GB | 1.86 GB |

Plus activations: 915 MiB measured at 29.6M with activation checkpointing and per-GPU batch 8. So
150M is comfortable, 300M is possible with Adam8 and checkpointing, and 600M is where a T4 stops
being the thing you want. Adam8 costs 26% step time and is a null on quality (-0.0583, se 0.0621),
which is why it exists for exactly this case.

## 6. Data plan

| source | what to take | notes |
|---|---|---|
| FineWeb-Edu | `sample-10BT`, ~10B tokens | the bulk; filter aggressively for the 150M run |
| Cosmopedia v2 | ~30B tokens available | the "textbook" register; take a proportional slice |
| math | FineMath / OpenWebMath subset | repeat 2-3x (F2b supports 3 passes) |
| python | permissive code subset | repeat 2-3x; watch for licence fields |

Mixing ratios are judgement, not measurement, and the first arm that tests them is week 1's corpus
offset measurement: 55/25/12/8 FineWeb-Edu/Cosmopedia/math/python is a defensible start.

Tokenizer: the shipped vocabulary is 8192 with byte fallback. On TinyStories, 16k saved 0.6% of
tokens for 26% throughput, which is why it was rejected. On web + code the same change usually saves
15-25% of tokens, which at this scale is worth real compute. Unmeasured here. Week 1 measures tok/byte
for 8k and 32k on the mix before anything is trained at scale.

Artifact size, at 2.5 bits/param as shipped: 150M params is ~47 MB. That is the price of a general
model; the compression frontier from Tier 10-11 applies unchanged.

## 7. Risks, in the order they will bite

1. Step time at 150M is unmeasured. Week 5's first 100 steps must confirm the 7 wall-hour estimate
   before the rest of the week is committed.
2. `--resume` restarts the cosine schedule (known, recorded). Two sessions per week means two
   schedule restarts. Fix or accept a small loss.
3. Data pipeline at 10-30 GB does not fit Kaggle datasets comfortably; expect shard juggling and a
   possible second dataset upload.
4. Every quality projection in section 4 assumes the corpus offset does not change with scale. It
   probably does. Week 1's anchor plus one mid-run score is the only defence.
