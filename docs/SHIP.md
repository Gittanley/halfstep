# Ship record: what is in `model_ref_codes.npz`

## SHIPPED 2026-11-30: `artifacts/v35_emb4.npz` is now `model_ref_codes.npz`

`model_ref_codes.npz` carries the Kaggle v35 hero (AdamW + `--g-ctrl 16`, one epoch of wt2 at 2x T4,
val 1.3721 @ 8.87 MiB in original form) with its embedding table re-encoded at 4 bits. sha256_16
`e59038a345dd2086`, 106 arrays, 29,639,680 params.

| artifact | nats (512 batches) | vs pre-ship | MiB | note |
|---|---:|---:|---:|---|
| pre-ship `model_ref_codes.npz` | 1.5050 +-0.0053 | -- | 7.451 | the Nov-24 refit lineage |
| **shipped `model_ref_codes.npz`** | **1.3956 +-0.0053** | **-0.1094** | **6.826** | v35 hero, 4-bit embedding |
| `artifacts/kaggle_hero_v35_scales.npz` | 1.3839 | -0.0117 | 8.874 | better nats, 2.05 MiB larger |
| `artifacts/kaggle_hero_v35_r2.npz` | 1.3674 @ 32 batches | +0.0012 vs v35 | 8.874 | rank-2 patch: gate FAIL, not shipped |

Re-encode cost: +0.0117 nats at 512 batches (+0.0127 at 32) for -2.04 MiB. Free-running prose at the demo's
sampler (temp 0.65, top-k 40, penalty 1.1, 10 seeds x 200 tokens, self-NLL): 2.8827 +-0.0381 against
2.8618 +-0.0419 for the pre-ship artifact -- a 0.5-sigma null. The per-row scale refit does NOT transfer to a
4-bit table (its per-row scale is the quantisation grid: `logs/fit_v35_emb4.log` diverged, killed).

The tables below are the pre-ship census, kept for the protocol and the numbers they measured.

One question: keep the shipped `model_ref_codes.npz` or replace it with a refitted one. Every number below
is the same protocol -- `data/shards_valid` (TinyStories valid, 2.1M tokens), 512 batches, seq 512, the
scales fitted on `data/shards_full` (train) so none of the gains are fitted on the eval set.

| candidate | nats | vs shipped | bpb | MiB | what it costs |
|---|---:|---:|---:|---:|---|
| `model_ref_codes.npz` (pre-ship) | 1.5050 +-0.0053 | -- | 0.5159 | **7.451** | nothing |
| `w15` — one 1,500-step scale pass | **1.4845** +-0.0053 | **-0.0205** (3 se) | 0.5089 | 7.452 | zero extra bytes |
| `w15_t2` — top-2 blocks | 1.4838 +-0.0053 | -0.0212 | 0.5087 | 7.468 | +17 KiB |
| `w15_b2` — rank-2 block deltas | 1.4803 +-0.0053 | -0.0247 | 0.5075 | 7.589 | +138 KiB (rank-2 delta patch) |

| `w30` — second pass on w15 | 1.4841 +-0.0053 | -0.0209 | 0.5088 | 7.453 | zero extra bytes, no gain over w15 |

The refit converges after one pass: a second 1,500-step pass moves 1.4845 -> 1.4841, i.e. -0.0004, well
inside the 0.0053 se. One pass is the closed form; iterating buys nothing.

Those four candidates are local files, not repository files: `_tmp/` is this box's work directory and is
never published. They are rebuilt in 1,500 steps by the `bench.fit_scales` line at the end of this page, so
every number above can be reproduced rather than downloaded. The one artifact that exists here is
`model_ref_codes.npz`.

## Recommendation

Ship `_tmp/w15.npz`: 0.0205 nats cheaper at identical bytes, fitted on train, measured on valid, and a
drop-in (108 arrays, identical shapes and meta, only 35 scale arrays differ, max abs diff 0.0088).

It is a *post-hoc refit*, not a training result: it makes the shipped artifact better, and it says nothing
about what the recipe buys. If both the bytes and the nats can be bought, `w15_b2` is 0.138 MiB for a
further 0.0042 nats.

## To ship

```
python -m bench.score model_ref_codes.npz --batches 512      # the row you are replacing
cp model_ref_codes.npz _tmp/model_ref_codes.pre_ship.npz      # keep the old one
cp _tmp/w15.npz model_ref_codes.npz
python -m bench.score model_ref_codes.npz --batches 512      # must print 1.4845 +-0.0053
```

Reproduce the candidate itself with
`python -m bench.fit_scales --ckpt model_ref_codes.npz --steps 1500 --max-drift 0.15 --patch --out _tmp/w15.npz`.

## The bytes/nats frontier (measured pieces, 2026-11-28 19:55)

`bench/byte_price.py` measured the two widths that matter on the real arrays; `bench/trit_pack.py` measured
the packing. Every entry is a measured delta except the last two, which COMBINE measured deltas and have
never been scored together (one `python -m bench.score` on the built file settles each in ~2 min).

| candidate | nats | MiB | vs shipped |
|---|---:|---:|---:|
| `model_ref_codes.npz` (pre-ship) | 1.5050 | 7.451 | -- |
| `w15` (scale refit) | **1.4845** | 7.452 | -0.0205 nats, same bytes |
| + base-3 radix packing of the block codes | 1.4845 | **7.36** | -1.2% bytes, 0 nats (`bench/trit_pack.py`) |
| + emb at 4 bits, pos at 4 bits | 1.4976* | **5.31** | -2.14 MiB for +0.0131 nats* |
| + both | 1.4976* | **5.24** | -2.21 MiB for +0.0131 nats* |

\* combined from measured pieces: emb 8->4 bits costs +0.0120 nats for 2.008 MiB (`bench/quant_damage.py`
recorded delta, reproducible to 1.17x by the diagonal Fisher bound) and pos 8->4 costs +0.0011 for 0.128 MiB
(`bench/hess_bound.py`). Additivity across widths is ASSUMED, not measured - the refit rescales the very
rows the 4-bit grid quantises, so the two changes could interact.

Why 4 bits and not 3: 3 bits frees only another 0.48 MiB and costs +0.0639 nats (29x worse per MiB), because
the emb quantiser's damage turns a knee exactly there (rel MSE 0.021 -> 0.111, MATH 1.24). Why not radix
alone: 1.2% of the file for a decode divide per byte, whereas 4-bit emb buys 29% of the file.

**The frontier has two distinct good answers**: same bytes, 0.0205 nats cheaper (w15), or same nats and
2.1 MiB cheaper (w15 + 4-bit emb/pos). It is not a trade-off curve with one optimum - it is a choice about
which resource the reader cares about.

## A second lineage: the Kaggle hero (measured 2026-11-29)

The candidates above are all refits of the *local* hero. The Kaggle run (kernel v32, fp16, 2x T4, global
batch 16, 94,545 steps) is a different, better-trained model: its own held-out loss is 1.4286 at 5000-step
intervals and the recipe needs 3.16 h instead of 12.05 h.

Protocol caution: the table at the top is 512 batches of `data/shards_valid`; the Kaggle rows below are
32 batches of the same shards. On 32 batches the SHIPPED artifact reads **1.4866**, so every delta below is
same-protocol and comparable to each other, not to the 512-batch column.

| candidate | nats (32 batches) | vs shipped | MiB | what it costs |
|---|---:|---:|---:|---|
| `model_ref_codes.npz` (pre-ship) | 1.4866 | -- | 7.451 | nothing |
| `artifacts/kaggle_hero_v32_model.npz` | 1.4224 | -0.0642 | 8.862 | +1.41 MiB (emb at 8 bits) |
| `artifacts/kaggle_hero_v32_scales.npz` (scale refit, 120 steps) | 1.4143 | -0.0723 | 8.862 | nothing extra |
| `artifacts/kaggle_hero_v32_repaired.npz` (rank 2) | 1.4091 | -0.0775 | 9.00 | +0.14 MiB |
| `artifacts/kaggle_hero_v32_r4.npz` (rank 4, 120 steps) | 1.4084 | -0.0782 | 9.13 | +0.27 MiB |
| `artifacts/kaggle_hero_v32_r2_s400.npz` (rank 2, 400 steps, lr 2e-3) | **1.4038** | **-0.0828** | 9.13 | +0.27 MiB |
| `artifacts/kaggle_hero_v32_scales_emb4.npz` (4-bit emb, scale refit) | 1.4272 | -0.0594 | **6.81** | **-0.64 MiB** |

512-batch confirmation (the primary protocol, so comparable to the table at the top): the 4-bit-emb candidate
reads **1.4450** there against the shipped artifact's **1.5050**, i.e. **-0.0600 nats at -0.64 MiB**. The
32-batch read was faithful again (both tables agree to 0.0006 on the delta).

So the Kaggle hero is **0.083 nats better than the shipped artifact on the same protocol** (1.4038 after a
400-step repair, 50 min of CPU; the same byte budget as rank 4 because patch factors are stored at the same
width - a longer fit buys nats, not bytes), and the whole
repair chain (.fit_scales then .patch_delta) buys 0.014 of that for 0.27 MiB. Two things are still missing
before this can ship: a 512-batch score of the rank-4 file (so the row is comparable to the table at the top),
and the user's word - `model_ref_codes.npz` is never overwritten unasked. `bench/code_rewrite.py` closed the
idea of buying the patch in codes instead of bytes (MATH 1.46: 38 of 25,165,824 codes flip).

## 2026-11-29 19:4x -- the combined artifact dominates the shipped one on both axes

512-batch protocol (`data/shards_valid`, 2,097,152 tokens), 32 held-out batches for the fit:

| artifact | nats (512) | vs shipped | MiB |
|---|---:|---:|---:|
| `model_ref_codes.npz` (pre-ship) | 1.5050 | -- | 7.45 |
| `kaggle_hero_v32_emb4_patch.npz` (4-bit emb + rank-2 patch) | **1.4307** | **-0.0743** | **6.95** |
| `kaggle_hero_v32_r2_s400.npz` (8-bit emb + rank-2 patch) | 1.4217 | -0.0833 | 9.00 |
| `kaggle_hero_v32_scales_emb4.npz` (4-bit emb, no patch) | 1.4450 | -0.0600 | 6.81 |

The 4-bit-emb + patch arm is smaller AND better than the shipped artifact: -0.074 nats for -0.50 MiB. The 8-bit
lineage still wins on quality alone (-0.083) but needs 2.05 MiB more. Shipping still needs the user's word.

## 2026-11-30 03:5x -- the v35 lineage on the 512-batch protocol, and a smaller v35

512 batches of `data/shards_valid` (2,097,152 tokens), CPU fp32, `--device cpu`, se 0.0053 on every row:

| artifact | nats (512) | vs shipped | MiB | vs shipped MiB |
|---|---:|---:|---:|---:|
| `model_ref_codes.npz` (pre-ship) | 1.5050 | -- | 7.451 | -- |
| `artifacts/v35_emb4.npz` (v35, 4-bit emb) | **1.3956** | **-0.1094** | **6.83** | **-0.62** |
| `artifacts/kaggle_hero_v35_gctrl16.npz` (v35, 8-bit emb) | 1.3849 | -0.1201 | 8.874 | +1.42 |
| `artifacts/kaggle_hero_v35_scales.npz` (v35, 8-bit emb + scale refit) | 1.3839 | -0.1211 | 8.874 | +1.42 |
| `kaggle_hero_v32_emb4_patch.npz` | 1.4307 | -0.0743 | 6.951 | -0.50 |
| `kaggle_hero_v32_scales_emb4.npz` | 1.4450 | -0.0600 | 6.814 | -0.64 |

`artifacts/v35_emb4.npz` dominates the shipped artifact on BOTH axes: -0.1094 nats and -0.62 MiB. It was made
post-hoc from the shipped-shaped 8-bit v35 file by re-encoding only the embedding table at 4 bits
(`_tmp/emb4.py`; +0.0112 nats over the 8-bit v35, the same price the v32 lineage paid, 0.0055 nats/MiB).

One thing that does NOT transfer: the per-row scale refit. On the 8-bit v35 file it buys -0.0013 (gate PASS);
on the 4-bit-emb file the same fit diverges upward (gross +1.036 at step 20, +1.159 at step 100, `logs/fit_v35_emb4.log`)
because a 4-bit table's per-row scale IS its quantisation grid, so moving the scale moves every code's meaning
while the ternary block gammas merely rescale a fixed code. Killed after 100 steps; the no-refit file is the
candidate.

Ship caveat that is not about nats: the wasm demo kernel reads 8-bit embedding rows only (the `--emb-bits`
path was deleted from `wasm/export_model.py` because `hst.c` has no nibble decode), so shipping either 4-bit-emb
candidate needs a ~30-line nibble decode in `hst.c` plus a page rebuild. The 8-bit v35 file runs in the current
kernel as-is, at 8.874 MiB.
