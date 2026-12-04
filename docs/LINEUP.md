# The ternary line-up: what we point the same stack at, and the number each one has to produce

The complaint this answers: a ternary 30M language model can look like a toy because a language model is
already hard to judge. So the same machinery — ternary weights with per-row scales, fp32 first and last
layer, the artifact format, the WASM runtime, the measurement discipline — gets pointed at problems where
"good" is a number that exists independently of us.

Rules for every item, no exceptions:

1. It rides the existing stack: `trainer/` STE and scales, `trainer/export.py` artifacts, `wasm/` for
   anything that should run in a browser. No second training framework.
2. It reports **bits or nats per event** against a published or trivially computable baseline (Markov,
   material, pixel predictor, analytic physics). A demo with no baseline is a demo, not evidence.
3. It reports its own bytes and its own speed. "Small" means KiB, quoted.
4. GPU time is quoted before it is spent, and it queues behind the LLM lane.

## Tier A: cheap enough to finish in one sitting (do these first)

| item | artifact | the number | baseline | cost |
|---|---|---|---|---|
| **MIDI composer** ✅ DONE | 1.89M ternary transformer (3 tokens per note) | bits/token on held-out files | order-3 Markov **2.905** bits/token | **1.5670 bits/token (-1.338, -46%)** in 60 min, and it writes a playable `.mid`; on the full deduped corpus (532M tokens, 12x) the same shape reaches **1.3696** (-0.198 at equal shape, queue id 186) |
| **1-bit MNIST** ✅ DONE | 239.1 KiB packed + 6.2 KiB wasm | 0.9801 vs fp32 0.9836 (2.5-3 se); dead zone null | fp32 same-shape net 2,592 KiB | done, `web/mnist.html` |
| **1-bit CIFAR** ✅ DONE | ternary CNN | top-1 at 1 bit | fp32 same-size net | **85.91% in 258.8 KiB** vs fp32 86.53% in 3,766 KiB | 16-21 min GPU |
| **Ternary byte LM on enwik8** ✅ DONE | 6.3M ternary transformer, 1-2 MiB packed | **1.4518 bits/byte** total (archive 1.4392 + weights) at 2.6 kB/s in ~30 MB; with dynamic evaluation + mixing **1.4269**; whole 100 MB file **1.6249** incl. weights at 4.0 kB/s on one core | LTCB enwik8+decompresser: bsc **1.6689** (5 GB), mcm 1.4650, zpaq 1.4288, nncp 1.2435; rank-10 by size is 1.20 | 135 min GPU + CPU coding |
| **Arena law learner** ✅ DONE | 0.2-21.6 KiB ternary nets | motion recovered to **0.0998 px/tick** (2.4 KiB) and 0.0591 (21.6 KiB) vs naive 0.6273; the closed form is exact 0.0201 | the sim's own closed form, which is exact on wall-free rows | done, `zoo/arena_law.py --check` |
| **64 KiB chess** PARKED | ternary eval + 2-ply search | Elo and nodes/position vs material-greedy at 4 ply | material eval, and 4-ply material search | parked: an Elo needs a reference engine (Stockfish), and self-play Elo is not an independent number, so this row breaks rule 2 until such a binary is available |

## Measured and rejected (the rows that lost)

- **S2, d512/8L ctx 1024 on enwik8, 20,000 steps**: held-out **1.484 bits/sample** (queue id 177, 7,466 s).
  S0 (d384/6L) reaches 1.4518 on the archive test shard at 30k steps and 1.836 at 3k, so the 4.7x parameter
  count bought nothing at this horizon. Do not promote S2; the lever is steps and capacity together, measured
  again rather than assumed.

## Tier A measured so far

**Arena law learner** (`zoo/arena_law.py`). Truth is the sim itself: 655,360 one-tick transitions from 4,096
agents in an open arena, random actions, no firing. Scored on the wall-free rows, where the closed form is
exact, in world units per tick (1 unit = 1 mm, tick = 1/30 s, mean travel 2.9 px):

| arm | dpx | dpy | daim (rad) | packed | rel. error |
|---|---|---|---|---|---|
| closed form (exact) | 0.0201 | 0.0000 | 0.00000 | 0 B | 0.7% (cover-box push-out, not in the features) |
| naive constant velocity | 0.6273 | 0.6273 | 0.00000 | 0 B | 21.6% |
| ternary 8 | 0.3974 | 0.3129 | 0.02828 | 0.2 KiB | |
| ternary 32 | 0.1487 | 0.1661 | 0.01373 | 1.0 KiB | |
| **ternary 64** | **0.0998** | 0.0897 | 0.00699 | **2.4 KiB** | 3.4% |
| ternary 256 | 0.0591 | 0.0513 | 0.00394 | 21.6 KiB | 2.0% |
| fp32 64 (reference) | 0.0297 | 0.0210 | 0.00112 | 19.5 KiB | 1.0% |

The reading: 2.4 KiB of ternary weights reproduces the arena's motion to a tenth of a pixel per tick, six
times better than the naive guess and 3.4% of the distance travelled — but it never beats the closed form,
which is exact, and fp32 buys 3x closer at 8x the bytes. That is the capacity statement this item exists for.

**1-bit CIFAR** (`zoo/cifar.py`). The question was whether our own quantiser, not a paper's, holds up on
convolutional features. 15 epochs, identical data and optimiser for both arms:

| arm | top-1 | packed bytes | bits/param | wall clock |
|---|---|---|---|---|
| ternary (fp32 first conv, BN, classifier; every other conv ternary) | **85.91%** | **258.8 KiB** | 2.2 | 20.8 min |
| fp32 same shape | 86.53% | 3,766.3 KiB | 32.0 | 16.1 min |

0.62 points of accuracy for 14.6x fewer weight bytes, and the ternary arm is the slower of the two
(1.5 vs 1.1 min/epoch) because round-and-clamp is elementwise work that a 32x32 conv is too small to hide.
Bytes, not speed — the same conclusion MATH 1.23 reached for Newton-Schulz.

**Byte LM, word replacing transform (S5).** WRT replaces the 128 most frequent English words with single
bytes (`0x80-0xFF`, `0x00` escape, `zoo/wrt.py`, round trip checked). It shrinks the train stream to 87.1%
(78,391,878 of 90,000,000 bytes). At equal 3000 steps and the same 6.3M ternary shape: raw stream **1.836**
bits/byte held-out vs transformed stream 2.050 bits per coded byte × 1.153 = **1.778 bits per raw byte**, a
**-0.058** win at 3k steps. The 30,000-step arm that would move the archive record is queued (id 181).

**MIDI composer.** Corpus: 3,759 files tokenised (16.4M notes) into 49,163,688 train tokens and 2,479,835
held-out in `data/shards_midi{,_valid}`. Held-out Markov baselines on those same shards (add-0.2 smoothing,
counts from train only): order-1 **3.157**, order-2 3.158, order-3 **2.905** bits/token, order-4 3.106. The bar
is 2.905, not the 3.191 first estimated on 398 files.

Result of the arm (id 162, 6,000 steps, d256/4L = **1,890,560 params**, 202 ms/step): **1.5670 bits/token**
held-out, **-1.338 against the bar (-46%)** and 4.701 bits per note. The largest relative win of any zoo row.
It also composes: `python -m zoo.midi_model --compose out.mid` continues a seeded stream of real tokens and
writes an SMF type 0 file with the standard library, checked by parsing it back with the same reader (two
bugs found that way: the generated stream does not keep the seed's triple phase, and a re-strike before a
note-off drops a note). MEASURED 2026-12-01 11:4x.

Two pieces to listen to, both continued from real corpus tokens (temp 0.95 and 1.05):
`midi/ternary_piece_A.mid` (671 notes, 274 quarter notes, pitch 28-91) and `midi/ternary_piece_B.mid`
(533 notes, 511 quarter notes, pitch 29-84). `python -m zoo.midi_render <file.mid>` writes a .wav of the same
notes through a plain additive voice, if no synthesiser is installed.

## Tier B: real but gated on data we do not have yet

| item | what it needs | the number |
|---|---|---|
| **9mm gunshot generator** | a folder of real 9 mm WAVs (the user has one? ask). Without it the honest version is: fit a ternary net to a *physical* blast model (Friedlander N-wave + modal body resonances), which measures capacity, not fidelity | spectral distance (log-spectral centroid error, dB) to held-out realisations; bits/sample vs a linear predictor |
| **Learned image codec** | a photo set. The repo has 4 PNGs, which is not a corpus | bpp at matched PSNR against WebP |
| **1080p60 vision** | not a model first: a throughput law. 1920x1080x3 at 60 fps is 373 Mpx/s; the 1650 does 0.79 T-MAC/s fp32 SIMT, so a 30-MAC/px net is 11 G-MAC/s = 14x too slow without int8 tensor cores (P3.7, shelved) | measured ms/frame, then MACs/px that would fit 16.7 ms |
| **Tabular prediction** | any dataset with a known baseline | nats vs gradient boosting |

## Why the MIDI dump is the flagship

`J:/Downloads/Torrents/reithetrap's chaos midi collection ...` holds **90,951 MIDI files, 5.1 GB** — bigger
in file count than anything else in this repo. Measured on the first 400 files with a stdlib parser
(`bench/midi_corpus.py`, `--check` self-test, 398/400 parsed, 2 misframed chunks refused loudly):

    notes/file  median 3,711   mean 5,202   p90 10,187
    events/file median 11,133
    distinct GM programs 125   vocabulary 118 tokens
    Markov order 0: 4.660   order 1: 3.475   order 2: 3.191 bits/event

That is a real baseline in the project's own currency (bits/event, like nats/token), on a real corpus, with
a vocabulary small enough that a 1-2 MiB ternary model is not handicapped by the token table. A language
model cannot be judged at a glance; "this 1 MB file continues your MIDI at 2.8 bits/event" can.

## The one I add, and why it is the coolest thing here

**A ternary net that re-derives the arena's physics.** The arena has exact closed-form dynamics: motion
with friction, ray-cast cover, zone shrink, shot spread. So the ground truth is free and *exact*, which is
the one condition under which a neural net's capacity can be measured instead of vibed: feed it
`(state, action)` and ask for the next state, and the residual is a number in metres per tick that anyone
can check. Every other "our net learned X" claim has no exact reference. This one does.

It also closes a loop with the rest of the repo: the same question as MATH 1.40 (can a closed formula predict
training?) asked in the opposite direction — can a small ternary net recover a formula we already know? If it
recovers motion exactly and the ballistics approximately, that difference is a measured statement about what
4.6 kB of ternary weights can hold.

**Small but cool:** the 64 KiB chess engine. A ternary evaluation that lets a 2-ply search beat a 4-ply
material search at a fraction of the nodes is a claim with a scoreboard, and the whole engine fits in less
space than one of our language-model checkpoints.

## Order of work

1. MIDI composer (corpus is here, baseline is measured, GPU slot needed).
2. Arena law learner (no GPU, no data, exact ground truth).
3. 1-bit MNIST in the existing WASM demo (the canonical "ternary is not a toy" falsifier).
4. 64 KiB chess.
5. Gunshot synthesizer once a real sample folder is named; codec and 1080p60 after that.

## The compression row, measured (the one that beats a published number)

`zoo/audio_model.py` -- d384/6L, ALiBi, ternary weights, 6,296,448 params -- trained 30,000 steps on
`data/shards_enwik8` (90 MB of enwik8's 100 MB), then `zoo/byte_lm_archive.py` codes 199,680 bytes of the
test shard with the exact arithmetic coder in `zoo/ac.py`:

| coding | bits/byte | total incl. 1.50 MiB weights | MiB for 100 MB |
|---|---|---|---|
| plain | 1.4392 | 1.4518 | 17.16 |
| + dynamic evaluation (lr 3e-5) | 1.4271 | 1.4397 | 17.01 |
| + dynamic evaluation + 4 PAQ-class contexts | **1.4143** | **1.4269** | 16.86 |

Whole-file run (2026-12-02, the number a submission needs): the same checkpoint windowed over
**all 100,000,000 bytes** of `data/shards_enwik8_test` concatenated, 24,698 s at 3,852-4,041 B/s on one CPU
core, coded 99,999,744 bytes to 18,738,715 archive bytes = **1.4991 bits/byte**; + the 1.50 MiB packed
weights on the enwik9 1e9 basis = **1.5117 bits/byte**, i.e. 100 MB -> 17.87 MiB and 1 GB -> 178.7 MiB
projected. This path is teacher-forced (it reads bytes after the coded position), so its bits are real
but a decoder cannot recompute them; the decodable figure comes from `--exact`.

Placement against the Large Text Compression Benchmark (which ranks on total size only, no speed rule),
enwik8 column plus each program's decompresser size, so on our own 100 MB basis: bsc 3.25 **1.6689** at
5,000 MB, mcm 0.83 **1.4650** at 5,961 MB, zpaq 6.42 **1.4288** at 14,000 MB, nncp v3.2 **1.2435** at
7,600 MB, bzip2 2.3231 at 8 MB (https://www.mattmahoney.net/dc/text.html, Nov 29 2026). Our whole-100 MB
**1.6249** beats bsc's best configuration and is 3.6x faster than nncp, and loses to mcm, zpaq and nncp.
Earlier versions of this paragraph put bsc at "1.663 at <=32 MB": 1.663 is bsc's enwik8 number at its 5 GB
setting, and the memory class was wrong. The <=32 MB class claim is open until the native decoder (PLAN
11.1) replaces the 1.1 GB torch process -- the artifact is 1.5 MiB, the process is not. `~30 MB` is the model's footprint (25 MB fp32 master, 1.5 MiB packed), not the
process: the reference coder peaks at ~1.1 GB RSS (CPython + torch + batch buffers), and no small
interpreter for the packed artifact exists yet. It is NOT top-10 by absolute size (that line is
1.20 bpc = 15.0 MB, needing 70-100M params and A100-days) and NOT within the Hutter Prize clock (5,150-5,556
B/s single core vs our 2.6 kB/s). Recorded in `docs/MEASURED.md` (S0 + the mixing/dyn sections) and
`docs/PLAN.md` Part 9.

### The dump, measured (2026-12-01 13:2x)

90,985 .mid files, 3,257 MiB, tokenising at ~380,000 tokens/MiB. Two things a "bigger corpus" claim has to
survive first:

- **53.7% of the files are exact byte copies of another file** (48,861 of 90,985, 1,674 MiB). Near-duplicates
  with different bytes but the same note stream are negligible (1 file in 300). `--prepare -1` now hashes file
  bytes (`dedup=True`) and keeps one copy.
- **Metadata costs nothing.** The parser reads chunks but emits only note-on/off, so tempo maps, lyrics, sysex
  and controller spam never enter the token stream. Its only cost is parse time, ~20 ms/file, ~30 min for the
  whole dump.

Deduped result: **532,025,962 train + 26,450,446 held-out tokens from 39,898 files** in
`data/shards_midi_full{,_valid}` (the 49M row keeps its own shards so it stays reproducible). Raw would have
been ~1,239M tokens; the difference is repetition, not music.

Cost at the measured step: d256/4L, 16,384 tokens/step, 202 ms/step. Current row 3,000 steps/epoch = 20 min;
full corpus 32,477 steps/epoch = **1.8 h**; a d512/8L shape (~2.5x step) would be ~5 h/epoch. Arm **id 186**
(one epoch, d256/4L, 115 min) is queued to answer whether 10.8x more distinct tokens moves 1.5670 bits/token.

### The second dump, inventoried (2026-12-01 14:5x, not used)

`J:/Downloads/midi_dump` holds **181,222 .mid files, 5,751 MiB** (the first dump: 94,337 files, 3,257 MiB).
A 300-file hash sample against the first dump's 94,337 hashes puts the overlap at **5%**, so ~172,765 of these
files are new material and the two dumps together are ~212,000 unique files ≈ **3.0B deduped tokens** at the
measured 14.0k tokens per unique file. Recorded as inventory only: at 14x data-saturation for the current
1.9M-param shape, more files change nothing until the shape grows, and 3B tokens is a rented-cloud run
(~30M params, 385k steps/epoch). Cross-dump dedup is required before any such run (5% overlap here, 54% inside
the first dump).
