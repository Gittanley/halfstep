# halfstep

> **Every line of code and documentation in this repository was written by an AI agent** — a coding agent
> running in a terminal, directed by one human who set the goals, chose what to spend compute on, and paid
> the electricity. The human does not hand-write the code, and did not hand-write the tables.
> Treat what you read here like a lab notebook from a machine: every number has a command behind it, and
> the ones that failed are recorded next to the ones that worked. Verify before you believe us.

A 30M-parameter language model whose body weights are ternary (-1, 0, +1), trained from scratch on one
consumer GPU, and then **priced**: every lever of the training stack — optimizer, quantisation, boundary
mechanism, step shape, precision, algorithm — is measured end to end in held-out cross-entropy (nats) and
in wall-clock, and written down as a formula with its gate. The model itself is small enough to run in a
browser tab at 70-120 tokens/s on one CPU core.

Two things live here:

1. **A measured ternary training stack.** `trainer/` (PyTorch), `bench/` (~190 measurement programs),
   `tools/` (scheduler, preflight gates, timers), `docs/` (math, measurements, plan, literature).
2. **A browser demo of the result.** `web/` — an 8.49 MiB ternary model, a 46 KB WebAssembly kernel with
   no libc, and a SentencePiece BPE encoder reimplemented in JavaScript.

## Demos in a browser tab

Three pages, no server logic, no installation. Each one downloads its own artifact and runs it locally.

| demo | what it does | link |
|---|---|---|
| text model | the 29.6M ternary model writes TinyStories prose, ~100 tok/s on one thread | <https://gittanley.github.io/halfstep-demo/> |
| MIDI generator | the same kernel at d256/layers4/vocab208 samples new piano pieces and plays them | <https://gittanley.github.io/halfstep-demo/midi.html> |
| neural compressor | a 6.3M byte-level model codes text to 1.76 bits/byte and checks gzip on the same input | <https://gittanley.github.io/halfstep-demo/compress.html> |

Every measurement behind those pages is on <https://gittanley.github.io/halfstep-demo/numbers.html>. To run
the same pages from this clone: `python -m http.server 8799 -d web`, then open <http://localhost:8799/>.

## Try it in two minutes

```bash
pip install -r requirements.txt       # torch, numpy, sentencepiece; 4 GB with CUDA

# 1. the laws, re-derived from the recorded curves (~1 s, CPU, no data needed)
python -m bench.law_check             # prints "VERDICT PASS: 26 identities"

# 2. the gates this repo runs on itself (doc freshness, artifact checks, lint, laws)
python -m tools.check                 # ~10 s, prints "VERDICT PASS"

# 3. the suite: 923 tests, ~6.5 min. In a bare clone 816 pass, 13 skip, and 93 fail
#    for one reason: they read the 10 GB corpora or the local nvcc builds, both gitignored.
#    docs/RUNBOOK.md rebuilds them.
python -m pytest tests -q
```

The browser demo has its own section below, after the measurements: the model's prose is the weakest
thing in this repository and it should not be the first thing a reader forms an opinion from.

## Headline numbers

| what | number | where it is measured |
|---|---|---|
| parameters | 29,639,680 | `trainer/configs.py` reference rung |
| body weights | ternary, 2 bits/code + one fp32 scale per row | `trainer/qat.py`, `trainer/q158.py` |
| local training (GTX 1650 SUPER, fp32) | 94,545 steps × 4096 tok, 12.05 h, 8,925 tok/s | `docs/MEASURED.md` |
| held-out loss, local hero | **1.4888 nats** (perplexity 4.43) | `logs/train_resume.log` |
| held-out loss, Kaggle 2× T4 + fp16 | **1.4286 nats in 3.16 h** (68,105 tok/s) | `docs/MEASURED.md` |
| held-out loss, **shipped artifact** | **1.3956 nats at 6.83 MiB** (v35 hero, 4-bit embedding) | `docs/SHIP.md` |
| in-browser generation, 1 thread | **95–105 tok/s**, 6.7 G-MAC/s, logits match PyTorch to 6.7e-6 | `wasm/bench.js` |
| artifact: raw bytes → file bytes | file = **0.835 × raw ± 0.025** (zlib -9) | `docs/MATH.md` 1.49 |

Lever prices, each against its own control at the reference rung (3000 steps, `--qat acts`, seed sd of a
val is 0.0107 nats — anything smaller is not a result):

| lever | nats | note |
|---|---|---|
| Muon instead of AdamW (`muon_batch_noemb`, lr 0.01) | **−0.2448** | costs 1.34× step time |
| AdamW + mass controller (`--g-ctrl 16`) | **−0.2227** | costs 1.04× step time |
| boundary mechanism (AdamW, 700 steps) | **−0.1328** | free |
| step mask / per-weight magnitude shaping on Muon | −0.0009 | null, and 1.39× step time |
| embedding 8 → 4 bits | +0.0129 | buys −2.05 MiB |

The interesting part is not the size of those numbers, it is which ones were *supposed* to work and did
not: see [docs/GRAVEYARD.md](docs/GRAVEYARD.md), where each refusal has the number that refused it, and
[docs/MATH.md](docs/MATH.md) for the laws that survived (with their falsification tests).

## The demo

```bash
python -m wasm.bundle_page             # builds web/halfstep.html (11.5 MiB, self-contained)
start web/halfstep.html                # or double-click it: it starts generating prose immediately
```

`web/halfstep.html` embeds the 8.49 MiB model, the 46 KB kernel and the tokenizer table, so it runs from
`file://` with no server, one thread, no WebGPU: **75 tok/s, 4.5 G-MAC/s, ~32 MiB of memory**, and its
logits match PyTorch to 6.7e-06. The split version (`web/index.html`) fetches `web/model.bin`,
`web/hst.wasm` and `web/vocab.json` over HTTP and is the faster way to iterate. The BPE encoder is
reimplemented in JavaScript and matches SentencePiece on 200/200 held-out lines. Online copy:
<https://gittanley.github.io/halfstep-demo/> — what it writes is a 30M model's text: one TinyStories-length
story, ending at the model's own end-of-text token, for the reason given under "What does not work".

## What does not work, and why

This is the part a reader should trust most, because it is the part that cost the most to learn:

- **The prose is one story long, and that is the model, not the demo.** A 30M-parameter ternary model
  writes a coherent TinyStories-length passage (~150 tokens, e.g. *"Lily said, 'I can't climb the tree, but
  I want to succeed.'"*) and then starts repeating the same plot beat with new nouns. That is the ceiling
  of the checkpoint, not a sampler setting: it reproduces at temperature 0.45–0.7, top-k 5–40 and
  repetition penalty 1.0–1.15. (An earlier version of this file claimed the model "invents words" after 40
  tokens. That was a bug in the model exporter — every block matrix shipped at 63% scale — not the model,
  see `docs/MEASURED.md` 2026-11-30 04:4x. The export now has a test that decodes the binary back and
  compares it to the artifact tensor by tensor.)
- **Better held-out loss does not buy better prose.** The artifact repaired to 1.4307 nats generates
  *worse* free-running text than the artifact it replaced (1.5050) — 3.0σ worse on 14 paired seeds. Post-hoc
  repair minimises teacher-forced loss on one held-out draw, which does not order generation quality.
- **Most per-weight levers die on Muon.** A boundary mechanism worth −0.1328 on AdamW becomes +0.4041 on
  Muon; the step mask is a null on Muon (−0.0009) and costs 1.39× step time. Spectral normalisation
  eats per-weight magnitude. The levers that survive change *which function* the optimizer applies.
- **Horizon changes the sign of a controller.** `--g-ctrl 16` is −0.1498 at 700 init steps, −0.2227 at
  3000, and **+0.1440** at 60,000 steps of plain training: once the bump mass falls below its own
  equilibrium the controller keeps the amplitude clamped and only flips settled codes.
- **fp16 is a Kaggle-only lever.** 5.1× faster on a T4 (tensor cores), 4.4× *slower* on the GTX 1650
  SUPER, which has none. A bigger batch is worse per token on both (step time is linear in batch: the
  trainer is bound per token, not per tile).
- **Tensor-core int8 GEMM was measured and shelved.** A naive `mma` kernel reached 0.73 T-MAC/s against
  the dp4a path's 0.93 — weeks of work for a kernel that is not the bottleneck, so it is written down
  as a refusal rather than attempted.
- **An epoch is 12 hours here.** That is why every lever is priced in nats *per wall-clock second*, and
  why a −0.01 lever is only bought when its step cost is zero.

The full list, each with the number that refused it, is [docs/GRAVEYARD.md](docs/GRAVEYARD.md).

## What is new here, and what is not

Honest inventory, because a repo written by a machine must not overclaim:

- **Published equivalents exist.** The loss-vs-tokens curve `nats(D) = A + B·D^-c` is Kaplan/Chinchilla
  shaped; our annealing gain is WSD/cooldown shaped; our token-equivalent pricing is AlgoPerf shaped.
  These rows are marked as *known* in [docs/PAPER.md](docs/PAPER.md) §7 (related work), which also lists
  the eight sources that were actually fetched.
- **We believe the following have no published equivalent** (each with a falsifier in the repo): the
  boundary/step-mask commutation law (a per-weight lever survives only on the side of the optimizer's
  normalisation), the reach law `reach = (lr/γ)(1+a)`, the composition law
  `gain(A+B) = g_A + g_B + κ(1−cos)|g_A|`, the two-term step-time law `t = MACs/R + t0`, the launch-bound
  decode law, and the patch-reach hump for post-hoc artifact repair.
- **The browser demo is not a research result.** It is the artifact made inspectable: 8.49 MiB of ternary
  codes, one thread, no SIMD tricks beyond `-msimd128`, ~100 tok/s.

## Layout

```
trainer/     model, QAT (ternary/int8), optimizers (AdamW, Muon + batched Newton–Schulz),
             controllers (mass, open-loop, step mask), export, eval, training loop
bench/       ~190 measurement programs: laws, ladders, screens, artifact repair, tokenizer checks
tools/       scheduler with a GPU lock and a job queue, preflight gates, timers, memory guard
wasm/        hst.c (freestanding WebAssembly kernel), JS harness, model/vocab exporters
web/         the demo page, the exported model and vocabulary
tests/       923 tests: laws, optimizers, export round trips, tokenizer parity, gates
docs/        MATH.md (laws + falsifiers), MEASURED.md (runs and verdicts), PLAN.md, GRAVEYARD.md, ...
```

## How this repository is kept honest

Three habits, all automated:

- `python -m tools.check` fails on stale generated docs (`docs/SKELETON.md`, `docs/INDEX.md`,
  `docs/LAWS.sexpr`), on lint errors, on a broken scheduler queue, and on any silently swallowed error
  (`except Exception: pass`, `|| true`, a shell script without `set -e`).
- A flag that changes nothing unless another flag is set raises instead of training an identical arm
  (`trainer/train.py::_refuse_silent_flags`), and the scheduler refuses a command byte-identical to one
  already queued — an arm that reproduces another arm cannot answer a second question.
- Every measurement states its protocol and its seed floor. A delta below the floor is written down as a
  null, not dropped.

## The ask

This project has **no funding: 0 money and 0 paid compute**. Everything above was measured on one
second-hand GTX 1650 SUPER (4 GB) and Kaggle's free 30 GPU-hours a week. If you have spare GPU hours, a
spare agent budget, or a machine that idles, donating them moves this forward directly — the queue in
`docs/PLAN.md` is priced in minutes, and every entry names the question it settles. If you would rather
contribute code, the cheapest useful thing is a measurement that falsifies one of the laws in
`docs/MATH.md`; the falsifier is always named next to the law.

## Licence and provenance

Code: MIT (see `LICENSE`). Text and numbers: CC BY 4.0. The AI agent that wrote this repository is
disclosed at the top of this file on purpose — if a benchmark, a table or a comment looks too confident,
the protocol behind it is in `docs/MEASURED.md` with the seed floor and the run log, and the fastest way
to settle an argument with this repo is to re-run the command printed next to the number.
