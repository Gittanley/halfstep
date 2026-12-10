# The browser demo: a ternary 30M model in one WebAssembly thread

`web/index.html` runs the shipped artifact in the browser with no framework, no build step and no server
logic beyond static files. Serve the folder and open it:

```bash
python -m http.server 8799 -d web     # http://localhost:8799/
```

| file | bytes | what it is |
|---|---:|---|
| `web/model.bin` | 8,902,704 | the model: 2-bit ternary codes for every body matrix, fp32 scale per row, 4-bit embeddings (decoded once at init) |
| `web/hst.wasm` | 46,898 | the kernel (`wasm/hst.c`): `zig cc --target=wasm32-freestanding -O3 -msimd128 -mbulk-memory -nostdlib -Wl,--no-entry -Wl,--initial-memory=134217728 -Wl,--max-memory=268435456 -Wl,--export=__heap_base -Wl,--export=hst_init ...`; header version 4 adds an `rms` flag, version 3 files still load |
| `web/vocab.json` | 164,530 | the model's own 8192-piece SentencePiece table with its scores |
| `web/vocab.js` | 3,227 | the BPE encoder/decoder, reimplemented in JavaScript |

## The second page: compress text in the tab (`web/compress.html`)

`web/enwik8.bin` (1.67 MiB, 6,296,448 params, d384/6 rms+ALiBi, 256-byte vocabulary) is the byte-level
artifact; `web/coder.js` is `zoo/ac.py` ported (32-bit coder, 16-bit probability resolution) plus one
cached model step per byte, and the page codes, decodes and compares against `CompressionStream('gzip')`
in the same click. Measured in headless Chrome: 519 bytes -> 115 bytes = 1.7649 bits/byte, exact round
trip, 159 B/s through both directions (gzip: 317 bytes on the same input). Longer inputs reach
1.7147 bits/byte at 394 B/s in the node harness. Full numbers and protocol: `docs/MEASURED.md`
(2026-12-02 18:2x).

## Measured behaviour (headless Chrome, one thread)

| what | number | how |
|---|---|---|
| prefill (8 tokens) | 76.9 ms | `node wasm/bench.js` |
| generation | **9.5 ms/token** median of five (105 tok/s) | 64 tokens, `node wasm/bench.js --gen 64` |
| generation, 8-bit embedding control | 9.5 ms/token median of five | same binary, `_tmp/model8.bin` |
| throughput | 6.7 G-MAC/s (2 MACs per parameter per token) | same run |
| in the page, over CDP | **101.3 tok/s**, 64 tokens, load machine | `node _tmp/browser_check.mjs` |
| logits vs PyTorch | worst abs diff **6.7e-06**, same argmax | `wasm/ref_logits.py` + `wasm/bench.js --check` |
| tokens on the wire | exact: 200/200 held-out lines, 57,882 characters | `tests/test_wasm_vocab.py` |

Generation is 98.6% kernel dispatch: one forward pass is 0.0592 G-MAC = 0.075 ms at this card's fp32 SIMT
rate, against 5.40 ms measured, i.e. ~80 WebAssembly calls at ~67 µs each. The KV cache is a 16.0 MiB
fp32 arena for all eight layers at 512 context, i.e. **larger than the weights it saves work for**; below
batch 8 it loses to a plain recompute.

## Why the tokenizer is in JavaScript, and why it had to be BPE

`data/tokenizer/ts8k.model` is `model_type 2`, SentencePiece **BPE**, not unigram. Two earlier attempts
are worth recording because both looked plausible and both were wrong:

- A max-score **unigram Viterbi** over the same piece table scored *higher* than SentencePiece and still
  produced wrong text ("buttended willes"). That is the signal that the model is BPE: its scores are
  merge ranks, so a unigram objective is the wrong objective.
- Merging the **lowest**-scored pair first merged characters last and returned junk. SentencePiece's BPE
  merges the **highest**-scored adjacent pair first (score nearest 0 = earliest merge in training), applied
  to every occurrence, until no pair is in the table; whitespace is collapsed and NFKC-normalised first,
  and unknown characters fall back to `<0xNN>` byte pieces.

The result matches Python SentencePiece exactly on 200/200 held-out TinyStories lines on both the `ts8k`
and `wt2_8k` tables. The check is a test, so it cannot rot: `python -m pytest tests/test_wasm_vocab.py -q`.

## Reproducing the export

```bash
python -m wasm.export_model  --src model_ref_codes.npz --out web/model.bin --emb-bits 4   # 8.49 MiB, 29,639,680 params
python -m wasm.export_vocab  --src data/tokenizer/ts8k.model --out web/vocab.json
node wasm/bench.js --gen 32                                                  # parity, then timing
```

The 4-bit embedding costs +0.0117 nats at 512 held-out batches and 2.04 MiB of file. Free-running prose at
the page's settings (temp 0.65, top-k 40, penalty 1.1, 10 seeds x 200 tokens) reads 2.8827 +-0.0381
against 2.8618 +-0.0419 for the 8-bit form: a 0.5-sigma null. The kernel decodes the whole 4-bit table into
an int8 workspace once at init, so generation keeps the int8 row loop and measures the same 9.5 ms/token.

## Three bugs that cost a debugging round each (kept as warnings)

1. A guessed 1 MiB offset for the model inside WebAssembly memory lands **inside the data/BSS region**, so
   model bytes overwrote the static buffers. Copy at `__heap_base` (5,421,040 here), 16-byte aligned.
2. One **shared** KV pair for all layers makes layer *l* attend to layer 0's keys; parity looked fine at
   depth 1 and broke at depth 2. Per-layer arena fixed it, and `hst_layers(n)` exists to bisect that.
3. `hst_layers(0)` meant "all layers", so an "embedding only" check silently ran the whole model. Negative
   values now mean zero layers.

## One-click page and the public copy

`python -m wasm.bundle_page` inlines the kernel (base64), the tokenizer table and the 8.5 MiB of weights
into a single `web/halfstep.html` (11.53 MiB) whose inline module also starts generation on load, so
double-clicking the file produces prose with no server and no network. Verified from `file://` in headless
Chrome: state `generating`, 64 tokens, **85.6 tok/s**, 5.1 G-MAC/s, correct prose.
The same file is published at <https://gittanley.github.io/halfstep-demo/> (measured there through CDP:
87.9 tok/s, 5.2 G-MAC/s). The training repository is public at
<https://github.com/Gittanley/halfstep>.


## 2026-11-29 23:5x -- what the page's loss number means, and the two fixes behind the prose

- The number is the shipped artifact's held-out loss at the primary protocol: **1.505 nats, ppl 4.50, 512
  batches = 2.1M tokens** of `data/shards_valid`. The page previously printed 1.49 (the 32-batch draw).
- Generation is not held-out: the model's NLL on its own 200-token samples is **2.36 / 2.87 / 3.34 nats** at
  temperature 0.5 / 0.8 / 1.0, and greedy decoding loops. Prose degrades after roughly 40 tokens; that is
  the model, not the kernel (logit parity 8.6e-06).
- `<|endoftext|>` is not a single token in ts8k (pieces 380 `▁<`, 381 `|>`, 382 `▁<|`, 384 `endoftext`), so
  it is now detected by token id (`makeVocab(...).eosIds`) and the story is cut at its first piece; the
  marker no longer appears in the prose and stories no longer glue together.
- Default temperature is 0.7. Probe: `node _tmp/quality.mjs --tokens 200 --temps 0.5,0.8,1.0`.

## 2026-11-30 00:1x -- which artifact the demo ships, and why the prose stops at 40 tokens

Measured, not eyeballed (`docs/MEASURED.md`, `## 2026-11-30 00:1x`): the Kaggle-repaired artifacts carry
better held-out loss (1.4307-1.4217 vs 1.5050) and generate WORSE free-running prose (self-NLL
2.97 vs 2.85, 3.0 sigma over 14 seeds). The demo therefore keeps `model_ref_codes.npz`, and the page's
"held-out loss" row is that artifact's number.

Sampler defaults are temp 0.55, top-k 20, repetition penalty 1.1 (best distinct-2/repeat pair in the
grid). Each story is cut at 40 tokens and the page starts a new one, so the slider buys more stories
instead of one drifting ramble. At those settings the page measures 71.6 tok/s and 4.3 G-MAC/s in
headless Chrome; a longer run keeps grammar for about a clause and then invents words, which is the 30M
model's size showing.

`wasm/export_model.py` no longer has `--emb-bits`: the kernel reads int8 embedding rows, and the 4-bit
branch silently produced byte-fallback garbage.

## 2026-11-30 04:4x -- every prose number above this line was measured on a 0.63x model

`wasm/export_model.py` recomputed each block matrix's per-row `gamma` from dequantised weights, so the whole
browser model ran at 63% scale. It read 4.1511 nats on a TinyStories window where the artifact reads 1.1189,
and the user's pasted reference prose scored 3.26 nats instead of the 0.6691 it scores now. The parity test
did not catch it because the reference was derived the same way (see `docs/MEASURED.md` 2026-11-30 04:4x).

Consequences for this file:

- **"Prose degrades after roughly 40 tokens" and "it invents words" are FALSIFIED.** Both were artifacts of
  the scale bug. On the faithful model a story runs to its own end-of-text token (617-695 characters,
  ~150 tokens) and the words are real: *"...Lily said, 'I can't climb the tree, but I want to succeed.'"*
- The 40-token cut in the page is gone: `STORY` is 160 and a story ends when the model says so.
- Everything about speed, memory, the kernel and the tokenizer stands; those were never weight-dependent.
- Self-NLL at the page sampler, 10 seeds x 200 tokens: shipped 4-bit artifact **0.7099** (d2 0.904,
  rep 0.056) vs pre-ship artifact 0.8334, and the page default moved to temp 0.6 / top-k 20 / penalty 1.05
  (0.6389 nats vs 0.7099 at the old temp 0.55 / penalty 1.1, paired 10 seeds). Reference prose
  teacher-forced: **0.6691 nats**.
- Live numbers: 9.48 ms/token (105 tok/s), page 101.3 tok/s, 6.0 G-MAC/s, page 11.53 MiB.
