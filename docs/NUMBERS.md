# Numbers

The work here is measuring how ternary weights behave, and turning each measurement into a change in the
code: faster, smaller, or a number corrected. Every row below carries the command that produced it and the
log that holds the run; `docs/MEASURED.md` is the full record -- 11,200 lines of dated protocols,
append-only, one section per experiment -- and this page is the index into it. No number lives here that
is not in there.

Each row is on enwik8 English prose with ternary weights unless it says otherwise. Off that distribution it
degrades: 4,000 B of markdown table rows from this page code at **3.5275 bits/byte**, a chaotic digit file at
**4.2834**. The nulls, the failed arms and the unrun targets are in `docs/MEASURED.md`, recorded as nulls
rather than dropped.

## 1. What is measured

| what | number | command that produced it | log |
|---|---|---|---|
| prose compression, whole held-out file | 100,000,000 B -> 18,738,715 B = **1.4991 bits/byte** | `python -u -m zoo.byte_lm_archive --model _tmp/enwik8_d384_30k.pt --d 384 --layers 6 --data data/shards_enwik8_test --n 100000000 --device cpu` | `logs/enwik8_100mb2.log` |
| the same, weights included, on a 1e9-byte basis | **1.5117 bits/byte** (1.50 MiB packed weights = 0.0126) | as above, + `_tmp/enwik8_d384_30k.pt` packed size | MEASURED `## 2026-12-02 02:3x` |
| decodable, not teacher-forced, 100 kB | 100,000 B -> 19,161 B = **1.5329 bits/byte**, round trip True | `... --data data/shards_enwik8_test --n 100000 --device cpu --exact --roundtrip --out _tmp/enwik8_exact100k.bin` | `logs/enwik8_exact100k_fast.log` |
| decode speed, one core | **83.5 B/s** (1,198 s each way) | same run | as above |
| short inputs are not penalised | 2,000 B -> 297 B = **1.1860**; 10,000 B -> 1,926 B = 1.5404 | `... --n 2000 --exact --roundtrip`, `--n 10000` | MEASURED `## 2026-12-02 17:2x` |
| in a browser tab, offline, no upload, no per-file training | 519 B -> 115 B = **1.7649 bits/byte**, gzip 317 B = 4.886, round trip exact, 159 B/s | serve `web/`, open `compress.html`, paste, press the button | MEASURED `## 2026-12-02 18:2x` |
| the same path from node | 4,000 held-out B -> 858 B = 1.7147, exact, 394 B/s | `node _tmp/check_roundtrip.mjs web/enwik8.bin web/hst.wasm <file>` | `logs/` same section |
| Training the embedding through its 4-bit grid | held-out 1.3782 -> 1.3816, **+0.0034 nats** at 2,000 steps, and 1.1356 -> 1.1390, **+0.0034 nats** at 8,000 steps (both inside the noise) | `python -m trainer.train --qat acts --qat-emb4 --steps 2000 ...` |
| CUDA graph on the training step | dense **1.016x** (400.3 -> 393.8 ms/step), a null; the integer path cannot be captured because `trainer/inttorch.py:83` reads `float(smax)` to the host | `python -m bench.graph_step --device cuda --fp32` |
| The flagship body size on a 4 GB card | 97,981,056 params runs at **2,182 tok/s** in 2,549 MiB (batch 2); batch 4 spills and drops to 280 tok/s; 20 G tokens therefore costs **106 days** locally; the same body on 2xT4 measures **19,445 tok/s**, so 20 G tokens is **285.7 GPU-hours = 9.5 weeks** of the free quota (a 2xT4 session bills as one) | `python -m trainer.train --rung smol135 --batch 2 --steps 30 ...` |
| GPU energy per training step, ternary int against fp32 kernels | **2.745e-3 J/token** against 4.532e-3 = **1.64-1.65x less energy**, and 28,413 vs 21,180 tok/s = **1.34-1.42x faster**, at the `small` rung (13,772,544 params, batch 12 seq 512, full fwd+bwd+optimizer step); power 78-83 W against 95.8-96.0 W, idle 25.9 W; two runs, same sign | `PYTHONPATH=. python -m bench.gpu_joules --step` (1 min, one GPU) |
| GPU energy per MAC, ternary int against fp32 | **1.60-1.65x less energy per MAC**: ternary int 67.4 W at 1,281.6 G-MAC/s = 5.263e-11 J/MAC against fp32 98.7 W at 1,173.4 G-MAC/s = 8.413e-11; marginal over the 26 W idle 3.19e-11 vs 6.15e-11 (**1.93x**), and the int path is 1.09-1.14x faster; fp32 sits at its 100 W cap, the int path does not | `PYTHONPATH=. python -m bench.gpu_joules` (2 min, one GPU) |
| the same decode as a native process, under 32 MiB | 100,001 held-out B -> 19,185 B = **1.5334 bits/byte** (681.7 B/s encode, 682.6 decode); **decode** peak working set **14,956-15,032 KiB** streamed at 100 kB, **15,840 KiB** at 1 MB, **13,960 KiB** on the buffered build, encode 14,012-15,964 KiB, private 23,396-25,348 KiB; 1,000,001 B -> 188,823 B = **1.5104**; round trip exact, 3 rounds byte-identical | build per `native/README.md`, then `native/hstcodec encode / decode --model native/enwik8_d384.bin` |
| input outside the training distribution | 4,000 B of `web/midi_a.mid` -> 4,311 B (8.5862) with the byte LM alone, **1,858 B = 3.6793** with `--fallback` | `native/hstcodec encode --fallback`, `tests/test_native_order1.py` |
| model size, bytes on disk | 6,296,448 ternary params = **4.245 bits/param ~ 3.3 MB** fp32-free | `zoo/export.py` (packed 2-bit codes + one fp32 scale per row) | MEASURED `## 2026-11-2x` |
| ternary against fp16, matched params and tokens | micro: 0.3651 vs 0.3481 nats (**+0.0170**), 28,776 vs 47,377 tok/s; tool EM 0.990 vs 0.920 at 5.3M | `--int` vs `--no-qat`, same shards/steps/seed | MEASURED `:4118-4215` |
| ternary against fp16 at 29.6M | **+0.0096 nats** | the TinyStories ladder, both arms | MEASURED `## 2026-11-2x` |
| post-training ternary on a finished checkpoint (CAT-Q) | fp 0.9720 -> **1.2812 nats** (+0.3092) with 248,832 fitted factors; the naive per-row rule that preceded it was 3.6621 | `python -u _tmp/catq_ptq.py` | MEASURED `## 2026-12-06 -- CAT-Q post-training ternary` |
| CAT-Q moved to SmolLM2-135M | **does not transfer**: fp 3.1733 -> ternary init 16.0862 -> best post-training **5.3185 nats** (+2.15 from fp; the 14M model was +0.19); layer-wise reconstruction a complete null (final = init to 4 digits) | `kaggle/catq_smol/catq_smol_layer.py` on 2xT4 | MEASURED `## 2026-12-09` |
| QAT warm-start on SmolLM2-135M (quantiser in the graph) | beats CAT-Q but the price is real: fp **3.3298** -> qat **3.9796** = **+0.6498 nats** over 3,000 steps (best-val points +1.0655); vs +0.0096 from-birth at 29.6M (~68x); CAT-Q joint fit was +2.1452, raw ternary init 16.09 | `kaggle/catq_sft/sft_smol.py` on 2xT4 (`--pos-enc rope`) | MEASURED `## 2026-12-09 -- smol135b-sft rerun` |
| tool calls on a 5.3M model | `EXPR:` evaluates to gold on **80/80**, tool EM **0.990** vs plain EM 0.010 | `python -m bench.symbolic_math` harness | MEASURED `:4118` |
| deterministic reruns | two 200-step `tiny` runs **byte-identical** loss lines | `python -m trainer.train --rung tiny --steps 200 --device cpu` twice, `cmp` | MEASURED `## 2026-12-02` W5 |
| kernel rewrites are free, proven not asserted | STE 1.065x at **+0.0000 nats** (40-step loss lines byte-identical) | `python _tmp/ste_ab.py` | MEASURED `## 2026-12-02 23:2x` |
| the attention rewrite is exact | max abs difference **1.863e-09** over 21 (ctx, head_dim) shapes | `_tmp/attn_check.c` | same section |
| rope positions and grouped KV heads in the kernel | max abs logit difference **3.63e-03** over 8 positions (random d=64/2L/4-head/n_kv=2 model, the fp32 floor, not a bit-exact claim); **16.2x** closer to the rotated reference than to the unrotated one, argmax equal at every position | `PYTHONPATH=. python -m pytest tests/test_wasm_rope_gqa.py -q` | MEASURED `## 2026-12-04 12:2x` |
| SmolLM2-135M loads into `TinyLM` and matches `transformers` | max abs logit difference **4.768e-05** over 256 positions, argmax equal (gate 1e-4; torch's RMSNorm eps 1.19e-7 instead of the base's 1e-5 reads 1.279e-02 = 372x, and skipping the rope row interleave reads **1.282e+01**) | `PYTHONPATH=. python -m pytest tests/test_llama_parity.py -q -s` | MEASURED `## 2026-12-04 13:0x` |
| the fused swiglu MLP in the kernel is the torch step | max abs logit difference **6.235e-03** vs torch (fp32 floor on that shape 5.25e-03, not a bit-exact claim); the gate-only mutant the fix removes reads **2.132e-01** = **34.2x**, argmax equal at all 8 positions | `PYTHONPATH=. python -m pytest tests/test_wasm_swiglu_parity.py -q -s` | MEASURED `## 2026-12-04 14:1x` |
| ternary weights, 4,000 steps after ternarisation | held-out **1.0180 nats** vs fp16 source 0.9798 (**+0.0382**), from 1.0315 at 2,000 steps: crossed the 1.03 keep line, still descending at the cut | `PYTHONPATH=. python -m tools.jobs run qat-decide4k --steps 4000 --seeds 1 --yes` | `logs/qat-decide4k-20261204-132521.log` |
| the 2,000-step miss is the grid, not the schedule | fp control from the same 30,000-step source, same 0.7e-3 schedule, same 2,000 steps, `--qat none` -> **0.9755 nats** (better than the source by 0.0043), so the matched grid price is **+0.0560** (1.0315 - 0.9755); the 4,000-step 1.0180 has no fp control yet | `PYTHONPATH=. python -m tools.jobs run fp-decide2k --steps 2000 --seeds 1 --yes` | `logs/fp-decide2k-20261204-145629.log` |
| the grid's price at 4,000 steps, matched | fp control 0.9674 vs ternary 1.0180 = **+0.0506** nats (was +0.0560 at 2,000); it shrinks 0.0054 per doubling while the fp control gains 0.0081, so most of the 4k arm's gain was the longer cosine | `PYTHONPATH=. python -m tools.jobs run fp-decide4k --steps 4000 --seeds 1 --yes` | `logs/fp-decide4k-20261204-153208.log` |
| the ternary rule has a cheaper exact form | `(r>=t)-(r<=-t)`: 19 retired instructions vs 71, **z3-unsat** to differ for all reals | `_tmp/qformula.py` (z3 + numpy grid + unicorn) | MEASURED `## 2026-12-02` row F14 |
| the int32 accumulate cannot overflow at our shapes | 1,024-term row, `big > 2**31-1 or big < -2**31` -> **unsat** | `_tmp/proof_probe.py` | same |
| MIDI model, on disk | 3,664,320 params, **1.00 MiB** packed ternary, 1.2583 bits/token vs order-2 Markov 3.2961 | `python -m zoo.midi_model --steps 43000 --d 320 --layers 5 --save _tmp/midi_v2.pt`, then `python -m wasm.export_model` | MEASURED `## 2026-12-10` |
| MIDI generation in the tab | 480 tokens in 0.5 s (921 tok/s), 1,200 in 0.6 s (2,058 tok/s); 0.53 MiB table fetched, nothing uploaded | `node _tmp/check_midi_gen.mjs`, `node _tmp/time_midi_gen.mjs` | MEASURED `## 2026-12-04 03:5x` |

## 2. Check it yourself

```bash
python -m tools.check                                   # 8 gates, 923 tests, ~6 min
python -m pytest tests -q -k "not bit_exact and not no_register_spill and not chunked_tokenisation and not reproduces_the_recorded"   # 160 s
python -u -m zoo.byte_lm_archive --model _tmp/enwik8_d384_30k.pt --d 384 --layers 6 \
    --data data/shards_enwik8_test --n 2000 --device cpu --exact --roundtrip --out _tmp/check.bin
node _tmp/midi_parse_test.mjs                           # both MIDI pieces, note counts and tick spans
node _tmp/check_midi_gen.mjs                            # the generator card: sample, write, parse back, play
```

## 3. The pages

| page | what it shows |
|---|---|
| `web/index.html` | 29.6M ternary model writing TinyStories, in the tab, no GPU |
| `web/compress.html` | the compressor on text you paste, decompressed in the tab, no upload |
| `web/midi.html` | two 1.9M-parameter ternary pieces, played from their `.mid` files by a small in-page synth; a third card samples new ones here |
| `web/numbers.html` | this list, with the commands |

These pages fetch their binaries. `web/halfstep.html` is the one-click variant with the model inlined, and
nothing typed leaves the tab on either form.
