# The MIDI generator: what it is, what is wrong with it, and the two stages that fix it

Status: **stage 1 is implemented except 1.4; stage 2 is not started.** Numbers from the run:
`docs/MEASURED.md` 2026-12-10. 1.4 (top-k) measured as a null on note yield and on self-NLL and was
removed, not shipped.

## What exists now

| piece | where | number |
|---|---|---|
| model | `zoo/midi_model.py:36-38` | 3,664,320 params, d 320, 5 layers, 4 heads, ffn 480, rms, ALiBi, vocab 240 |
| stream | `zoo/midi_model.py:99` | four tokens per note: delta (0-63), note (64-191), velocity (192-199), duration (200-231); 232 = separator |
| artifact | `web/midi_model.bin` | 1.00 MiB, 2-bit ternary codes + one fp32 gamma per row |
| kernel | `web/midi.wasm` | 36,551 B, `wasm/hst.c` built for this shape |
| sampler | `web/midi_gen.js:50` | temperature only, one cached step per token |
| writer | `web/midi_gen.js:96`, `zoo/midi_model.py:53` | SMF type 0, no tempo event, one track |
| page | `web/midi.html` | two pre-rendered pieces (869 and 1,123 notes) plus a generator card |
| held-out | `docs/NUMBERS.md:50` | 1.3696 bits/token = 4.109 bits/note against order-3 Markov 2.905 |
| speed in the tab | `docs/MEASURED.md` 2026-12-04 03:5x | 921-2,058 tok/s, 400 notes under one second |

A note is thus three tokens at 20 ticks per delta unit (480 PPQ / 24), 8 velocity buckets of 16
(`vel = (bucket-192)*16+16`, so 16..128), and a pitch range of 0..127, of which the two shipped pieces
use 5-97 and 32-80.

## What is wrong, in the order a listener hears it

1. **Every note lasts exactly 120 ticks.** `web/midi_gen.js:102` and `zoo/midi_model.py:67` write
   `division / 4` for every onset. The model never expresses duration, so a chord, a pedal point and a
   staccato are the same object. At 120 BPM that is 0.125 s, and the page's synth floors the hold at
   0.36 s (`web/midi_play.js:90`), so **every note the page plays is the same length**.
2. **Every piece starts from the same 64 tokens.** `web/midi_gen.js:11` is one fixed corpus prefix, and
   `sampler` defaults to it (`:50`). Two clicks at the same settings differ only after the first ~21
   notes, so the opening is always the same phrase.
3. **The sampler has one knob.** `temp` only. The text page learned this the hard way: a plain
   temperature softmax at the model's own floor repeats. Here a repeated token is not a repeated word,
   it is a wrong-shaped note, which `idsToNotes` (`:73`) then drops during resync: 160 notes requested
   yielded 147 in the recorded run, so ~8% of the sampled tokens never sound.
4. **No tempo event in the file.** `write_midi` writes none, so a DAW opens at 120 BPM and the page
   assumes 120 (`web/midi.html`, play handler). This agrees by accident and is a trap for the next
   change: a generated piece has no stated tempo.
5. **Velocity is 8 levels wide.** 16, 32, ..., 128. Accents cannot be expressed. The top bucket maps to
   128, not 127.

## Stage 1: no retraining, no new artifact (~90 minutes, CPU only)

Touches only the writer, the sampler and the seed table. The model and both `.mid` files stay as they
are.

**1.1 Note duration from the next onset of the same pitch.**
In both writers, replace the constant with `dur = clamp(next_onset_same_pitch - tick, 30, 2*division)`,
where `next_onset_same_pitch` is the next tick at which that pitch sounds again, and the cap is the end
of the piece. Keep the existing drop rule: a re-strike that lands before the current note-off is still
dropped, so the parser still reads back the same note count.
Files: `web/midi_gen.js:96-115`, `zoo/midi_model.py:53-82`.
Check: `python -m pytest tests/test_midi_gen_js.py -q` still passes byte-identical, and a new assertion
in the same test states that the six-note fixture contains at least three distinct durations (today all
six are 120).

**1.2 The page must let a short note be short.**
`web/midi_play.js:90` floors the hold at 0.36 s. Lower the floor to 0.09 s (the 20-tick delta unit at
120 BPM is 0.021 s, so 0.09 s is still four units) and keep the 2.0 s cap. Without this, 1.1 is
inaudible in the page and only visible in a DAW.
Check: generate 160 notes, then measure the sounding-duration spread in the page's own stats line, not
by ear alone.

**1.3 Eight seed prefixes, not one.**
Bundle 8 prefixes of 64 tokens sampled from `data/shards_midi_valid` (offset 0, 64k, 128k, ... so they
are different files), write them as `export const SEEDS = [...]` next to `SEED`, and pick
`prefix = SEEDS[seed % SEEDS.length]` in `sampler`. Keep `SEED` as `SEEDS[0]` so nothing else breaks.
Table cost ~2 KB of JS.
Check: two clicks with different seeds must differ inside the first 21 notes. Measure: count the longest
common prefix of the two token streams; gate is < 12 tokens.

**1.4 Top-k on the sampled distribution. DONE, MEASURED, REMOVED.**
Add `topk` to `sampler` (default 32), applied before the softmax. One slider is not added: the page's
two controls stay `notes` and `temp`.
Gate, in this order: (a) token->note yield must not fall below today's 147/160 at temp 0.90, 160 notes;
(b) the model's self-NLL on its own 1,200-token samples must not rise by more than 0.02 bits/token;
(c) only then does the user listen. A number that fails (a) or (b) is a null even if it sounds fine on
one seed.
Probe: `_tmp/midi_quality.py` (write it; 30 lines: `sample` 5 seeds, compute yield and self-NLL through
`zoo.midi_model.evaluate`).

**1.5 Write the tempo.**
Emit `FF 51 03 <us per quarter>` at tick 0 for the bpm the page will play (120), so the file states what
the page assumes. Both writers, same bytes, same test.

**What stage 1 does not fix:** the eight velocity buckets (a model limit) and the fact that the two
shipped pieces keep their old constant durations. Regenerating A and B with the new writer is a
`zoo.midi_model --compose` pair per piece and is worth doing last, because it changes committed files
the docs quote (869 and 1,123 notes).

## Stage 2: retrain with a duration token (done 2026-12-10)

Result: held-out 1.2583 bits/token = 5.033 bits/note against an order-2 Markov table of 3.2961
bits/token = 13.184 bits/note on the same four-token stream. Sampling on the page now reads a 1.00 MiB
artifact (3,664,320 params, d320, 5 layers, 43,000 steps, 361 ms/step, 1.00 epoch of the 709M-token
corpus). Pieces A and B were regenerated from the new checkpoint and keep their old note counts and
pitch ranges (869 notes, pitches 5-97; 1,123 notes, pitches 32-80).

Stage 1 still sounded flat: the length was a rule about the next onset, not something the model knew.
The shape below was chosen from measured step times on the real corpus, one rung at a time
(`_tmp/probe_shards`, 60 steps): d256/4 = 218 ms, d320/5 = 383 ms, d384/6 = 574 ms. Chosen: **d320,
5 layers, 3,664,320 params, 43,000 steps at 383 ms = 4.6 h**, which is one pass over the re-tokenised
corpus (~709M tokens). The smaller model would have seen 1.5 epochs, the bigger one 0.6: at this token
count the corpus is the oversupply, so capacity wins over repetition.

- Vocab is now: delta 0-63, note 64-191, velocity 192-199, **duration 200-231** (32 buckets of 20
  ticks, so 20 ticks to 640 ticks at 480 PPQ), separator 232, vocab 240. `VOCAB`, `DUR`, `SEP` in
  `zoo/midi_model.py`, `to_ids` and `ids_to_notes` carry the fourth field, `tests/test_midi_tokens.py`
  pins the round trip.
- Corpus re-prepare: `python -m zoo.midi_model --prepare -1` over 39,898 distinct files, 532M tokens.
  This reads a 1,015 MiB local dump; the dump is not in the repo.
- Train: 32,477 steps at 206 ms/step is 1.86 h on the 1650 SUPER, one GPU job, dry-run 20 steps first.
- Gate: held-out **bits/note** must beat 4.109 at equal tokens. Bits/token is not comparable across a
  different vocabulary; state the conversion in the same table.
- Follow-on work, all mandatory once the artifact changes: `web/midi_model.bin` + `.json`, the card in
  `web/midi.html`, `docs/NUMBERS.md:50-51`, a `docs/MEASURED.md` section (append, never edit), and
  `python -m tools.skeleton`.

## Not in scope

Multiple tracks or channels, GM programs, swing, a tempo map, a key signature, and a bigger model. The
page's synth is four harmonics (`web/midi_play.js`), so instrument choice would not be heard anyway.

## Verification for the whole of stage 1

```bash
python -m pytest tests/test_midi_gen_js.py tests/test_midi_render.py -q
node _tmp/check_midi_gen.mjs                  # sample, write, parse back, play
python -m tools.skeleton && python -m tools.check
```

Then, in the browser: 160 notes at temp 0.90 three times with three seeds, and one 400-note piece
downloaded and opened in a DAW. The DAW check is the only one that proves the file, not the page. Report
the numbers that changed (yield, longest common prefix, duration spread) in `docs/MEASURED.md`.
