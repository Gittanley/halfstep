// The ternary MIDI model, sampled in the tab. One note is four tokens (delta, note, velocity, duration).
//
// Same kernel as web/compress.html: web/midi.wasm is wasm/hst.c (generic, reads shape from the file
// header); web/midi_model.bin is wasm.export_model.py's flat store (1.00 MiB, 2-bit ternary codes + one
// fp32 gamma per row) for d320/layers5/vocab240. Sampler ported from zoo/midi_model.py::sample, note mapping
// from zoo/midi_model.py::ids_to_notes, and the writer from zoo/midi_model.py::write_midi, so a file
// from this page reads back through bench/midi_corpus.py::parse. Measured parity against torch on the
// same packed artifact: max |diff| 2.0e-04 on logits of magnitude 12.0, same argmax.

// 8 real corpus prefixes of 64 tokens, each starting a fresh piece in data/shards_midi_valid: delta|0,
// note|64, vel|192 triples. One prefix made every click open with the same phrase, so the seed picks one.
export const SEEDS = [
  [
    0, 108, 195, 231, 0, 101, 195, 231, 0, 113, 194, 231,
    0, 120, 194, 231, 0, 89, 195, 231, 0, 101, 195, 231,
    0, 125, 196, 231, 0, 132, 196, 231, 0, 132, 193, 231,
    0, 125, 193, 231, 51, 110, 195, 231, 0, 103, 195, 231,
    0, 122, 194, 231, 0, 115, 194, 231, 0, 91, 195, 231,
    0, 103, 195, 231,
  ],
  [
    63, 112, 196, 231, 0, 124, 198, 211, 0, 124, 198, 231,
    0, 128, 197, 231, 12, 125, 196, 230, 12, 131, 198, 230,
    12, 124, 196, 211, 12, 113, 196, 231, 0, 125, 198, 230,
    0, 125, 198, 231, 12, 132, 198, 230, 12, 124, 197, 211,
    12, 125, 198, 230, 12, 119, 196, 231, 0, 134, 198, 230,
    0, 131, 199, 231,
  ],
  [
    63, 145, 193, 231, 0, 142, 193, 231, 0, 148, 195, 231,
    0, 148, 197, 231, 0, 136, 198, 231, 0, 136, 197, 231,
    0, 136, 198, 231, 47, 146, 197, 231, 0, 134, 198, 231,
    0, 134, 197, 231, 0, 134, 198, 231, 47, 148, 197, 231,
    0, 136, 198, 231, 0, 136, 197, 231, 0, 136, 198, 231,
    0, 142, 193, 231,
  ],
  [
    24, 106, 196, 202, 0, 101, 194, 209, 24, 106, 196, 202,
    0, 101, 194, 209, 0, 119, 199, 212, 0, 119, 199, 212,
    12, 122, 199, 212, 0, 122, 199, 212, 12, 106, 196, 202,
    0, 101, 194, 209, 0, 119, 199, 212, 0, 119, 199, 212,
    12, 126, 197, 204, 0, 117, 199, 212, 0, 117, 199, 212,
    6, 104, 195, 202,
  ],
  [
    63, 106, 196, 200, 24, 106, 196, 200, 24, 106, 196, 200,
    24, 106, 196, 200, 24, 129, 195, 223, 0, 138, 195, 223,
    0, 122, 196, 231, 12, 134, 196, 223, 12, 129, 196, 223,
    0, 138, 195, 223, 12, 134, 197, 223, 0, 129, 195, 211,
    12, 129, 196, 223, 0, 138, 196, 223, 0, 131, 195, 211,
    12, 134, 197, 223,
  ],
  [
    0, 108, 196, 209, 24, 108, 196, 209, 24, 108, 196, 209,
    24, 110, 197, 202, 0, 108, 196, 209, 24, 99, 197, 205,
    0, 110, 197, 205, 0, 100, 197, 211, 0, 112, 198, 211,
    0, 124, 197, 231, 0, 131, 197, 231, 0, 128, 197, 231,
    0, 136, 197, 231, 0, 100, 197, 231, 16, 100, 197, 205,
    0, 112, 198, 205,
  ],
  [
    63, 120, 197, 201, 24, 120, 197, 201, 24, 120, 197, 201,
    12, 120, 197, 201, 12, 120, 197, 201, 24, 120, 197, 201,
    24, 120, 197, 201, 24, 120, 197, 201, 12, 120, 197, 201,
    12, 120, 197, 201, 24, 113, 196, 201, 0, 99, 197, 201,
    0, 108, 198, 231, 0, 120, 195, 231, 0, 123, 195, 231,
    0, 127, 196, 231,
  ],
  [
    0, 106, 196, 200, 24, 106, 196, 200, 24, 106, 196, 200,
    17, 138, 198, 211, 12, 131, 198, 205, 6, 134, 198, 211,
    12, 138, 198, 231, 0, 107, 198, 224, 0, 100, 197, 200,
    0, 106, 196, 200, 0, 119, 198, 223, 0, 114, 198, 223,
    0, 114, 198, 223, 0, 107, 198, 224, 0, 126, 198, 223,
    11, 106, 195, 200,
  ],
];
export const SEP = 232;
export const DUR = 200;
export const DUR_BUCKETS = 32;
export const DIVISION = 480;

export async function load(wasmUrl = "midi.wasm", binUrl = "midi_model.bin") {
  const [wasm, bin] = await Promise.all([
    fetch(wasmUrl).then((r) => r.arrayBuffer()),
    fetch(binUrl).then((r) => r.arrayBuffer()),
  ]);
  const e = new WebAssembly.Instance(new WebAssembly.Module(wasm), {}).exports;
  const base = (e.__heap_base.value + 15) & ~15;
  new Uint8Array(e.memory.buffer).set(new Uint8Array(bin), base);
  const rc = e.hst_init(base, bin.byteLength);
  if (rc !== bin.byteLength) throw new Error(`model parse stopped at ${rc} of ${bin.byteLength} bytes`);
  return {
    bytes: bin.byteLength,
    vocab: e.hst_vocab(),
    ctx: e.hst_ctx(),
    sampler: (opts) => sampler(e, opts),
    generate: (opts) => [...sampler(e, opts)],
  };
}

// xorshift32, the same generator the text page uses; seed it from the OS so a click is a new piece
function rng(seed) {
  let s = seed | 0 || 1;
  return () => ((s ^= s << 13), (s ^= s >>> 17), (s ^= s << 5), (s >>> 0) / 4294967296);
}

export function randomSeed() {
  return crypto.getRandomValues(new Uint32Array(1))[0] || 1;
}

// an iterator so the page can pull tokens in chunks and keep the tab responsive: the step is 1.9M
// params and a 400-note piece is 1,200 steps
export function* sampler(e, { tokens = 1200, temp = 0.9, seed = randomSeed(), prefix = null } = {}) {
  const n = e.hst_vocab();
  const logits = new Float32Array(e.memory.buffer, e.hst_logits(), n);
  const rnd = rng(seed);
  e.hst_reset();
  // prefill a real corpus prefix, then one cached step per sampled token
  for (const t of prefix ?? SEEDS[seed % SEEDS.length]) e.hst_step(t);
  const p = new Float64Array(n);
  for (let k = 0; k < tokens; k++) {
    let mx = -Infinity;
    for (let i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
    // no top-k: measured as a null on both note yield and self-NLL, see docs/MEASURED.md 2026-12-10
    let sum = 0;
    for (let i = 0; i < n; i++) { const v = Math.exp((logits[i] - mx) / temp); p[i] = v; sum += v; }
    let r = rnd() * sum;
    let pick = n - 1;
    for (let i = 0; i < n; i++) { r -= p[i]; if (r <= 0) { pick = i; break; } }
    e.hst_step(pick);
    yield pick;
  }
}

// token ids -> (tick, pitch, vel, dur), resynchronising: a quadruple is accepted only when all four
// ranges are right, otherwise the window slides by one (generation does not promise the seed phase)
export function idsToNotes(ids, division = DIVISION) {
  const step = Math.max(1, Math.floor(division / 24));
  const notes = [];
  let tick = 0;
  for (let i = 0; i + 3 < ids.length; ) {
    const [d, note, vel, dur] = [ids[i], ids[i + 1], ids[i + 2], ids[i + 3]];
    if (d >= 0 && d < 64 && note >= 64 && note < 192 && vel >= 192 && vel < 200 &&
        dur >= DUR && dur < DUR + DUR_BUCKETS) {
      tick += d * step;
      notes.push({
        tick,
        note: note - 64,
        vel: Math.min(127, (vel - 192) * 16 + 16),
        dur: Math.max(1, (dur - DUR) * step),
      });
      i += 4;
    } else i += 1;
  }
  return notes;
}

function vlq(n) {
  const out = [n & 0x7f];
  while ((n >>= 7)) out.unshift((n & 0x7f) | 0x80);
  return out;
}

// minimal SMF type 0, the shape zoo/midi_model.py::write_midi writes: one voice per pitch, so a
// re-strike before the previous note-off is dropped rather than overwriting the reader's open note.
// A note lasts until that pitch sounds again, capped at two quarters: the model emits no duration, and
// one constant length made a chord, a pedal point and a staccato the same object.
export function writeMidi(notes, division = DIVISION) {
  const cap = 2 * division;
  const onset = notes.map(({ tick, note, vel, dur }) => ({
    tick: tick | 0,
    pitch: Math.max(0, Math.min(127, note | 0)),
    vel: vel | 0,
    dur: dur | 0,
  }));
  const next = new Map();
  const lens = new Array(onset.length);
  for (let i = onset.length - 1; i >= 0; i--) {
    const { tick, pitch, dur } = onset[i];
    const gap = next.has(pitch) ? next.get(pitch) - tick : cap;
    // a note from the model carries its own duration; a bare triple falls back to the gap
    lens[i] = dur > 0 ? Math.max(1, Math.min(cap, dur)) : Math.max(1, Math.min(cap, gap));
    next.set(pitch, tick);
  }
  const events = [];
  const sounding = new Map();
  for (let i = 0; i < onset.length; i++) {
    const { tick, pitch, vel } = onset[i];
    if ((sounding.get(pitch) ?? -1) > tick) continue;
    sounding.set(pitch, tick + lens[i]);
    events.push({ tick, order: 1, msg: [0x90, pitch, Math.max(1, Math.min(127, vel))] });
    events.push({ tick: tick + lens[i], order: 0, msg: [0x80, pitch, 0] });
  }
  events.sort((a, b) =>
    a.tick - b.tick || a.order - b.order || a.msg[1] - b.msg[1]);
  // tempo at tick 0: without it a DAW opens at 120 and the page assumes 120 by accident
  const track = [...vlq(0), 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20];
  let last = 0;
  for (const ev of events) { track.push(...vlq(ev.tick - last), ...ev.msg); last = ev.tick; }
  track.push(...vlq(0), 0xff, 0x2f, 0x00);
  return new Uint8Array([
    0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, division >> 8, division & 0xff,
    0x4d, 0x54, 0x72, 0x6b,
    (track.length >>> 24) & 0xff, (track.length >>> 16) & 0xff, (track.length >>> 8) & 0xff, track.length & 0xff,
    ...track,
  ]);
}
