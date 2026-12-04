// The 1.9M-parameter ternary MIDI model, sampled in the tab.
//
// Same artifact, same kernel as web/compress.html: web/midi.wasm is wasm/hst.c compiled for
// d256/layers4/vocab208, web/midi_model.bin is wasm.export_model.py's flat store (0.53 MiB, 2-bit
// ternary codes + one fp32 gamma per row). Sampler ported from zoo/midi_model.py::sample, note mapping
// from zoo/midi_model.py::ids_to_notes, and the writer from zoo/midi_model.py::write_midi, so a file
// from this page reads back through bench/midi_corpus.py::parse. Measured parity against torch on the
// same packed artifact: max |diff| 2.0e-04 on logits of magnitude 12.0, same argmax.

// 64 real corpus tokens (seed 0, data/shards_midi), delta|0, note|64, vel|192 triples, phase 0
export const SEED = [
  0, 140, 196, 6, 106, 196, 0, 102, 198, 0, 148, 197, 0, 148, 196, 6, 147, 197, 0, 147, 196, 6, 106,
  195, 0, 148, 197, 0, 148, 196, 6, 100, 197, 0, 95, 199, 6, 100, 198, 0, 106, 196, 0, 100, 199, 0,
  131, 198, 0, 128, 198, 12, 106, 195, 0, 100, 197, 0, 136, 198, 0, 100, 199, 0,
];
export const SEP = 200;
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
export function* sampler(e, { tokens = 1200, temp = 0.9, seed = randomSeed(), prefix = SEED } = {}) {
  const n = e.hst_vocab();
  const logits = new Float32Array(e.memory.buffer, e.hst_logits(), n);
  const rnd = rng(seed);
  e.hst_reset();
  // prefill the real corpus prefix, then one cached step per sampled token
  for (const t of prefix) e.hst_step(t);
  const p = new Float64Array(n);
  for (let k = 0; k < tokens; k++) {
    let mx = -Infinity;
    for (let i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
    let sum = 0;
    for (let i = 0; i < n; i++) { const v = Math.exp((logits[i] - mx) / temp); p[i] = v; sum += v; }
    let r = rnd() * sum;
    let pick = n - 1;
    for (let i = 0; i < n; i++) { r -= p[i]; if (r <= 0) { pick = i; break; } }
    e.hst_step(pick);
    yield pick;
  }
}

// token ids -> (tick, pitch, vel), resynchronising: a triple is accepted only when all three ranges are
// right, otherwise the window slides by one (generation does not promise the seed stream's phase)
export function idsToNotes(ids, division = DIVISION) {
  const step = Math.max(1, Math.floor(division / 24));
  const notes = [];
  let tick = 0;
  for (let i = 0; i + 2 < ids.length; ) {
    const [d, note, vel] = [ids[i], ids[i + 1], ids[i + 2]];
    if (d >= 0 && d < 64 && note >= 64 && note < 192 && vel >= 192 && vel < 200) {
      tick += d * step;
      notes.push({ tick, note: note - 64, vel: Math.min(127, (vel - 192) * 16 + 16) });
      i += 3;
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
// re-strike before the previous note-off is dropped rather than overwriting the reader's open note
export function writeMidi(notes, division = DIVISION) {
  const events = [];
  const sounding = new Map();
  for (const { tick, note, vel } of notes) {
    const pitch = Math.max(0, Math.min(127, note | 0));
    if ((sounding.get(pitch) ?? -1) > tick) continue;
    const len = Math.floor(division / 4);
    sounding.set(pitch, tick + len);
    events.push({ tick, order: 1, msg: [0x90, pitch, Math.max(1, Math.min(127, vel | 0))] });
    events.push({ tick: tick + len, order: 0, msg: [0x80, pitch, 0] });
  }
  events.sort((a, b) =>
    a.tick - b.tick || a.order - b.order || a.msg[1] - b.msg[1]);
  const track = [];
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
