// Minimal Standard MIDI File reader, same semantics as bench/midi_corpus.py::parse.
// Returns {division, tempo, notes:[{tick, note, vel, dur, chan}], endTick}.
// Notes come back in ticks; the caller converts with its own bpm (our writer stores no tempo meta).

function varint(b, i) {
  let n = 0;
  for (;;) {
    const c = b[i++];
    n = (n << 7) | (c & 0x7f);
    if (!(c & 0x80)) return [n >>> 0, i];
  }
}

function u32(b, i) {
  return ((b[i] << 24) | (b[i + 1] << 16) | (b[i + 2] << 8) | b[i + 3]) >>> 0;
}

export function parseMidi(bytes) {
  const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  let division = 480;
  let tempo = 120;
  const notes = [];
  let endTick = 0;
  let i = 0;
  while (i + 8 <= b.length) {
    const id = String.fromCharCode(b[i], b[i + 1], b[i + 2], b[i + 3]);
    const size = u32(b, i + 4);
    const body = b.subarray(i + 8, i + 8 + size);
    i += 8 + size;
    if (id === "MThd") {
      if (body.length < 6) throw new Error("short MThd");
      division = (body[4] << 8) | body[5];
      if (division & 0x8000) division = 0; // SMPTE timecode, not ticks per quarter
      continue;
    }
    if (id !== "MTrk") continue;
    let t = 0;
    let j = 0;
    let running = 0;
    const open = new Map();
    while (j < body.length) {
      let delta;
      [delta, j] = varint(body, j);
      t += delta;
      if (j >= body.length) break;
      let status = body[j];
      if (status & 0x80) {
        j++;
        running = status;
        if (status === 0xff) {
          const meta = body[j++];
          let n;
          [n, j] = varint(body, j);
          if (meta === 0x51 && n === 3) {
            const us = (body[j] << 16) | (body[j + 1] << 8) | body[j + 2];
            if (us) tempo = 60000000 / us;
          }
          j += n;
          if (meta === 0x2f) break;
          continue;
        }
        if (status === 0xf0 || status === 0xf7) {
          let n;
          [n, j] = varint(body, j);
          j += n;
          continue;
        }
      } else {
        status = running; // running status: this byte is data
      }
      const kind = status & 0xf0;
      const chan = status & 0x0f;
      if (kind === 0x90 || kind === 0x80) {
        const note = body[j];
        const vel = body[j + 1];
        j += 2;
        const key = note + ":" + chan;
        if (kind === 0x90 && vel > 0) {
          if (open.has(key)) { // one voice per pitch: close the old one, do not lose it
            const p = open.get(key);
            notes.push({ tick: p.tick, note: p.note, vel: p.vel, dur: t - p.tick, chan });
          }
          open.set(key, { tick: t, note, vel });
        } else if (open.has(key)) {
          const p = open.get(key);
          notes.push({ tick: p.tick, note: p.note, vel: p.vel, dur: t - p.tick, chan });
          open.delete(key);
        }
      } else if (kind === 0xc0 || kind === 0xd0) {
        j += 1;
      } else {
        j += 2;
      }
      if (t > endTick) endTick = t;
    }
    for (const [key, p] of open) {
      notes.push({ tick: p.tick, note: p.note, vel: p.vel, dur: 0, chan: p.chan ?? +key.split(":")[1] });
    }
  }
  notes.sort((a, c) => a.tick - c.tick);
  return { division: division || 480, tempo, notes, endTick };
}

// Seconds per tick for a page-chosen bpm (the tempo the piece was rendered at).
export function secondsPerTick(division, bpm) {
  return 60 / bpm / division;
}
