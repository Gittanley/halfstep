"""Inventory the MIDI corpus with the standard library only: what is in it, and what a Markov model scores.

Why a hand-written parser instead of a package: nothing here needs a synth or a notation model, the format is
a chunked byte stream with variable-length numbers, and pulling a dependency for 40 lines of parsing would
have to be asked for. What this produces is the baseline every later model is measured against, in bits per
note event, which is the same currency as nats elsewhere in this repo.

    python -m bench.midi_corpus --dir "<collection>" --limit 400
    python -m bench.midi_corpus --check          # parser self-check, no corpus needed
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

NOTE_ON, NOTE_OFF = 0x90, 0x80


def varint(buf: bytes, i: int) -> tuple[int, int]:
    """MIDI variable-length quantity: 7 bits per byte, high bit means 'another byte follows'."""
    v = 0
    while True:
        if i >= len(buf):
            raise ValueError("truncated variable-length quantity")
        b = buf[i]
        i += 1
        v = (v << 7) | (b & 0x7F)
        if not b & 0x80:
            return v, i


def chunks(data: bytes):
    """Yield (kind, payload) for every chunk in the file, refusing misframed data instead of guessing."""
    i = 0
    while i + 8 <= len(data):
        kind, size = data[i : i + 4], int.from_bytes(data[i + 4 : i + 8], "big")
        body = data[i + 8 : i + 8 + size]
        if len(body) != size:
            raise ValueError(f"chunk {kind!r} claims {size} bytes, {len(body)} present")
        yield kind, body
        i += 8 + size


def parse(path: str | Path) -> dict:  # noqa: PLR0912, PLR0915 -- one pass over the chunk stream
    """('division', 'tempo', 'programs', 'notes') where notes are (tick, note, vel, dur_ticks, chan)."""
    data = Path(path).read_bytes()
    division, tempo, programs = 480, 120.0, set()
    notes: list[tuple[int, int, int, int, int]] = []
    seen_header = False
    for kind, body in chunks(data):
        if kind == b"MThd":
            if len(body) < 6:
                raise ValueError("short MThd")
            division = int.from_bytes(body[4:6], "big")
            if division & 0x8000:  # SMPTE timecode: ticks per frame, not per quarter note
                division = 0
            seen_header = True
            continue
        if kind != b"MTrk":
            continue
        tick, i, running = 0, 0, 0
        open_on: dict[tuple[int, int], tuple[int, int, int]] = {}
        while i < len(body):
            tick += 0
            delta, i = varint(body, i)
            tick += delta
            if i >= len(body):
                break
            status = body[i]
            if status & 0x80:
                i += 1
                running = status
                if status == 0xFF:
                    if i >= len(body):
                        break
                    meta, i = body[i], i + 1
                    size, i = varint(body, i)
                    payload = body[i : i + size]
                    i += size
                    if meta == 0x51 and len(payload) == 3:
                        tempo = 60_000_000 / max(1, int.from_bytes(payload, "big"))
                    continue
                if status in (0xF0, 0xF7):
                    size, i = varint(body, i)
                    i += size
                    continue
            else:
                status = running
            kind_hi, chan = status & 0xF0, status & 0x0F
            if kind_hi in (0xC0, 0xD0):
                i += 1
                if kind_hi == 0xC0:
                    programs.add(body[i - 1] & 0x7F)
                continue
            if i + 2 > len(body):
                break
            d1, d2 = body[i] & 0x7F, body[i + 1] & 0x7F
            i += 2
            if kind_hi == NOTE_ON and d2 > 0:
                open_on[(chan, d1)] = (tick, d1, d2)
            elif kind_hi == NOTE_OFF or (kind_hi == NOTE_ON and d2 == 0):
                head = open_on.pop((chan, d1), None)
                if head is not None:
                    notes.append((head[0], d1, head[2], tick - head[0], chan))
    if not seen_header:
        raise ValueError("no MThd header")
    notes.sort(key=lambda n: n[0])
    return {"division": division or 480, "tempo": tempo, "programs": programs, "notes": notes}


def tokens(rec: dict, vel_buckets: int = 8) -> list[int]:
    """Interleaved note tokens: (delta bucket, note, velocity bucket). Order matters, gaps are information.

    Delta is quantised in 1/24 of a quarter note, so the vocabulary stays small and a rounded-off rhythm is
    still recognisable as a rhythm.
    """
    div = max(1, rec["division"])
    step = max(1, div // 24)
    out: list[int] = []
    last = 0
    for tick, note, vel, _dur, _chan in rec["notes"]:
        d = min(63, (tick - last) // step)
        out.extend((d, note, min(vel_buckets - 1, vel * vel_buckets // 128)))
        last = tick
    return out


def entropy_bits(seqs: list[list[int]], order: int = 1) -> float:
    """Conditional entropy of the next token given the previous `order` tokens: the baseline to beat."""
    counts: dict[tuple, Counter] = {}
    total = 0
    for seq in seqs:
        for k in range(order, len(seq)):
            ctx = tuple(seq[k - order : k])
            counts.setdefault(ctx, Counter())[seq[k]] += 1
            total += 1
    bits = 0.0
    for c in counts.values():
        n = sum(c.values())
        bits += sum(-v * math.log2(v / n) for v in c.values())
    return bits / max(1, total)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 -- one inventory pass
    ap = argparse.ArgumentParser(description="inventory a MIDI collection and score a Markov baseline")
    ap.add_argument("--dir", default="", help="collection root")
    ap.add_argument("--limit", type=int, default=400, help="files to parse (0 = all)")
    ap.add_argument("--order", type=int, default=2, help="Markov order for the bits/event baseline")
    ap.add_argument("--check", action="store_true", help="parser self-check, no corpus needed")
    args = ap.parse_args(argv)

    if args.check:
        head = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big")
        head += (96).to_bytes(2, "big")
        ev = bytes([0x00, 0xFF, 0x51, 0x03]) + (500_000).to_bytes(3, "big")
        ev += bytes([0x00, 0x90, 0x3C, 0x64, 0x60, 0x80, 0x3C, 0x00, 0x00, 0xFF, 0x2F, 0x00])
        track = b"MTrk" + len(ev).to_bytes(4, "big") + ev
        tmp = Path("_tmp/midi_check.mid")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(head + track)
        rec = parse(tmp)
        assert rec["division"] == 96 and rec["tempo"] == 120.0, rec
        assert len(rec["notes"]) == 1, rec["notes"]
        assert rec["notes"][0][:3] == (0, 60, 100), rec["notes"]
        assert rec["notes"][0][3] == 96, "note lasts one quarter note"
        print("PASS parse: one note, 96 ticks long, tempo 120")
        return 0

    root = Path(args.dir)
    if not root.is_dir():
        print(f"not a directory: {root}")
        return 2
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mid", ".midi", ".kar", ".rmi"))
    if args.limit:
        files = files[: args.limit]
    seqs, bad, notes_per_file, programs, divisions = [], 0, [], set(), Counter()
    for f in files:
        try:
            rec = parse(f)
        except (ValueError, OSError) as exc:
            bad += 1
            if bad <= 3:
                print(f"unreadable {f.name}: {exc}")
            continue
        if not rec["notes"]:
            continue
        seqs.append(tokens(rec))
        notes_per_file.append(len(rec["notes"]))
        programs |= rec["programs"]
        divisions[rec["division"]] += 1
    if not seqs:
        print("no parsable notes: the dump is not MIDI, or the path is wrong")
        return 1
    per = np.asarray(notes_per_file)
    ev = np.asarray([len(s) for s in seqs])
    print(f"files parsed {len(seqs)} of {len(files)} ({bad} unreadable, {len(files) - bad - len(seqs)} empty)")
    print(f"notes/file  median {np.median(per):.0f}  mean {per.mean():.0f}  p90 {np.percentile(per, 90):.0f}")
    print(f"events/file median {np.median(ev):.0f}")
    print(f"distinct GM programs {len(programs)}  divisions {dict(divisions.most_common(3))}")
    print(f"vocabulary {len({t for s in seqs for t in s})} tokens")
    for order in (0, 1, 2, args.order):
        print(f"markov order {order}: {entropy_bits(seqs, order):.3f} bits/event")
    return 0


if __name__ == "__main__":
    sys.exit(main())
