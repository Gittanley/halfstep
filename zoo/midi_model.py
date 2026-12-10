"""A ternary composer: the MIDI dump as a token stream, the repo's own STE/scales model on top.

Currency is bits per note, because one note is four tokens (delta, note, velocity, duration). The
three-token stream could not express how long a note lasts, so a chord, a pedal point and a staccato
were one object; the duration token is the fix. To beat: the three-token order-2 Markov baseline was
3.191 bits/token = 9.573 bits/note, so every number below is stated per note.

    python -m zoo.midi_model --prepare 4000      # tokenise (CPU, once)
    python -m zoo.midi_model --steps 200         # does the path run
    python -m zoo.midi_model --steps 6000 --d 256 --layers 4 --save _tmp/midi_ternary.pt
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from bench.midi_corpus import parse
from trainer.data import Shards
from trainer.model import ModelCfg, TinyLM
from trainer.qat import apply_qat

DUMP = (
    "J:/Downloads/Torrents/reithetrap's chaos midi collection of other collections IF YOU SORT "
    "PLEASE CONTACT ME discord OR IF YOU WANT TO ADD"
)
TRAIN = "data/shards_midi"
VALID = "data/shards_midi_valid"
# delta 0-63, note 64-191, velocity 192-199, duration 200-231, file separator 232; 240 is byte-friendly
VOCAB = 240
DUR = 200
DUR_BUCKETS = 32
SEP = 232
BASELINE_ORDER2 = 3.191 * 3  # bits per note, from the three-token stream this replaced


def _vlq(n: int) -> bytes:
    """MIDI variable-length quantity."""
    if n < 0:
        raise ValueError("delta must not be negative")
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def write_midi(path: pathlib.Path, notes: list[tuple[int, int, int]], division: int = 480) -> int:
    """Minimal SMF type 0: one track, absolute ticks in, delta ticks on disk.

    Only what the parser in `bench/midi_corpus.py` reads back, so a round trip through our own reader is the
    check that the file is music rather than bytes.
    """
    events: list[tuple[int, int, bytes]] = []
    # one voice per pitch: a re-strike before the previous note-off would overwrite the reader's open note
    # and lose a note on the way back in, so the second strike is dropped instead
    # A note lasts until that pitch sounds again, capped at two quarters: the stream carries no duration,
    # and one constant length made a chord, a pedal point and a staccato the same object.
    cap = 2 * division
    height = [max(0, min(127, int(n[1]))) for n in notes]
    length = [0] * len(notes)
    nxt: dict[int, int] = {}
    for i in range(len(notes) - 1, -1, -1):
        pitch, tick = height[i], int(notes[i][0])
        gap = nxt[pitch] - tick if pitch in nxt else cap
        # a note from the model carries its own duration; a bare triple falls back to the gap
        own = int(notes[i][3]) if len(notes[i]) > 3 else 0
        length[i] = max(1, min(cap, own)) if own > 0 else max(1, min(cap, gap))
        nxt[pitch] = tick
    sounding: dict[int, int] = {}
    for i, note in enumerate(notes):
        p_int, tick, vel = height[i], int(note[0]), note[2]
        if sounding.get(p_int, -1) > tick:
            continue
        sounding[p_int] = tick + length[i]
        events.append((tick, 1, bytes((0x90, p_int, max(1, min(127, int(vel)))))))
        events.append((tick + length[i], 0, bytes((0x80, p_int, 0))))
    events.sort()
    # tempo at tick 0: without it a DAW opens at 120 and the page assumes 120 by accident
    track, last = bytearray(_vlq(0) + bytes((0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20))), 0
    for tick, _order, msg in events:
        track += _vlq(tick - last) + msg
        last = tick
    track += _vlq(0) + bytes((0xFF, 0x2F, 0x00))  # end of track
    header = b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big")
    header += (1).to_bytes(2, "big") + division.to_bytes(2, "big")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + b"MTrk" + len(track).to_bytes(4, "big") + bytes(track))
    return len(events) // 2


@torch.no_grad()
def sample(model, start: np.ndarray, n_tokens: int = 1200, temp: float = 0.9, seed: int = 0):
    """Continue a seeded stream. Returns the token ids, not notes: the caller maps them back."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.from_numpy(np.asarray(start, np.int64)).reshape(1, -1).to(model.emb.weight.device)
    out = []
    for _ in range(n_tokens):
        ctx = idx[:, -model.cfg.ctx :]
        logits = model(ctx)[:, -1, :]
        probs = (logits / temp).softmax(-1)
        nxt = torch.multinomial(probs, 1, generator=g)
        idx = torch.cat((idx, nxt), dim=1)
        out.append(int(nxt.item()))
    return out


def ids_to_notes(ids: list[int], division: int = 480) -> list[tuple[int, int, int, int]]:
    """Token ids back to (tick, note, vel, dur_ticks), resynchronising on the way.

    Generation does not promise the seed stream's phase, so a quadruple is only accepted when all four
    ranges are right (delta 0-63, note 64-191, velocity 192-199, duration 200-231); otherwise the window
    slides by one. Velocity buckets are 8 wide, so a bucket's centre is its value; a duration bucket is
    one delta step wide.
    """
    step = max(1, division // 24)
    tick, notes = 0, []
    i = 0
    while i + 3 < len(ids):
        d, note, vel, dur = ids[i], ids[i + 1], ids[i + 2], ids[i + 3]
        if 0 <= d < 64 and 64 <= note < 192 and 192 <= vel < 200 and DUR <= dur < DUR + DUR_BUCKETS:
            tick += int(d) * step
            notes.append((tick, note - 64, min(127, (vel - 192) * 16 + 16), max(1, (int(dur) - DUR) * step)))
            i += 4
        else:
            i += 1
    return notes


def to_ids(rec: dict) -> np.ndarray:
    """One note -> four ids: delta | 0, note | 64, velocity bucket | 192, duration bucket | 200."""
    div = max(1, rec["division"])
    step = max(1, div // 24)
    notes = rec["notes"]
    out = np.empty(len(notes) * 4 + 1, np.uint16)
    last = 0
    for i, (tick, note, vel, dur, _chan) in enumerate(notes):
        out[4 * i] = min(63, max(0, (tick - last) // step))
        out[4 * i + 1] = 64 + min(127, int(note))
        out[4 * i + 2] = 192 + min(7, int(vel) * 8 // 128)
        out[4 * i + 3] = DUR + min(DUR_BUCKETS - 1, max(0, int(dur) // step))
        last = tick
    out[-1] = SEP
    return out


def prepare(files: int, dump: str = DUMP, valid_share: float = 0.05, seed: int = 0, dedup: bool = True,
            train: str = TRAIN, valid: str = VALID) -> dict:
    """Tokenise a random `files` subset (0 = all) into train/valid shards.

    `dedup` hashes file bytes and keeps one copy of each distinct file. The dump is 53.7% exact duplicate
    files (48,861 of 90,985, 1,674 MiB), so without this a "bigger corpus" is mostly a bigger epoch count.
    """
    paths = sorted(p for p in pathlib.Path(dump).rglob("*") if p.suffix.lower() in (".mid", ".kar"))
    if not paths:
        raise SystemExit(f"no MIDI files under {dump}")
    rng = np.random.default_rng(seed)
    want = len(paths) if files <= 0 else min(files, len(paths))
    pick = rng.choice(len(paths), size=want, replace=False)
    kept = {"data": [], "valid": []}
    bad = dup = 0
    seen: set[bytes] = set()
    for idx in sorted(pick):
        try:
            if dedup:
                import hashlib  # noqa: PLC0415 -- only the preparation path needs it
                h = hashlib.blake2b(paths[idx].read_bytes(), digest_size=8).digest()
                if h in seen:
                    dup += 1
                    continue
                seen.add(h)
            rec = parse(str(paths[idx]))
        except Exception as exc:
            bad += 1
            if bad <= 3:
                print(f"skipped {paths[idx].name}: {exc}")
            continue
        if len(rec["notes"]) < 8:
            bad += 1
            continue
        kept["valid" if rng.random() < valid_share else "data"].append(to_ids(rec))
    out = {}
    for name, folder in (("data", train), ("valid", valid)):
        ids = np.concatenate(kept[name])
        pathlib.Path(folder).mkdir(parents=True, exist_ok=True)
        ids.tofile(str(pathlib.Path(folder) / "shard-000000.bin"))
        manifest = {
            "source": dump,
            "source_bytes": 0,
            "tokens": int(ids.size),
            "tokens_per_byte": 0.0,
            "vocab": VOCAB,
            "note": "MIDI: delta|0-63, note|64-191, vel|192-199, dur|200-231, separator 232",
            "dtype": "uint16",
            "tokens_per_shard": int(ids.size),
            "shards": [{"file": "shard-000000.bin", "tokens": int(ids.size), "offset": 0}],
        }
        (pathlib.Path(folder) / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        out[name] = int(ids.size)
        print(f"{name}: {ids.size:,} tokens from {len(kept[name]):,} files -> {folder}")
    print(f"{bad:,} files skipped (misframed or too short), {dup:,} exact duplicates dropped")
    return out


def build(d: int = 256, layers: int = 4, ctx: int = 512) -> TinyLM:
    cfg = ModelCfg(vocab=VOCAB, ctx=ctx, d=d, layers=layers, heads=4, ffn=3 * d // 2, norm="rms", pos_enc="alibi")
    return TinyLM(cfg)


def evaluate(model: TinyLM, view: Shards, bs: int, seq: int, steps: int, dev: str, seed: int = 0) -> float:
    """Mean cross-entropy in bits/token over `steps` batches."""
    gen = np.random.default_rng(seed)
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for _ in range(steps):
            x, y = view.batch(bs, seq, gen)
            x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
            total += F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1)).item() * y.numel()
            n += y.numel()
    model.train()
    return total / n / math.log(2.0)


def fit(args) -> int:
    dev = args.device
    gen = np.random.default_rng(args.seed)
    train = Shards(args.train_dir, cache=True)
    valid = Shards(args.valid_dir, cache=True)
    model = build(args.d, args.layers, args.seq).to(dev)
    apply_qat(model)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps + 1)
    print(f"{n_par:,} params, {train.total_tokens:,} train tokens, ctx {args.seq}, device {dev}")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = train.batch(args.batch, args.seq, gen)
        x, y = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if args.save and args.save_every and step % args.save_every == 0:
            # a 5-hour run that loses its only checkpoint to a crash is a wasted 5 hours
            torch.save({"model": model.state_dict(), "cfg": vars(model.cfg), "step": step},
                       f"{args.save}.{step:06d}.pt")
        if step % args.log_every == 0 or step == 1:
            b = evaluate(model, valid, args.batch, args.seq, 4, dev)
            print(
                f"step {step:6d} train {loss.item() / math.log(2):.4f} bits/token | valid {b:.4f} "
                f"| {(time.time() - t0) / step * 1e3:.0f} ms/step",
                flush=True,
            )
    bits = evaluate(model, valid, args.batch, args.seq, 20, dev)
    print(
        f"\nheld-out {bits:.4f} bits/token = {bits * 4:.3f} bits/note; "
        f"three-token order-2 Markov {BASELINE_ORDER2:.3f} -> {BASELINE_ORDER2 - bits * 4:+.4f} bits/note"
    )
    if args.save:
        torch.save({"model": model.state_dict(), "cfg": vars(model.cfg), "bits": bits}, args.save)
        print(f"saved {args.save}")
    return 0


def compose(args) -> int:
    """Load a checkpoint, continue a seeded stream, write a .mid, then read it back with our own parser.

    The round trip is the check: a file that our parser cannot read as notes is not a composition, whatever
    the tokens looked like.
    """
    ck = torch.load(args.load, map_location="cpu", weights_only=True)
    model = TinyLM(ModelCfg(**ck["cfg"]))
    model.load_state_dict(ck["model"])
    apply_qat(model)
    model.eval()
    train = Shards(TRAIN)
    seed_tokens = train.batch(1, 64, np.random.default_rng(args.seed))[0][0].reshape(-1)
    ids = sample(model, seed_tokens, n_tokens=args.compose_tokens, temp=args.temp, seed=args.seed)
    notes = ids_to_notes(ids)
    out = pathlib.Path(args.compose)
    written = write_midi(out, notes)
    back = parse(out)
    ref = parse(next(p for p in sorted(pathlib.Path(DUMP).rglob("*.mid"))[:1]))
    print(f"{len(ids)} tokens -> {written} notes -> {out.stat().st_size:,} bytes")
    print(f"read back {len(back['notes'])} notes, division {back['division']}")
    if len(back["notes"]) != written:
        raise SystemExit(f"round trip lost notes: wrote {written}, parsed {len(back['notes'])}")
    span = max(t for t, *_ in back["notes"]) / max(1, ref["division"])
    print(f"length {span:.1f} quarter notes, pitch range {min(n[1] for n in back['notes'])}-"
          f"{max(n[1] for n in back['notes'])}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", type=int, default=0, help="tokenise this many files (0 = skip, -1 = all)")
    ap.add_argument("--dir", default=DUMP)
    ap.add_argument("--train-dir", default=TRAIN)
    ap.add_argument("--valid-dir", default=VALID)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save", default="")
    ap.add_argument("--save-every", type=int, default=5000, help="0 = only at the end")
    ap.add_argument("--compose", default="", help="write a composition to this .mid")
    ap.add_argument("--load", default="_tmp/midi_ternary.pt", help="checkpoint for --compose")
    ap.add_argument("--compose-tokens", type=int, default=1200)
    ap.add_argument("--temp", type=float, default=0.9)
    args = ap.parse_args(argv)
    if args.prepare:
        prepare(args.prepare, args.dir, train=args.train_dir, valid=args.valid_dir)
        return 0
    if args.compose:
        return compose(args)
    return fit(args)


if __name__ == "__main__":
    sys.exit(main())
