"""A ternary composer: the MIDI dump as a token stream, the repo's own STE/scales model on top.

Currency is bits per stream token, because one note is three tokens (delta, note, velocity). To beat:
order-2 Markov **3.191 bits/token** measured on 398 files, order-1 3.475, order-0 4.660.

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

from bench.midi_corpus import parse, tokens
from trainer.data import Shards
from trainer.model import ModelCfg, TinyLM
from trainer.qat import apply_qat

DUMP = (
    "J:/Downloads/Torrents/reithetrap's chaos midi collection of other collections IF YOU SORT "
    "PLEASE CONTACT ME discord OR IF YOU WANT TO ADD"
)
TRAIN = "data/shards_midi"
VALID = "data/shards_midi_valid"
# delta 0-63, note 64-191, velocity 192-199, file separator 200; 208 keeps it byte-friendly
VOCAB = 208
SEP = 200
BASELINE_ORDER2 = 3.191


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
    sounding: dict[int, int] = {}
    for tick, pitch, vel in notes:
        p_int = max(0, min(127, int(pitch)))
        if sounding.get(p_int, -1) > tick:
            continue
        sounding[p_int] = tick + division // 4
        events.append((tick, 1, bytes((0x90, p_int, max(1, min(127, int(vel)))))))
        events.append((tick + division // 4, 0, bytes((0x80, p_int, 0))))
    events.sort()
    track, last = bytearray(), 0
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


def ids_to_notes(ids: list[int], division: int = 480) -> list[tuple[int, int, int]]:
    """Token ids back to (tick, note, vel), resynchronising on the way.

    Generation does not promise the seed stream's phase, so a triple is only accepted when all three ranges
    are right (delta 0-63, note 64-191, velocity 192-199); otherwise the window slides by one. Velocity
    buckets are 8 wide, so a bucket's centre is its value.
    """
    step = max(1, division // 24)
    tick, notes = 0, []
    i = 0
    while i + 2 < len(ids):
        d, note, vel = ids[i], ids[i + 1], ids[i + 2]
        if 0 <= d < 64 and 64 <= note < 192 and 192 <= vel < 200:
            tick += int(d) * step
            notes.append((tick, note - 64, min(127, (vel - 192) * 16 + 16)))
            i += 3
        else:
            i += 1
    return notes


def to_ids(rec: dict) -> np.ndarray:
    """(delta, note, vel) triples -> one id stream: delta | 0, note | 64, vel | 192, then a separator."""
    raw = tokens(rec)
    out = np.empty(len(raw) // 3 * 3 + 1, np.uint16)
    for i in range(0, len(raw) - 2, 3):
        out[i] = raw[i]
        out[i + 1] = 64 + raw[i + 1]
        out[i + 2] = 192 + raw[i + 2]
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
            "note": "MIDI: delta|0-63, note|64-191, vel|192-199, separator 200",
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
        if step % args.log_every == 0 or step == 1:
            b = evaluate(model, valid, args.batch, args.seq, 4, dev)
            print(
                f"step {step:6d} train {loss.item() / math.log(2):.4f} bits/token | valid {b:.4f} "
                f"| {(time.time() - t0) / step * 1e3:.0f} ms/step",
                flush=True,
            )
    bits = evaluate(model, valid, args.batch, args.seq, 20, dev)
    print(
        f"\nheld-out {bits:.4f} bits/token = {bits * 3:.3f} bits/note; "
        f"order-2 Markov {BASELINE_ORDER2} -> {BASELINE_ORDER2 - bits:+.4f} bits/token"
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
