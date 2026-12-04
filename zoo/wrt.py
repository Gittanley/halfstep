"""Word replacing transform (WRT): give the byte model a unit for "word".

A byte-level LM spends several bytes per common word (`the`, `and`, `of`), so it cannot condition on a
word boundary at one step. WRT replaces frequent words with single bytes taken from the high end of the
alphabet and escapes anything literal that collides, which is exactly what the classical text compressors
do before their models see the stream.

Mapping (all bytes stay in 0..255, so the vocab does not change):
  0x00        escape: the next byte is a literal byte that would otherwise be read as a code
  0x01..0x7F  literal ASCII, unchanged
  0x80..0xFF  word codes, 128 of them, assigned most-frequent first

The transform is invertible for any input (`python -m zoo.wrt --check` round-trips enwik8 itself).
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

WORD = re.compile(rb"[A-Za-z']+")
ESCAPE = 0x00
CODE0 = 0x80
N_CODES = 128


def build_dict(data: bytes, min_count: int = 400, n_codes: int = N_CODES) -> list[bytes]:
    """The most frequent words a save of `n_codes` word codes can cover."""
    counts = Counter(WORD.findall(data))
    keep = [(w, c) for w, c in counts.most_common() if c >= min_count and len(w) > 1]
    return [w for w, _ in keep[:n_codes]]


def encode(data: bytes, words: list[bytes]) -> bytes:
    """Replace dictionary words with their code and escape every literal byte that is a code or the escape."""
    codes = {w: CODE0 + i for i, w in enumerate(words)}
    codes_set = set(codes.values())
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        m = WORD.match(data, i)
        if m is not None:
            w = m.group(0)
            c = codes.get(w)
            if c is not None:
                out.append(c)
                i = m.end()
                continue
        b = data[i]
        if b == ESCAPE or b in codes_set:
            out.append(ESCAPE)
        out.append(b)
        i += 1
    return bytes(out)


def decode(data: bytes, words: list[bytes]) -> bytes:
    """Invert `encode`."""
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == ESCAPE:
            out.append(data[i + 1])
            i += 2
            continue
        if b >= CODE0:
            out += words[b - CODE0]
            i += 1
            continue
        out.append(b)
        i += 1
    return bytes(out)


def transform_file(src: Path, dst: Path, words: list[bytes]) -> dict:
    raw = src.read_bytes()
    enc = encode(raw, words)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(enc)
    back = decode(enc, words)
    if back != raw:
        raise SystemExit(f"WRT round trip failed on {src}: {len(back)} bytes back vs {len(raw)}")
    return {"raw": len(raw), "encoded": len(enc), "ratio": len(enc) / max(1, len(raw))}


def _check() -> int:
    # a text with the awkward cases: a word, a word prefix of another, a literal high byte, a literal escape
    words = [b"the", b"and"]
    raw = b"the and theory\x80\x00 the"
    enc = encode(raw, words)
    assert decode(enc, words) == raw, "round trip"
    assert encode(b"\x80\x00", words) == b"\x00\x80\x00\x00", "a literal code byte must be escaped"
    assert len(enc) < len(raw), "a repeated word should shrink"
    print(f"wrt check ok: {len(raw)} -> {len(enc)} bytes")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="word replacing transform for the byte LM")
    ap.add_argument("--check", action="store_true", help="round-trip a tiny text and exit")
    ap.add_argument("--min-count", type=int, default=400)
    ap.add_argument("--src", default="data/raw/enwik8/enwik8")
    ap.add_argument("--dst", default="data/enwik8_wrt.bin")
    args = ap.parse_args(argv)
    if args.check:
        return _check()
    src = Path(args.src)
    data = src.read_bytes()
    words = build_dict(data[:90_000_000], args.min_count)
    print(f"dictionary: {len(words)} words, min_count {args.min_count}, longest {max(map(len, words))}")
    print("  " + " ".join(w.decode("latin-1") for w in words[:12]))
    info = transform_file(src, Path(args.dst), words)
    print(f"{info['raw']:,} -> {info['encoded']:,} bytes ({info['ratio']:.3f} of the raw stream)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
