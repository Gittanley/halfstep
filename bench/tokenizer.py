"""bench/tokenizer.py -- byte-level tokenizer, and the unit trap it guards.

A byte-level tokenizer has vocab 256 and maps every byte to its own id. It cannot
compress and cannot have OOV: every possible corpus is representable.

The reason this file exists next to bench/codec.py: **bits per token is not a unit you
can compare across tokenizers.** A 32k BPE emits ~4x fewer tokens for the same text, so
its bits/token looks 4x better while the underlying bits/byte is identical. Every number
in this project is compared in bits/byte, and `bits_per_byte_from_tokens` is the only
conversion allowed, so the comparison cannot silently change units.
"""
import pathlib

import numpy as np


class ByteTokenizer:
    """utf-8 bytes <-> 0..255. Exact roundtrip by construction; no OOV, ever."""

    vocab_size = 256

    def encode(self, text):
        if not isinstance(text, (bytes, bytearray)):
            text = text.encode("utf-8")
        return np.frombuffer(bytes(text), dtype=np.uint8).copy()

    def decode(self, ids):
        """Returns BYTES, not str: an arbitrary id sequence is not valid utf-8, and
        a tokenizer that pretends otherwise corrupts its own roundtrip."""
        return np.asarray(ids, dtype=np.uint8).tobytes()

    def encode_file(self, path):
        return self.encode(pathlib.Path(path).read_bytes())


class WhitespaceTokenizer:
    """A deliberately naive word tokenizer, present only to demonstrate the unit trap.
    It emits far fewer tokens per byte than the byte tokenizer, which makes its
    bits/token look impressive and means nothing."""

    def encode(self, text):
        if isinstance(text, (bytes, bytearray)):
            text = bytes(text).decode("utf-8", errors="replace")
        return text.split()

    def decode(self, names):
        return " ".join(names)


def bits_per_byte_from_tokens(bits_per_token, tokens_per_byte):
    """The only legal conversion. bits/token alone cannot be compared to bits/byte."""
    if tokens_per_byte <= 0:
        raise ValueError("tokens_per_byte must be positive, got %r" % (tokens_per_byte,))
    return float(bits_per_token) * float(tokens_per_byte)


def token_stats(text, tok=None):
    """bytes, tokens, tokens/byte for one string or bytes blob."""
    tok = tok or ByteTokenizer()
    raw = text if isinstance(text, (bytes, bytearray)) else text.encode("utf-8")
    n_bytes = len(raw)
    ids = tok.encode(raw)
    n_tokens = len(ids)
    return {"bytes": n_bytes, "tokens": n_tokens,
            "tokens_per_byte": (n_tokens / n_bytes) if n_bytes else 0.0}


def count_corpus(paths, tok=None):
    """Total bytes / tokens over files or directories. This is the number that turns
    a schedule estimate into a measured denominator."""
    tok = tok or ByteTokenizer()
    if isinstance(paths, (str, pathlib.Path)):
        paths = [paths]
    files = []
    for entry in paths:
        path = pathlib.Path(entry)
        if path.is_dir():
            files.extend(sorted(q for q in path.rglob("*") if q.is_file()))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(str(path))
    n_bytes = n_tokens = 0
    for f in files:
        raw = f.read_bytes()
        n_bytes += len(raw)
        n_tokens += len(tok.encode(raw))
    return {"files": len(files), "bytes": n_bytes, "tokens": n_tokens,
            "tokens_per_byte": (n_tokens / n_bytes) if n_bytes else 0.0,
            "megabytes": n_bytes / 1e6}


def screen(paths, bits_per_byte=None):
    """Report the corpus in bits/byte, the unit in which every score in this project
    is compared. If bits_per_token is supplied instead, refuse: convert it at the call
    site with bits_per_byte_from_tokens so the number carries its own denominator."""
    s = count_corpus(paths)
    lines = ["files          %d" % s["files"],
             "bytes          %d (%.2f MB)" % (s["bytes"], s["megabytes"]),
             "tokens         %d" % s["tokens"],
             "tokens/byte    %.4f" % s["tokens_per_byte"]]
    if bits_per_byte is not None:
        lines.append("total bits     %.0f" % (bits_per_byte * s["bytes"]))
    if s["tokens_per_byte"] > 1.0:
        lines.append("WARNING: more tokens than bytes - this tokenizer is expanding, not encoding")
    return "\n".join(lines)


TINYSTORIES_HINTS = [
    "data/tinystories",
    "data/TinyStoriesV2-GPT4-train.txt",
    "data/TinyStories-train.txt",
]


def find_tinystories(root="."):
    """Locate a local TinyStories copy. Absent is normal: counting it requires the
    download, and this function must not pretend otherwise."""
    root = pathlib.Path(root)
    for hint in TINYSTORIES_HINTS:
        p = root / hint
        if p.exists():
            return p
    return None


if __name__ == "__main__":
    import sys
    target = sys.argv[1:] or ["docs/superpowers/plans"]
    for t in target:
        print("== %s ==" % t)
        print(screen(t))
    ts = find_tinystories()
    if ts is None:
        print("\nTinyStories: not present locally (expected for %s)" % ", ".join(TINYSTORIES_HINTS))
    else:
        print("\n== TinyStories (%s) ==" % ts)
        print(screen(ts))
