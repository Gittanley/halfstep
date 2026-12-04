"""enwik8 as bytes, in the repo's shard format: 90M train / 5M valid / 5M test, identity vocabulary.

Compression is scored per byte, so there is no tokeniser here: token id == byte value. That also removes the
vocab-size argument entirely, which is the one thing that makes enwik8 a fair benchmark.

    python -m bench.enwik8_data            # writes data/shards_enwik8{,_valid,_test}
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from zoo import wrt

SPLITS = (("", 0, 90_000_000), ("_valid", 90_000_000, 95_000_000), ("_test", 95_000_000, 100_000_000))


def write_split(raw: bytes, out: Path, lo: int, hi: int, words: list[bytes] | None = None) -> dict:
    chunk = raw[lo:hi] if words is None else wrt.encode(raw[lo:hi], words)
    arr = np.frombuffer(chunk, dtype=np.uint8).astype(np.uint16)
    out.mkdir(parents=True, exist_ok=True)
    arr.tofile(out / "shard-000000.bin")
    manifest = {
        "source": f"data/raw/enwik8[{lo}:{hi}]" + (" (wrt)" if words else ""),
        "source_bytes": int(hi - lo),
        "tokens": int(arr.size),
        "tokens_per_byte": 1.0,
        "vocab": 256,
        "note": "one token per byte, identity vocabulary; the split is a byte range of the file",
        "dtype": "uint16",
        "tokens_per_shard": int(arr.size),
        "shards": [{"file": "shard-000000.bin", "tokens": int(arr.size)}],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="enwik8 byte shards")
    ap.add_argument("--zip", default="data/raw/enwik8.zip")
    ap.add_argument("--out", default="data/shards_enwik8")
    ap.add_argument("--wrt", action="store_true", help="word replacing transform, dictionary from the train split")
    args = ap.parse_args(argv)

    path = Path(args.zip)
    if not path.is_file():
        print(f"missing {path}; download http://mattmahoney.net/dc/enwik8.zip")
        return 2
    with zipfile.ZipFile(path) as z:
        raw = z.read("enwik8")
    if len(raw) != 100_000_000:
        print(f"enwik8 is {len(raw)} bytes, expected 100,000,000 -- refusing to shard a different file")
        return 1
    words = None
    if args.wrt:
        words = wrt.build_dict(raw[: SPLITS[0][2]])
        Path("data/enwik8_wrt_words.json").write_text(
            json.dumps([w.decode("latin-1") for w in words]), encoding="utf-8"
        )
        print(f"wrt dictionary: {len(words)} words -> data/enwik8_wrt_words.json")
    for suffix, lo, hi in SPLITS:
        out = Path(f"{args.out}{suffix}")
        m = write_split(raw, out, lo, hi, words)
        print(f"{out}: {m['tokens']:,} tokens = bytes [{lo:,}:{hi:,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
