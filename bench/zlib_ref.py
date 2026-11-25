"""A3: the assumption-free reference. Compress the same held-out text and compare bits per byte.

A language model's 0.5159 BPB is only impressive or unimpressive relative to something measurable. A
generic compressor needs no model and no assumption, so it is the floor every BPB claim is quoted beside.

    python -m bench.zlib_ref --text data/tinystories/TinyStories-valid-clean.txt --tokens 2097152
"""

from __future__ import annotations

import argparse
import bz2
import json
import lzma
import zlib

TOK_PER_BYTE = 0.237621  # measured on the valid shards, bench/artifact_bpb.py


def refs(text: bytes):
    out = {}
    for name, fn in (
        ("zlib9", lambda b: zlib.compress(b, 9)),
        ("bz2_9", lambda b: bz2.compress(b, 9)),
        ("lzma9", lambda b: lzma.compress(b, preset=9)),
    ):
        n = len(fn(text))
        out[name] = {"bytes": n, "bpb": 8.0 * n / len(text)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="data/tinystories/TinyStories-valid-clean.txt")
    ap.add_argument("--tokens", type=int, default=2097152, help="held-out tokens the model was scored on")
    ap.add_argument("--model-bpb", type=float, default=0.5159)
    ap.add_argument("--out", default="logs/zlib_ref.json")
    a = ap.parse_args()
    with open(a.text, "rb") as f:
        raw = f.read()
    span = min(len(raw), round(a.tokens / TOK_PER_BYTE))
    text = raw[:span]  # the prefix the model was actually scored on
    r = refs(text)
    print("scored prefix %d of %d source bytes" % (len(text), len(raw)))
    for name, v in r.items():
        print(
            "%-7s %10d B  %.4f bits/byte  (model %.4f, ratio %.2fx)"
            % (name, v["bytes"], v["bpb"], a.model_bpb, a.model_bpb / v["bpb"])
        )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"text": a.text, "source_bytes": len(text), "model_bpb": a.model_bpb, "refs": r}, f)
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
