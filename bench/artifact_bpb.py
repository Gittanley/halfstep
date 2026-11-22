"""Held-out loss of a shipped artifact, expressed in bits per byte of the original text.

Bits per byte is the only metric that compares across tokenizers, so it needs the byte count of the
same text the shards came from. `data/shards_valid` was cut from `data/tinystories/TinyStories-valid
-clean.txt`, so tokens/byte is measured from those two, not assumed.

Run: python -m bench.artifact_bpb model_ref_codes.npz model_ref_codes_q4.npz
"""
import json
import math
import statistics
import sys
from pathlib import Path

import torch

from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM, n_params

TEXT = Path("data/tinystories/TinyStories-valid-clean.txt")
FIRST = []  # per-batch losses of the first scored file, for the paired comparison


def tokens_per_byte(shard_dir="data/shards_valid", text=TEXT):
    """Tokens in the held-out shards divided by the bytes of the text they were cut from."""
    manifest = json.loads((Path(shard_dir) / "manifest.json").read_text(encoding="utf-8"))
    toks = sum(s["tokens"] for s in manifest["shards"])
    return toks / text.stat().st_size, toks, text.stat().st_size


def score(path, batches, tpb):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = TinyLM(get("reference").model).to(dev)
    load_compressed(path, m)
    m.eval()
    per = []
    with torch.no_grad():
        for x, y in batches:
            per.append(float(m.loss(m(x.to(dev)), y.to(dev))))
    nats = statistics.fmean(per)
    # paired against the first file: the shared batches cancel, leaving the quantisation cost
    delta = statistics.fmean([a - b for a, b in zip(per, FIRST[0], strict=True)]) if FIRST else 0.0
    if not FIRST:
        FIRST.append(per)
    bits_token = nats / math.log(2)
    return {
        "delta": delta,
        "file": Path(path).name,
        "mib": Path(path).stat().st_size / 2**20,
        "params": n_params(m),
        "nats": nats,
        "ppl": math.exp(nats),
        "bits_token": bits_token,
        "bpb": bits_token * tpb,
    }


def main(argv):
    paths = argv or ["model_ref_codes.npz", "model_ref_codes_q4.npz"]
    tpb, toks, size = tokens_per_byte()
    # 512 batches = 2.1M tokens. The archived 1.4596 came from 16 batches, whose 95% half-width is
    # 0.05 nats: enough noise to hide the 4-bit embedding cost entirely.
    batches = heldout_batches("data/shards_valid", 512, 8, 512)
    total_tokens = sum(x.numel() for x, _ in batches)
    print(f"held-out: {total_tokens} tokens = {total_tokens / tpb / 1e6:.1f} MB of text, "
          f"{tpb:.6f} tokens/byte ({toks} tokens / {size} bytes)")
    print(f"{'file':<26}{'MiB':>7}{'params':>11}{'nats/tok':>10}{'ppl':>8}"
          f"{'bits/tok':>9}{'BPB':>8}{'bits/param':>11}{'dnats':>8}")
    for p in paths:
        r = score(p, batches, tpb)
        bits_param = 8 * Path(p).stat().st_size / r["params"]
        print(f"{r['file']:<26}{r['mib']:>7.2f}{r['params']:>11,}{r['nats']:>10.4f}"
              f"{r['ppl']:>8.3f}{r['bits_token']:>9.4f}{r['bpb']:>8.4f}{bits_param:>11.4f}"
              f"{r['delta']:>+8.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
