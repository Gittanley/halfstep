"""One number, one protocol, one JSON line: held-out loss of a shipped artifact in nats and BPB.

The protocol is part of the result, because it changed the result once already: the archived 1.4596
reproduces only on a 16-batch draw, while the 512-batch draw of the same artifact gives 1.5042. So
every row this tool prints carries its draw size, token count, corpus and the measured tokens/byte
used for the conversion.

nats are comparable inside one tokenizer; bits per byte is comparable across tokenizers:

    BPB = nats_per_token / (bytes_per_token * ln 2)

For TinyStories and the 8192 BPE that factor is 0.3428 (4.208 bytes/token). It is read from the
shard manifest, never assumed, because reusing it on another corpus would be a silent 20-30% error.

Run: python -m bench.score model_ref_codes.npz --batches 512
     python -m bench.score model_ref_codes.npz --shards data/shards_wt103 --text data/raw/wt103.txt
"""

import argparse
import dataclasses
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import torch

from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM, n_params

BATCH, SEQ = 8, 512
LN2 = math.log(2.0)
DEFAULT_SHARDS = "data/shards_valid"
DEFAULT_JSON = "logs/scores.jsonl"


def bpb(nats, tok_per_byte):
    """Bits per byte from nats per token. BPB = nats / (bytes/token) / ln2."""
    if tok_per_byte <= 0:
        raise ValueError("tokens per byte must be positive; pass --tok-per-byte for a corpus with no manifest")
    return nats / (1.0 / tok_per_byte) / LN2


def nats_from_bpb(bits, tok_per_byte):
    """Inverse of bpb(), so a published BPB can be turned back into nats for the same text."""
    return bits * LN2 / tok_per_byte


def tokens_per_byte(shards, text=None):
    """Measured from the shard manifest, optionally checked against the text it was cut from.

    The manifest is written by the shard builder from its own token count, so it is the only budget
    that cannot drift. When --text is given and differs in size, the shards came from another file
    and the caller is told instead of being handed a plausible wrong BPB.
    """
    man = json.loads((Path(shards) / "manifest.json").read_text(encoding="utf-8"))
    ntok = man["tokens"] if "tokens" in man else sum(s["tokens"] for s in man["shards"])
    nbytes = man.get("source_bytes")
    if nbytes is None:
        if text is None:
            raise ValueError("manifest has no source_bytes; pass --text or --tok-per-byte")
        nbytes = Path(text).stat().st_size
    elif text is not None:
        size = Path(text).stat().st_size
        if size != nbytes:
            print(
                "WARNING: %s is %d bytes but the shards were cut from %d bytes (%s); BPB uses the shard token"
                " count over the shard source size" % (text, size, nbytes, man.get("source", "unknown")),
                file=sys.stderr,
            )
    return ntok / nbytes, ntok, nbytes


def sha(path, n=16):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


@torch.no_grad()
def score(path, batches, tok_per_byte_value, dev, shard_dir, cfg=None):
    cfg = cfg or get("reference").model
    model = TinyLM(cfg).to(dev)
    load_compressed(path, model)
    model.eval()
    # a model trained on a shorter context cannot read a 512-token window: score it at its own ctx
    seq = min(SEQ, cfg.ctx)
    losses = []
    for x, y in heldout_batches(shard_dir, batches, BATCH, seq):
        xb, yb = x.to(dev), y.to(dev)
        losses.append(float(model.loss(model(xb), yb).item()))
    nats = statistics.fmean(losses)
    se = statistics.stdev(losses) / math.sqrt(len(losses)) if len(losses) > 1 else 0.0
    bits = bpb(nats, tok_per_byte_value)
    return {
        "artifact": str(path),
        "sha256_16": sha(path),
        "mib": round(Path(path).stat().st_size / 2**20, 3),
        "params": n_params(model),
        "corpus": str(shard_dir),
        "batches": len(losses),
        "tokens": len(losses) * BATCH * seq,
        "seq": seq,
        "tok_per_byte": round(tok_per_byte_value, 6),
        "nats": round(nats, 4),
        "nats_se": round(se, 5),
        "ppl": round(math.exp(nats), 3),
        "bpb": round(bits, 4),
        "bpb_se": round(se / (1.0 / tok_per_byte_value) / LN2, 5),
    }


def model_cfg(path, a):
    """The structure to rebuild for a file: its own recorded config, then any flag overrides."""
    cfg = read_cfg(path)
    if cfg is None:
        cfg = get("reference").model
    return dataclasses.replace(
        cfg,
        layers=a.layers or cfg.layers,
        depth=a.depth or cfg.depth,
        share_attn=a.share_attn or cfg.share_attn,
        n_kv=a.n_kv or cfg.n_kv,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description="held-out loss of shipped artifacts, with its protocol")
    p.add_argument("files", nargs="+", help="artifact .npz files")
    p.add_argument("--batches", type=int, default=512, help="draw size; 512 = 2.1M tokens, paired se 0.0001")
    p.add_argument("--shards", default=DEFAULT_SHARDS, help="held-out shard directory")
    p.add_argument("--text", default=None, help="text the shards were cut from, checked against the manifest")
    p.add_argument("--tok-per-byte", type=float, default=None, help="override when the corpus has no manifest")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--json", default=DEFAULT_JSON, help="JSONL file to append rows to, '' to skip")
    p.add_argument("--layers", type=int, default=0, help="override unique blocks (0 = from the file)")
    p.add_argument("--depth", type=int, default=0, help="override block applications (0 = from the file)")
    p.add_argument("--share-attn", action="store_true", help="override: one qkv+proj shared by every depth")
    p.add_argument("--n-kv", type=int, default=0, help="override KV heads (0 = from the file)")
    a = p.parse_args(argv)
    cfg = model_cfg(a.files[0], a)

    tpb, ntok, nbytes = (a.tok_per_byte, 0, 0) if a.tok_per_byte else tokens_per_byte(a.shards, a.text)
    print(
        "corpus %s: %d tokens / %d bytes = %.6f tok/byte (BPB = nats * %.4f)"
        % (a.shards, ntok, nbytes, tpb, 1.0 / (1.0 / tpb) / LN2)
    )

    rows = [score(f, a.batches, tpb, a.device, a.shards, cfg) for f in a.files]
    for r in rows:
        print(
            "%-34s %6.2f MiB  %8.4f nats +-%.4f  ppl %7.3f  %.4f BPB  (%d batches, %d tokens)"
            % (r["artifact"], r["mib"], r["nats"], r["nats_se"], r["ppl"], r["bpb"], r["batches"], r["tokens"])
        )
    for r in rows:
        print(json.dumps(r, sort_keys=True))
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
        print("appended %d row(s) to %s" % (len(rows), out))


if __name__ == "__main__":
    main()
