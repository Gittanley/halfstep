"""trainer/data.py -- token shards and a deterministic sampler.

Why shards: the deduplicated corpus is 1.59 GB, which tokenizes to ~381M tokens. Loading that
as one array works but makes every experiment depend on a 3-minute tokenizer pass and pins
~760 MB of RAM as uint16. Shards are tokenized once, memory-mapped thereafter, and the
manifest carries the numbers that make a run reproducible: source bytes, token count,
tokens/byte, vocab, dtype, tokenizer file.

uint16 is chosen because the vocabulary is 8192. `write_shards` refuses a larger vocabulary
rather than silently truncating token ids, which would be an unrecoverable data bug.

Cross-shard crops are skipped, never wrapped: a batch never contains tokens from two shards.
The cost is at most `seq_len` tokens per shard boundary, i.e. under 0.001% at 100M-token
shards, and the benefit is that a batch always comes from one contiguous memmap.
"""
import argparse
import json
import pathlib

import numpy as np


def write_shards(text_path, tok, out_dir, tokens_per_shard=100_000_000, dtype=np.uint16,
                 limit_bytes=None, chunk_bytes=32 << 20):
    """Tokenize `text_path` and write shard-NNNNNN.bin files plus manifest.json.

    Reads and tokenizes in chunks of `chunk_bytes` at line boundaries. The first version read the
    whole corpus and called encode() once, which raised MemoryError on the 1.59 GB deduped corpus:
    the decoded string, the python list of 381M ids and the numpy copy do not fit together. Chunking
    at newlines is safe because every story is one line, and a test asserts that chunked and
    whole-file tokenization agree on a sample.
    """
    vocab = tok.get_piece_size() if hasattr(tok, "get_piece_size") else getattr(tok, "vocab_size", 0)
    if vocab > np.iinfo(dtype).max + 1:
        raise ValueError("vocab %d does not fit in %s" % (vocab, np.dtype(dtype).name))
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = []
    pending = []                     # token arrays not yet written
    held = 0                         # tokens sitting in `pending`
    written = 0                      # tokens already written to shards
    bytes_read = 0
    chunk, chunk_len = [], 0

    def flush_shard(force=False):
        nonlocal pending, held, written
        while held and (force or held >= tokens_per_shard):
            ids = np.concatenate(pending) if len(pending) > 1 else pending[0]
            take = ids if force else ids[:tokens_per_shard]
            rest = ids[take.size:]
            name = "shard-%06d.bin" % len(shards)
            take.tofile(str(out_dir / name))
            shards.append({"file": name, "tokens": int(take.size), "offset": int(written)})
            written += int(take.size)
            pending = [rest] if rest.size else []
            held = int(rest.size)

    def emit(lines):
        nonlocal pending, held
        ids = np.asarray(tok.encode("".join(lines)), dtype=dtype)
        if ids.size:
            pending.append(ids)
            held += int(ids.size)
            flush_shard()

    with open(text_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            chunk.append(line)
            n = len(line.encode("utf-8", errors="ignore"))
            chunk_len += n
            bytes_read += n
            if chunk_len >= chunk_bytes:
                emit(chunk)
                chunk, chunk_len = [], 0
            if limit_bytes and bytes_read >= limit_bytes:
                break
        if chunk:
            emit(chunk)
    flush_shard(force=True)

    manifest = {
        "source": str(text_path),
        "source_bytes": bytes_read,
        "tokens": int(written),
        "tokens_per_byte": float(written / bytes_read) if bytes_read else 0.0,
        "vocab": int(vocab),
        "note": "text is decoded as UTF-8 before tokenizing; this pipeline is for text, "
                "not arbitrary bytes",
        "dtype": np.dtype(dtype).name,
        "tokens_per_shard": int(tokens_per_shard),
        "shards": shards,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def open_shards(out_dir, budget_gib=2.0):
    """A Shards view that caches to RAM when the corpus fits a budget, and says which it did.

    A memmap batch is 16k scattered reads and measured 51.6 ms of a 204 ms step (bench/data_path.py);
    cached it is 0.12 ms. Whether the corpus fits is a fact, not a preference, so the choice is made
    here once and announced, never guessed per call site.
    """
    view = Shards(out_dir)
    nbytes = view.bytes_on_disk
    if nbytes <= budget_gib * 2**30:
        print("data: %s is %.1f MiB, cached in RAM (a memmap batch costs ~50 ms/step)" % (out_dir, nbytes / 2**20))
        return Shards(out_dir, cache=True)
    print("data: %s is %.1f GiB, over the %.1f GiB cache budget -- memmapped, ~50 ms/step of page faults"
          % (out_dir, nbytes / 2**30, budget_gib))
    return view


def load_manifest(out_dir):
    return json.loads((pathlib.Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))


class Shards:
    """Memory-mapped view over a shard set, with a deterministic sampler."""

    def __init__(self, out_dir, cache=False):
        """cache=True copies the shards into RAM: a batch is 16k scattered 1 KB reads, and page faults
        on a memmap cost 171 ms of a 991 ms step at batch 32 x 512 (bench/data_path.py)."""
        self.dir = pathlib.Path(out_dir)
        self.manifest = load_manifest(self.dir)
        self.dtype = np.dtype(self.manifest["dtype"])
        self.shards = [np.memmap(str(self.dir / s["file"]), dtype=self.dtype, mode="r")
                       for s in self.manifest["shards"]]
        if cache:
            self.shards = [np.array(sh, dtype=sh.dtype) for sh in self.shards]
        sizes = np.array([len(s) for s in self.shards], dtype=np.int64)
        if sizes.sum() != self.manifest["tokens"]:
            raise ValueError("manifest says %d tokens, shards hold %d"
                             % (self.manifest["tokens"], sizes.sum()))
        self.sizes = sizes

    @property
    def bytes_on_disk(self):
        return int(sum(len(s) * s.dtype.itemsize for s in self.shards))

    @property
    def total_tokens(self):
        return int(self.sizes.sum())

    def shard(self, i):
        return self.shards[i]

    def batch(self, batch_size, seq_len, gen):
        """One batch from a single shard. Shards shorter than seq_len+1 are skipped."""
        usable = np.flatnonzero(self.sizes > seq_len + 1)
        if usable.size == 0:
            raise ValueError("no shard longer than seq_len+1")
        w = self.sizes[usable].astype(np.float64)
        pick = int(gen.choice(usable, p=w / w.sum()))
        data = self.shards[pick]
        n = len(data)
        starts = gen.integers(0, n - seq_len - 1, size=batch_size)
        idx = starts[:, None] + np.arange(seq_len)[None, :]
        x = np.asarray(data[idx], dtype=np.int64)
        y = np.asarray(data[idx + 1], dtype=np.int64)
        return x, y


def main(argv=None):
    import sentencepiece as spm

    ap = argparse.ArgumentParser(description="tokenize a corpus into uint16 shards")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens-per-shard", type=int, default=100_000_000)
    ap.add_argument("--limit-bytes", type=int, default=None)
    a = ap.parse_args(argv)
    tok = spm.SentencePieceProcessor(model_file=a.tokenizer)
    m = write_shards(a.corpus, tok, a.out, a.tokens_per_shard, limit_bytes=a.limit_bytes)
    print("shards        %d" % len(m["shards"]))
    print("tokens        %d" % m["tokens"])
    print("tokens/byte   %.4f" % m["tokens_per_byte"])
    print("vocab         %d (%s)" % (m["vocab"], m["dtype"]))


if __name__ == "__main__":
    main()
