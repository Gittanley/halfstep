"""bench/train_bpe.py -- train the 8k BPE the reference config assumes, then measure
tokens/byte on a held-out region. Deterministic given the sample and vocab size; no GPU.

Why this exists: cost is fixed per token (trainer/cost_model.py), so tokens/byte decides
the epoch time. A byte tokenizer is 1.0 tokens/byte and an 8k BPE is ~0.2-0.3, which is a
4x difference in compute over the same text.

Backend note: the `tokenizers` (HF) wheel segfaults on this box - Python 3.14 against a
Rust extension built for an older CPython. It imports fine and dies on the first call,
which is exactly the kind of failure that looks like a code bug. sentencepiece 0.2.2 works.
byte_fallback=True is mandatory: TinyStories contains typographic quotes, and without byte
fallback every non-ASCII character collapses into <unk> and the measurement is a lie.
"""
import argparse
import os
import pathlib

import sentencepiece as spm


def train(corpus, vocab_size=8192, sample_bytes=200_000_000, out_prefix="data/tokenizer/ts8k"):
    """Train on the head of the corpus; the tail is reserved for measurement."""
    corpus = pathlib.Path(corpus)
    out_prefix = str(out_prefix)
    pathlib.Path(out_prefix).parent.mkdir(parents=True, exist_ok=True)
    sample_path = out_prefix + ".sample.txt"
    with open(corpus, "rb") as f:
        blob = f.read(sample_bytes)
    text = blob.decode("utf-8", errors="ignore")   # a multi-byte split at the edge is fine
    with open(sample_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    spm.SentencePieceTrainer.train(
        input=sample_path, model_prefix=out_prefix, vocab_size=vocab_size,
        model_type="bpe", character_coverage=1.0, byte_fallback=True,
        max_sentence_length=1_000_000, num_threads=4, minloglevel=2,
        bos_id=-1, eos_id=-1, unk_id=0, pad_id=-1,
    )
    sp = spm.SentencePieceProcessor(model_file=out_prefix + ".model")
    return sp, len(text.encode("utf-8")), sample_path


def measure(sp, corpus, offset_bytes, length_bytes):
    with open(corpus, "rb") as f:
        f.seek(offset_bytes)
        blob = f.read(length_bytes)
    text = blob.decode("utf-8", errors="ignore")
    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(sp.encode(text))
    return n_tokens, n_bytes, (n_tokens / n_bytes) if n_bytes else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/tinystories/TinyStories-train.txt")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--train-mb", type=int, default=200)
    ap.add_argument("--eval-mb", type=int, default=20)
    ap.add_argument("--out-prefix", default="data/tokenizer/ts8k")
    a = ap.parse_args(argv)

    corpus = pathlib.Path(a.corpus)
    total = corpus.stat().st_size
    sp, sampled, sample_path = train(corpus, a.vocab, a.train_mb * 1_000_000, a.out_prefix)
    os.remove(sample_path)
    off = max(0, total - a.eval_mb * 1_000_000)
    n_tok, n_bytes, tpb = measure(sp, corpus, off, a.eval_mb * 1_000_000)
    print("corpus bytes       %d (%.3f GB)" % (total, total / 1e9))
    print("train sample       %.0f MB (head, disjoint from both evals)" % (sampled / 1e6))
    print("vocab              %d" % sp.get_piece_size())
    print("eval tail          %.1f MB  tokens/byte %.4f" % (n_bytes / 1e6, tpb))
    valid = corpus.parent / "TinyStories-valid.txt"
    if valid.exists():
        vt, vb, vtpb = measure(sp, valid, 0, valid.stat().st_size)
        print("eval valid split   %.1f MB  tokens/byte %.4f" % (vb / 1e6, vtpb))
    print("tokens (whole file)%0.3f B" % (total * tpb / 1e9))
    print("epoch at 26.9 us   %.2f h" % (total * tpb * 26.9e-6 / 3600.0))
    print("model              %s.model" % a.out_prefix)


if __name__ == "__main__":
    main()
