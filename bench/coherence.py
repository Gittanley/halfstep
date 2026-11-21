"""bench/coherence.py -- measure generated text against human text, instead of reading it and nodding.

Loss cannot see looping, entity drift or a distribution that has collapsed onto one phrasing. These
metrics can, and each is reported against a human sample measured the same way, because a raw number
like "Distinct-3 = 0.86" means nothing without the value human text scores on this corpus.

  distinct-n      unique n-grams / all n-grams, over words. Falls sharply when a model loops.
  max repeat      the largest count of any single 5-word sequence in one story.
  KL(3-gram)      symmetric KL between the generated and human word-3-gram distributions, add-alpha
                  smoothed. This is a stand-in for MAUVE: MAUVE's real signal comes from a large
                  pretrained encoder, which is not installed here, and using our own 30M model as the
                  encoder would make the score say more about it than about the text.
  cosine drift    mean adjacent-sentence cosine on two embeddings: a hashed bag of words (no model, no
                  downloads) and the LM's own final hidden state (a forward hook on the last norm).
  names           distinct capitalised names per story, and the share of pronouns. Character drift in
                  this corpus shows up as a story that keeps introducing new names.

Run: python -u -m bench.coherence --files model_ref_codes.npz model_ref_codes_q4.npz
"""
import argparse
import math
import re
import zlib
from collections import Counter

import sentencepiece as spm
import torch

from bench.generate import sample
from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM

SEP = "<|endoftext|>"
WORD = re.compile(r"[a-z']+")
CAP = re.compile(r"\b[A-Z][a-z]{1,15}\b")
SENT = re.compile(r"[.!?]+\s+")
PRONOUNS = ("he", "she", "his", "her", "him", "they", "their")


def words(text):
    return WORD.findall(text.lower())


def distinct_n(tokens, n):
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def max_repeat(tokens, n=5):
    if len(tokens) < n:
        return 0
    grams = Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return max(grams.values())


def kl_3gram(texts, reference, alpha=0.1):
    """Symmetric KL between word-3-gram distributions of two text sets."""
    def counts(texts_):
        c = Counter()
        for t in texts_:
            w = words(t)
            c.update(tuple(w[i:i + 3]) for i in range(len(w) - 2))
        return c

    a, b = counts(texts), counts(reference)
    vocab = list(set(a) | set(b))
    na, nb = sum(a.values()) + alpha * len(vocab), sum(b.values()) + alpha * len(vocab)
    kl = 0.0
    for g in vocab:
        pa = (a[g] + alpha) / na
        pb = (b[g] + alpha) / nb
        kl += pa * math.log(pa / pb) + pb * math.log(pb / pa)
    return kl / 2


def bow_vector(text, dim=256):
    v = torch.zeros(dim)
    for w in words(text):
        v[zlib.crc32(w.encode()) % dim] += 1.0
    n = v.norm()
    return v / n if n > 0 else v


def pairwise(vectors):
    if len(vectors) < 2:
        return float("nan")
    return float(torch.stack([vectors[i] @ vectors[i + 1] for i in range(len(vectors) - 1)]).mean())


def lm_sentence_vectors(model, sp, text, device):
    """Mean-pooled last hidden state per sentence, from a hook so the model need not expose internals."""
    captured = {}

    def hook(_module, _inputs, output):
        captured["h"] = output.detach()

    handle = model.lnf.register_forward_hook(hook)
    vectors = []
    try:
        for sentence in [s for s in SENT.split(text) if s.strip()]:
            ids = sp.encode(sentence, out_type=int)[:64] or [1]
            with torch.no_grad():
                model(torch.tensor([ids], device=device))
            vectors.append(captured["h"][0].mean(dim=0).float().cpu())
    finally:
        handle.remove()
    return [v / v.norm() if v.norm() > 0 else v for v in vectors]


def names(text):
    # Drop the first word of every sentence: capitalisation there says nothing about names.
    sentences = [s.strip() for s in SENT.split(text) if s.strip()]
    body = " ".join(" ".join(s.split()[1:]) for s in sentences)
    caps = [c for c in CAP.findall(body) if c.lower() not in ("once", "the", "then", "one", "she", "he")]
    w = words(body)
    pronoun_share = sum(1 for t in w if t in PRONOUNS) / max(len(w), 1)
    return len(set(caps)), pronoun_share


def score(texts, reference, model, sp, device):
    toks = [words(t) for t in texts]
    flat = [t for w in toks for t in w]
    bows = [[bow_vector(sent) for sent in SENT.split(t) if sent.strip()] for t in texts]
    drift = [pairwise(v) for v in bows]
    lms = [pairwise(lm_sentence_vectors(model, sp, t, device)) for t in texts]
    nm = [names(t) for t in texts]
    return {
        "distinct-1": sum(distinct_n(t, 1) for t in toks) / len(toks),
        "distinct-2": sum(distinct_n(t, 2) for t in toks) / len(toks),
        "distinct-3": sum(distinct_n(t, 3) for t in toks) / len(toks),
        "max repeat 5": sum(max_repeat(t) for t in toks) / len(toks),
        "KL 3-gram vs human": kl_3gram(texts, reference),
        "cos drift (bow)": sum(drift) / len(drift),
        "cos drift (lm)": sum(lms) / len(lms),
        "names per story": sum(n for n, _ in nm) / len(nm),
        "pronoun share": sum(p for _, p in nm) / len(nm),
        "pooled distinct-1": distinct_n(flat, 1),
    }


def human_sample(path, count, limit_words=150):
    stories = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for chunk in f.read().split(SEP):
            text = " ".join(chunk.split())
            if len(text.split()) < 60:
                continue
            stories.append(" ".join(text.split()[:limit_words]))
            if len(stories) >= count:
                break
    return stories


def report(mode, texts, reference, model, sp, device):
    s = score(texts, reference, model, sp, device)
    print("%-22s %s" % (mode, "  ".join("%s %.4f" % (k, v) for k, v in s.items() if k != "max repeat 5")
                        + "  max repeat 5 %.2f" % s["max repeat 5"]))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["model_ref_codes.npz"])
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--valid", default="data/tinystories/TinyStories-valid-clean.txt")
    ap.add_argument("--stories", type=int, default=12)
    ap.add_argument("--new-tokens", type=int, default=140)
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    human = human_sample(a.valid, a.stories)
    model = TinyLM(get("reference").model)
    load_compressed(a.files[0], model)
    model.to(device).eval()

    print("human sample: %d stories, mean %.0f words" % (len(human), sum(len(t.split()) for t in human) / len(human)))
    report("human", human, human[1:], model, sp, device)

    for path in a.files:
        load_compressed(path, model)
        model.to(device).eval()
        for mode, greedy in (("greedy", True), ("top-k 50 T 0.9", False)):
            torch.manual_seed(0)
            texts = []
            for story in human[1:1 + a.stories]:
                prompt = " ".join(story.split()[:6])
                idx = torch.tensor([sp.encode(prompt, out_type=int)], device=device)
                out = sample(model, idx, a.new_tokens, greedy)
                texts.append(sp.decode(out[0].tolist()))
            report("%s %s" % (path.replace("model_ref_codes", "").replace(".npz", "") or "emb8", mode),
                   texts, human[1:], model, sp, device)


if __name__ == "__main__":
    main()
