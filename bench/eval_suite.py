"""bench/eval_suite.py -- evaluate TinyStories models on text statistics, discourse structure and
model-internal diagnostics, always against human text measured the same way.

Why: a loss number and a Distinct-3 number each catch one failure mode. This suite covers the rest:
compression (structural repetition), Zipf (vocabulary collapse), predictive entropy (memorisation vs
randomness), sentiment arcs (narrative shape), POS transitions (syntax), Self-BLEU (template collapse),
per-token KL between two quantised artifacts (what the embedding quantiser actually damaged), attention
mass on position 0 and on the diagonal (sink and copy behaviour), and fact retrieval over distance.

Honest limits, stated because a fabricated number is worse than no number:
  - Sentiment uses a hand-written valence lexicon for story words, not VADER or a classifier.
  - POS tags are rule-based (article/preposition/pronoun/verb-suffix/plural/adjective), not a learned tagger.
    Absolute values are crude, but every arm is tagged by the same rules, so the KL comparisons hold.
  - MAUVE needs a foundation-model encoder, which is not installed, so the 3-gram KL stands in for it.
  - The retrieval test asks a 30M children's-story model to recall an inserted fact. If it cannot, the
    honest report is "cannot", not a fitted half-life.

Run: python -u -m bench.eval_suite --files model_ref_codes.npz model_ref_codes_q4.npz
"""
import argparse
import gzip
import math
import re
from collections import Counter

import numpy as np
import sentencepiece as spm
import torch

from bench.generate import sample
from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM

SEP = "<|endoftext|>"
WORD = re.compile(r"[a-z']+")
SENT = re.compile(r"[.!?]+\s+")

HAPPY = set(["happy", "smiled", "laughed", "joy", "excited", "proud", "wonderful", "great", "fun",
             "liked", "loved", "beautiful", "nice"])
SAD = set(["sad", "cried", "tears", "scared", "afraid", "lonely", "hurt", "worried", "sorry", "bad",
           "angry", "lost"])
ANGRY = set(["angry", "mad", "yelled", "shouted", "cross"])


def words(text):
    return WORD.findall(text.lower())


def predictive_entropy(model, sp, text, device, limit=128):
    """Mean next-token entropy along the text: flat-low means memorised, flat-high means random."""
    ids = sp.encode(text, out_type=int)[:limit]
    if len(ids) < 2:
        return float("nan")
    with torch.no_grad():
        logits = model(torch.tensor([ids], device=device))[0, :-1]
    logp = torch.log_softmax(logits.float(), dim=-1)
    return float(-(logp.exp() * logp).sum(dim=-1).mean())


def stream_entropy(tokens):
    if not tokens:
        return float("nan")
    c = Counter(tokens)
    n = len(tokens)
    return -sum((v / n) * math.log(v / n) for v in c.values())


def gzip_ratio(texts):
    blob = "\n".join(texts).encode("utf-8")
    return len(blob) / max(len(gzip.compress(blob, 9)), 1)


def zipf_slope(texts):
    c = Counter(w for t in texts for w in words(t))
    if len(c) < 10:
        return float("nan")
    freqs = np.array(sorted(c.values(), reverse=True), dtype=float)
    ranks = np.arange(1, len(freqs) + 1)
    return float(np.polyfit(np.log(ranks), np.log(freqs), 1)[0])


def sentiment_arc(texts):
    """Mean valence per quarter of each story, then the spread of those means across stories."""
    means, spread = [], []
    for t in texts:
        w = words(t)
        if len(w) < 20:
            continue
        quarters = np.array_split(np.array(w, dtype=object), 4)
        vals = []
        for q in quarters:
            pos = sum(1 for x in q if x in HAPPY)
            neg = sum(1 for x in q if x in SAD or x in ANGRY)
            vals.append((pos - neg) / max(len(q), 1))
        means.append(float(np.mean(vals)))
        spread.append(float(np.std(vals)))
    return (float(np.mean(means)) if means else float("nan"),
            float(np.mean(spread)) if spread else float("nan"))


def pos_tag(w):
    """Rule-based tag; crude on its own, consistent across arms which is what the KL needs."""
    # a lookup table keeps this to one return, and the order of the tests is the classification rule
    tests = [
        (("the", "a", "an", "this", "that", "his", "her", "my", "your"), "DT"),
        (("in", "on", "at", "to", "with", "for", "of", "from", "into", "by", "and", "but", "so"), "IN"),
        (("he", "she", "it", "they", "i", "we", "you"), "PRP"),
        (("was", "were", "is", "are", "had", "has", "did", "could", "would", "will", "can"), "VBZ"),
        (("big", "little", "small", "happy", "sad", "red", "blue", "good", "bad", "new", "old"), "JJ"),
    ]
    tag = next((t for bag, t in tests if w in bag), None)
    if tag:
        return tag
    if w.endswith(("ing", "ed")):
        return "VB"
    if w.endswith("ly"):
        return "RB"
    if w.endswith("s") and not w.endswith("ss"):
        return "NNS"
    return "NN"


def pos_kl(texts, reference, alpha=0.1):
    def counts(ts):
        c = Counter()
        for t in ts:
            tags = [pos_tag(w) for w in words(t)]
            c.update(zip(tags, tags[1:], strict=False))
        return c

    a, b = counts(texts), counts(reference)
    vocab = list(set(a) | set(b))
    na, nb = sum(a.values()) + alpha * len(vocab), sum(b.values()) + alpha * len(vocab)
    kl = 0.0
    for g in vocab:
        pa, pb = (a[g] + alpha) / na, (b[g] + alpha) / nb
        kl += pa * math.log(pa / pb) + pb * math.log(pb / pa)
    return kl / 2


def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def self_bleu(texts, n=3, max_pairs=120):
    """Mean n-gram precision of each story against the others: high means the model tells one story."""
    toks = [words(t) for t in texts]
    scores, pairs = [], 0
    for i, a in enumerate(toks):
        ca = ngram_counts(a, n)
        if not ca:
            continue
        best = []
        for j, b in enumerate(toks):
            if i == j:
                continue
            cb = ngram_counts(b, n)
            hit = sum(min(v, cb[g]) for g, v in ca.items())
            best.append(hit / sum(ca.values()))
            pairs += 1
            if pairs >= max_pairs:
                break
        if best:
            scores.append(float(np.mean(best)))
        if pairs >= max_pairs:
            break
    return float(np.mean(scores)) if scores else float("nan")


def token_kl(model_a, model_b, sp, texts, device, limit=128):
    """Symmetric per-token KL between two models' next-token distributions on the same text."""
    total_a = total_b = 0.0
    n = 0
    for t in texts:
        ids = sp.encode(t, out_type=int)[:limit]
        if len(ids) < 4:
            continue
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            la = torch.log_softmax(model_a(x)[0, :-1].float(), dim=-1)
            lb = torch.log_softmax(model_b(x)[0, :-1].float(), dim=-1)
        total_a += float((la.exp() * (la - lb)).sum(dim=-1).mean())
        total_b += float((lb.exp() * (lb - la)).sum(dim=-1).mean())
        n += 1
    return (total_a / n, total_b / n) if n else (float("nan"), float("nan"))


def attention_stats(model, sp, text, device, limit=128):
    """Per-block mean mass on position 0 (sink), on the previous token (copy), and head entropy."""
    ids = sp.encode(text, out_type=int)[:limit]
    if len(ids) < 8:
        return None
    tok = torch.tensor([ids], device=device)
    with torch.no_grad():
        x = model.emb(tok) + model.pos(torch.arange(len(ids), device=device))[None]
    rows = []
    for block in model.blocks:
        with torch.no_grad():
            h = block.ln1(x)
            q, k, _v = block.qkv(h).split(x.shape[-1], dim=2)
            T = x.shape[1]
            q = q.view(1, T, block.heads, block.hd).transpose(1, 2)
            k = k.view(1, T, block.heads, block.hd).transpose(1, 2)
            if block.qk_norm:
                q, k = block.qn(q), block.kn(k)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(block.hd)
            mask = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
            p = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
            sink = float(p[..., 0].mean())
            prev = float(p.diagonal(offset=-1, dim1=-2, dim2=-1).mean()) if T > 1 else 0.0
            ent = float(-(p.clamp_min(1e-9).log() * p).sum(dim=-1).mean())
            rows.append((sink, prev, ent))
            x = block(x)
    arr = np.array(rows)
    return arr.mean(axis=0)


COLORS = ["red", "blue", "green", "yellow", "black", "brown"]


def retrieval_accuracy(model, sp, filler, device, distances=(16, 64, 128, 256), trials=6):
    """Insert a colour fact, pad with filler tokens, then ask which colour. Chance is 1/6."""
    out = {}
    color_ids = [sp.encode(" " + c, out_type=int) for c in COLORS]
    if not all(len(ids) == 1 for ids in color_ids):
        return out
    color_ids = [ids[0] for ids in color_ids]
    rng = np.random.default_rng(0)
    for n in distances:
        hits = 0
        skipped = False
        for trial in range(trials):
            color = COLORS[trial % len(COLORS)]
            pad = " ".join(rng.choice(filler, size=n, replace=True))
            prompt = "the key is %s . %s what color is the key ? the key is" % (color, pad)
            ids = sp.encode(prompt, out_type=int)
            # never truncate: cutting the front deletes the colour fact, and the row would then score
            # a model asked about a fact it was never shown (at N=256 this prompt is 325 tokens)
            if len(ids) > model.cfg.ctx:
                print("  retrieval N=%d skipped: prompt %d tokens exceeds ctx %d"
                      % (n, len(ids), model.cfg.ctx))
                skipped = True
                break
            with torch.no_grad():
                logits = model(torch.tensor([ids], device=device))[0, -1]
            pick = COLORS[int(logits[torch.tensor(color_ids, device=device)].argmax())]
            hits += int(pick == color)
        if skipped:
            continue          # no row: a missing measurement, not a zero
        out[n] = hits / trials
    return out


def generate_texts(model, sp, prompts, new_tokens, greedy, device):
    texts = []
    torch.manual_seed(0)
    for prompt in prompts:
        idx = torch.tensor([sp.encode(prompt, out_type=int)], device=device)
        texts.append(sp.decode(sample(model, idx, new_tokens, greedy)[0].tolist()))
    return texts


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


def text_metrics(model, sp, texts, human, device, label):
    toks = [words(t) for t in texts]
    flat = [w for t in toks for w in t]
    val, spread = sentiment_arc(texts)
    ent = float(np.nanmean([predictive_entropy(model, sp, t, device) for t in texts]))
    print("%-16s ent %.3f  stream-ent %.3f  gzip %.2f  zipf %+.3f  selfBLEU3 %.3f  "
          "sent %+.3f (spread %.3f)  posKL %.3f"
          % (label, ent, stream_entropy(flat), gzip_ratio(texts), zipf_slope(texts),
             self_bleu(texts), val, spread, pos_kl(texts, human)))
    return {"ent": ent, "gzip": gzip_ratio(texts), "zipf": zipf_slope(texts)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["model_ref_codes.npz", "model_ref_codes_q4.npz"])
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--valid", default="data/tinystories/TinyStories-valid-clean.txt")
    ap.add_argument("--stories", type=int, default=40)
    ap.add_argument("--new-tokens", type=int, default=140)
    a = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    human = human_sample(a.valid, a.stories)
    prompts = [" ".join(t.split()[:6]) for t in human[1:1 + a.stories]]
    filler = [w for t in human for w in words(t)]

    model = TinyLM(get("reference").model)
    load_compressed(a.files[0], model)
    model.to(device).eval()

    print("human: %d stories, mean %.0f words\n" % (len(human), np.mean([len(t.split()) for t in human])))
    text_metrics(model, sp, human, human[1:], device, "human")
    produced = {}
    for path in a.files:
        load_compressed(path, model)
        model.to(device).eval()
        for mode, greedy in (("greedy", True), ("topk", False)):
            label = "%s %s" % (path.replace("model_ref_codes", "emb").replace(".npz", ""), mode)
            texts = generate_texts(model, sp, prompts, a.new_tokens, greedy, device)
            text_metrics(model, sp, texts, human[1:], device, label)
            produced[label] = texts

    print("\nmodel-internal (embedding quantisation damage):")
    a_model = TinyLM(get("reference").model)
    load_compressed(a.files[0], a_model)
    b_model = TinyLM(get("reference").model)
    load_compressed(a.files[1], b_model)
    kl_ab, kl_ba = token_kl(a_model.to(device).eval(), b_model.to(device).eval(), sp,
                            human[1:8], device)
    print("  per-token KL  %s || %s = %.4f   reverse %.4f   (nats/token)"
          % (a.files[0], a.files[1], kl_ab, kl_ba))

    for path, label in ((a.files[0], "emb8"), (a.files[1], "emb4")):
        load_compressed(path, a_model)
        a_model.to(device).eval()
        stats = attention_stats(a_model, sp, human[1], device)
        print("  attention %-6s sink(pos0) %.3f  prev-token %.3f  head entropy %.3f"
              % (label, stats[0], stats[1], stats[2]))

    print("\nfact retrieval over distance (chance 0.167):")
    for path, label in ((a.files[0], "emb8"), (a.files[1], "emb4")):
        load_compressed(path, a_model)
        a_model.to(device).eval()
        acc = retrieval_accuracy(a_model, sp, filler, device)
        print("  %-6s %s" % (label, "  ".join("N=%d %.2f" % (k, v) for k, v in acc.items())))


if __name__ == "__main__":
    main()
