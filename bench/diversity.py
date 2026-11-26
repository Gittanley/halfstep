"""A diversity metric with an error bar, and its control.

The compression decision (8-bit vs 4-bit embedding) was once made on greedy distinct-n, and a later control
showed that greedy text is chaos-dominated: a random 1% scale jitter moved distinct-3 further than the
fitted scales did. So the metric that decides variety needs three properties: an error bar, a reaction to a
structural damage that is known to exist (the 4-bit embedding loops), and no reaction to a perturbation that
cannot help (a byte-matched random jitter).

Measured here per artifact: distinct-3 and distinct-5 on sampled text, the novel-4-gram fraction, and the
zlib bits per token of the concatenated sample (an assumption-free floor, no estimator bias), each with a
bootstrap standard error over samples.

    python -u -m bench.diversity --files model_ref_codes.npz model_ref_codes_q4.npz
"""

import argparse
import json
import zlib

import numpy as np
import sentencepiece as spm
import torch

from bench.score import model_cfg
from trainer.export import load_compressed
from trainer.model import TinyLM

PROMPTS = (
    "Once upon a time",
    "One day, a little girl named Lily",
    "Tom saw a big red ball",
    "The dog ran to the park",
    "It was a sunny day and",
    "Anna found a small box",
    "In the forest lived a",
    "Sam wanted to play with",
    "The cat sat on the mat and",
    "Every morning the farmer went",
    "A small bird flew over the",
    "Mom said it was time for bed",
    "The little boy was very happy",
    "In the big city there was a",
    "The rabbit found a carrot in",
    "Papa made a cake for the",
)


@torch.no_grad()
def sample(model, sp, prompt, new_tokens, temperature, top_k, seed):
    torch.manual_seed(seed)
    idx = torch.tensor([sp.encode(prompt, out_type=int)], dtype=torch.long)
    for _ in range(new_tokens):
        logits = model(idx)[:, -1, :]
        k = min(top_k, logits.shape[-1])
        vals, ids = logits.topk(k, dim=-1)
        probs = torch.softmax(vals / temperature, dim=-1)
        nxt = ids.gather(-1, torch.multinomial(probs, 1))
        idx = torch.cat([idx, nxt], dim=1)
    return sp.decode(idx[0].tolist()[len(sp.encode(prompt)) :])


@torch.no_grad()
def sample_cached(model, sp, prompt, new_tokens, temperature, top_k, seed):
    """Same sampling as `sample`, one position of work per token instead of re-running the prefix."""
    torch.manual_seed(seed)
    idx = torch.tensor([sp.encode(prompt, out_type=int)], dtype=torch.long)
    logits, past = model.forward_cached(idx)
    off, out = idx.shape[1], []
    for _ in range(min(new_tokens, model.cfg.ctx - off)):
        lg = logits[:, -1, :]
        k = min(top_k, lg.shape[-1])
        vals, ids = lg.topk(k, dim=-1)
        probs = torch.softmax(vals / temperature, dim=-1)
        nxt = ids.gather(-1, torch.multinomial(probs, 1))
        out.append(int(nxt.item()))
        logits, past = model.forward_cached(nxt, past, offset=off)
        off += 1
    return sp.decode(out)


def ngrams(tokens, n):
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def metrics(texts, sp):
    """Per-sample metrics; the caller bootstraps over samples to get an error bar."""
    out = {"distinct3": [], "distinct5": [], "novel4": [], "bits_per_token": []}
    seen4 = set()
    for t in texts:
        toks = sp.encode(t, out_type=int)
        g3, g5 = ngrams(toks, 3), ngrams(toks, 5)
        out["distinct3"].append(len(set(g3)) / max(len(g3), 1))
        out["distinct5"].append(len(set(g5)) / max(len(g5), 1))
        # novelty against everything generated BEFORE this sample, so it grows with real variety
        g4 = ngrams(toks, 4)
        out["novel4"].append(sum(1 for g in g4 if g not in seen4) / max(len(g4), 1))
        seen4.update(g4)
        out["bits_per_token"].append(8.0 * len(zlib.compress(t.encode("utf-8"), 9)) / max(len(toks), 1))
    return out


def boot(vals, n=2000, seed=0):
    v = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n, v.size))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(m.std(ddof=1))


def run(path, sp, new_tokens, temperature, top_k, seeds=1):
    ns = argparse.Namespace(layers=0, depth=0, share_attn=False, n_kv=0)
    model = TinyLM(model_cfg(path, ns))
    load_compressed(path, model)
    model.eval()
    grid = [(i, s) for i, _ in enumerate(PROMPTS) for s in range(seeds)]
    texts = [sample_cached(model, sp, PROMPTS[i], new_tokens, temperature, top_k, seed=1000 * s + i) for i, s in grid]
    raw = metrics(texts, sp)
    res = {k: dict(dict(zip(("mean", "se"), boot(v), strict=True))) for k, v in raw.items()}
    res["sample"] = texts[:2]
    res["raw"] = {k: [round(float(x), 6) for x in v] for k, v in raw.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["model_ref_codes.npz"])
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=1, help="samples per prompt; 4x16 prompts = 64 samples")
    ap.add_argument("--out", default="logs/diversity.json")
    args = ap.parse_args()
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    out = {}
    for f in args.files:
        res = run(f, sp, args.new_tokens, args.temperature, args.top_k, args.seeds)
        out[f] = res
        print(f, json.dumps({k: v for k, v in res.items() if k != "sample"}))
        print("   e.g.", res["sample"][0].replace("\n", " ")[:150])
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
