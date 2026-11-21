"""bench/kv_cache.py -- generation speed with and without a KV cache, on the shipped artifact.

Without a cache every new token re-runs the whole prefix, so token N costs N positions of work. With one,
each step is a single position. This measures both on the same model, at two prompt lengths, and checks the
greedy token sequence is identical first: a cache that changes the text is not a speedup.

Run: python -u -m bench.kv_cache --file model_ref_codes.npz
"""
import argparse
import time

import sentencepiece as spm
import torch

from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM


@torch.no_grad()
def greedy_plain(model, idx, steps):
    for _ in range(steps):
        logits = model(idx)[:, -1]
        idx = torch.cat([idx, logits.argmax(dim=-1, keepdim=True)], dim=1)
    return idx


@torch.no_grad()
def greedy_cached(model, idx, steps):
    logits, past = model.forward_cached(idx, None, 0)
    offset = idx.shape[1]
    for _ in range(steps):
        pick = logits[:, -1].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, pick], dim=1)
        logits, past = model.forward_cached(pick, past, offset)
        offset += 1
    return idx


def timed(fn, model, idx, steps, repeats=3):
    fn(model, idx, 3)                       # warm up kernels and allocator
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(model, idx, steps)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return steps / best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="model_ref_codes.npz")
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--steps", type=int, default=40)
    n = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLM(get(n.rung).model)
    load_compressed(n.file, model)
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=n.tokenizer)

    for prompt_words in (8, 128):
        prompt = "Once upon a time there was a little girl who " * 20
        ids = sp.encode(" ".join(prompt.split()[:prompt_words]), out_type=int)
        idx = torch.tensor([ids], device=device)

        plain = greedy_plain(model, idx, n.steps)
        cached = greedy_cached(model, idx, n.steps)
        same = torch.equal(plain, cached)

        slow = timed(greedy_plain, model, idx, n.steps)
        fast = timed(greedy_cached, model, idx, n.steps)
        print("prompt %3d tokens  same output %-5s  no cache %6.1f tok/s  cache %6.1f tok/s  speedup %.1fx"
              % (prompt_words, same, slow, fast, fast / slow))
        if not same:
            print("  MISMATCH: %s" % (sp.decode(plain[0].tolist())[:120],))
            print("  cached   : %s" % (sp.decode(cached[0].tolist())[:120],))


if __name__ == "__main__":
    main()
