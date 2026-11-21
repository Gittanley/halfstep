"""bench/long_prose.py -- generate prose longer than the model's 512-position context.

The pos table has exactly cfg.ctx rows, so anything past 512 tokens has to run in a sliding window:
keep the last 512 tokens, renumber their positions from 0. That keeps generating but every step back past
512 is conditioned on a window whose start is mid-story, which is not what the model was trained on.
Both flavours are reported so the difference is visible rather than assumed.

Run: python -u -m bench.long_prose --tokens 512 1024 4096
"""
import argparse
import pathlib
import time
from collections import Counter

import sentencepiece as spm
import torch

from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM


def repeat_stats(text):
    words = text.split()
    grams = Counter(tuple(words[i:i + 5]) for i in range(len(words) - 4))
    top = max(grams.values()) if grams else 0
    return len(grams) / max(1, len(words) - 4), top


@torch.no_grad()
def generate(model, ids, tokens, ctx, device):
    """Greedy decode. `tokens` may exceed ctx: the window slides and positions restart at 0."""
    seq = list(ids)
    window = seq[-ctx:]
    t0 = time.perf_counter()
    for _ in range(tokens):
        x = torch.tensor([window], device=device)
        nxt = int(model(x)[0, -1].argmax())
        seq.append(nxt)
        window = seq[-ctx:]
    torch.cuda.synchronize()
    return seq[len(ids):], tokens / (time.perf_counter() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="model_ref_codes.npz")
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--tokens", type=int, nargs="+", default=[512, 1024, 4096])
    n = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLM(get(n.rung).model)
    load_compressed(n.file, model)
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=n.tokenizer)
    ctx = model.cfg.ctx

    prompt = "Once upon a time, there was a little girl named Lily who loved to play in the garden."
    ids = sp.encode(prompt, out_type=int)

    for want in n.tokens:
        new, rate = generate(model, ids, want, ctx, device)
        text = sp.decode(new)
        words = len(text.split())
        distinct, top = repeat_stats(text)
        kind = "native" if want <= ctx else "sliding window of %d" % ctx
        print("\n=== %d tokens (%s): %d words, %.1f tok/s, distinct-5gram %.3f, worst 5-gram x%d"
              % (want, kind, words, rate, distinct, top))
        print(text[:700].strip())
        pathlib.Path("logs").mkdir(exist_ok=True)
        out = pathlib.Path("logs") / ("prose_%d.txt" % want)
        out.write_text(text, encoding="utf-8")
        if len(text) > 1400:
            print("--- tail ---")
            print(text[-500:].strip())


if __name__ == "__main__":
    main()
