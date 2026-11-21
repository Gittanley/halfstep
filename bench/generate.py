"""Does the shipped 12.68 MB artifact actually produce TinyStories text?

Nobody has looked at this model's output. Loss numbers say the distribution is close; they do not say
the text is coherent, and they say nothing about generation speed. This samples from the file that would
be shipped and prints what comes out.

Greedy is deterministic and shows the model's preferred continuation; top-k shows whether the
distribution has life. Neither is a benchmark: a sample either reads like a TinyStory or it does not.

Run: python -m bench.generate --file model_ref_codes.npz --prompts 4
"""
import argparse
import time

import sentencepiece as spm
import torch

from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM


@torch.no_grad()
def sample(model, idx, new_tokens, greedy, top_k=50, temperature=0.9):
    for _ in range(new_tokens):
        logits = model(idx)[:, -1, :]
        if greedy:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            k = min(top_k, logits.shape[-1])
            vals, ids = logits.topk(k, dim=-1)
            probs = torch.softmax(vals / temperature, dim=-1)
            nxt = ids.gather(-1, torch.multinomial(probs, 1))
        idx = torch.cat([idx, nxt], dim=1)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="model_ref_codes.npz")
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--new-tokens", type=int, default=90)
    ap.add_argument("--prompt", default="Once upon a time")
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = get(args.rung).model
    model = TinyLM(cfg)
    load_compressed(args.file, model)
    model.eval()
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)

    start = sp.encode(args.prompt, out_type=int)
    idx = torch.tensor([start], dtype=torch.long)
    for mode, greedy in (("greedy", True), ("top-k 50, T 0.9", False)):
        out = sample(model, idx, args.new_tokens, greedy)
        text = sp.decode(out[0].tolist())
        print("\n[%s]\n%s" % (mode, text))

    # generation speed: the file's real cost per token, not a training number
    idx = torch.tensor([start], dtype=torch.long)
    sample(model, idx, 5, True)                      # warmup
    t0 = time.perf_counter()
    sample(model, idx, 40, True)
    dt = time.perf_counter() - t0
    print("\ngeneration: %.1f tok/s over 40 greedy tokens (batch 1, no KV cache)" % (40 / dt))
    print("note: no KV cache, so this is a floor on generation speed, not a peak.")


if __name__ == "__main__":
    main()
