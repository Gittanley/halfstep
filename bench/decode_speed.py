"""bench/decode_speed.py -- four ways to decode with this model, each verified against eager first.

The model is launch-overhead bound: a forward over 1 token takes the same time as one over 256, so the
question is never "how do we do less arithmetic" but "how do we issue fewer kernels". These four strategies
differ only in how the sequence is fed and whether torch replays a captured graph.

Run: python -u -m bench.decode_speed --steps 40
"""
import argparse
import time

import sentencepiece as spm
import torch

from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM


@torch.no_grad()
def eager_plain(model, ids, steps):
    out = ids.clone()
    for _ in range(steps):
        out = torch.cat([out, model(out)[:, -1].argmax(-1, keepdim=True)], dim=1)
    return out


@torch.no_grad()
def eager_cache(model, ids, steps):
    cache = model.new_cache(1)
    logits = model.forward_cached_static(ids[:, :1], cache, 0)
    out = ids.clone()
    for p in range(1, ids.shape[1]):
        logits = model.forward_cached_static(ids[:, p:p + 1], cache, p)
    for p in range(ids.shape[1], ids.shape[1] + steps):
        pick = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, pick], dim=1)
        logits = model.forward_cached_static(pick, cache, p)
    return out


def compiled_cache(model, ids, steps):
    """Same step, captured. Marking each step with cudagraph_mark_step_begin measured 62 ms per step,
    four times worse than leaving it out: it re-records the graph instead of replaying it."""
    fn = torch.compile(model.forward_cached_static, mode="reduce-overhead")
    cache = model.new_cache(1)
    out = ids.clone()
    logits = None
    for p in range(ids.shape[1]):
        logits = fn(ids[:, p:p + 1], cache, p)
    for p in range(ids.shape[1], ids.shape[1] + steps):
        pick = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, pick], dim=1)
        logits = fn(pick, cache, p)
    return out


def compiled_window(model, ids, steps):
    """No cache: a fixed (1, ctx) buffer padded at the END, so the causal mask keeps the real tokens
    uncontaminated. Static shape means one graph, and the pad-shift happens outside it."""
    ctx = model.cfg.ctx
    fn = torch.compile(model, mode="reduce-overhead")
    buf = torch.zeros(1, ctx, dtype=torch.long, device=ids.device)
    buf[0, :ids.shape[1]] = ids[0]
    n = ids.shape[1]
    out = ids.clone()
    for _ in range(steps):
        logits = fn(buf)[0, n - 1]
        pick = logits.argmax()
        if n == ctx:
            buf[0, :-1] = buf[0, 1:].clone()
            n -= 1
        buf[0, n] = pick
        n += 1
        out = torch.cat([out, pick.view(1, 1)], dim=1)
    return out


def rate(fn, model, ids, steps, reps=3):
    fn(model, ids, 3)                    # warm up kernels and any graph capture
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(model, ids, steps)
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return steps / best, best / steps * 1e3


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
    ids = torch.tensor([sp.encode("Once upon a time there was a little girl who", out_type=int)], device=device)

    reference = eager_plain(model, ids, n.steps)
    for name, fn in (("eager plain", eager_plain),
                     ("eager cache", eager_cache),
                     ("compiled cache", compiled_cache),
                     ("compiled window", compiled_window)):
        out = fn(model, ids, n.steps)
        same = torch.equal(out, reference)
        tok, ms = rate(fn, model, ids, n.steps)
        print("%-16s %6.1f tok/s  %6.2f ms/step  identical %s" % (name, tok, ms, same))


if __name__ == "__main__":
    main()
