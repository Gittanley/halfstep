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

_OPTS = {"backend": ""}


@torch.no_grad()
def eager_plain(model, ids, steps):
    out = ids.clone()
    for _ in range(steps):
        out = torch.cat([out, model(out)[:, -1].argmax(-1, keepdim=True)], dim=1)
    return out


@torch.no_grad()
def eager_cache(model, ids, steps):
    cache = model.new_cache(ids.shape[0])
    logits = model.forward_cached_static(ids[:, :1], cache, 0)
    out = ids.clone()
    for p in range(1, ids.shape[1]):
        logits = model.forward_cached_static(ids[:, p : p + 1], cache, p)
    for p in range(ids.shape[1], ids.shape[1] + steps):
        pick = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, pick], dim=1)
        logits = model.forward_cached_static(pick, cache, p)
    return out


def _compiled(fn, backend):
    """Inductor's CPU C++ codegen wants omp.h, which this MSVC install lacks, so a graph capture
    backend is used when asked: `cudagraphs` measures the launch overhead WITHOUT generating code."""
    if backend:
        return torch.compile(fn, backend=backend)
    return torch.compile(fn, mode="reduce-overhead")


def compiled_cache(model, ids, steps):
    """Same step, captured. Marking each step with cudagraph_mark_step_begin measured 62 ms per step,
    four times worse than leaving it out: it re-records the graph instead of replaying it."""
    fn = _compiled(model.forward_cached_static, _OPTS["backend"])
    cache = model.new_cache(ids.shape[0])
    out = ids.clone()
    logits = None
    for p in range(ids.shape[1]):
        logits = fn(ids[:, p : p + 1], cache, p)
    for p in range(ids.shape[1], ids.shape[1] + steps):
        pick = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, pick], dim=1)
        logits = fn(pick, cache, p)
    return out


def compiled_window(model, ids, steps):
    """No cache: a fixed (1, ctx) buffer padded at the END, so the causal mask keeps the real tokens
    uncontaminated. Static shape means one graph, and the pad-shift happens outside it."""
    ctx = model.cfg.ctx
    fn = _compiled(model, _OPTS["backend"])
    buf = torch.zeros(1, ctx, dtype=torch.long, device=ids.device)
    buf[0, : ids.shape[1]] = ids[0]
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


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def graph_cache(model, ids, steps):
    """One hand-captured CUDA graph for the single-token step, replayed per token.

    `torch.compile` needs inductor's C++/Triton codegen, which fails here (no omp.h for the CPU side), so the
    graph is captured directly. Buffers are static: the token and the position are written by the host into
    captured tensors, so one graph serves every position of the context.
    """
    n = ids.shape[0]
    off = torch.zeros(1, dtype=torch.long, device=ids.device)
    cache = model.new_cache(n)
    tok = torch.zeros(n, 1, dtype=torch.long, device=ids.device)
    # Capture FIRST: the warmup and the captured call write into the kv buffers at position 0, so the
    # prefill that fills the real prompt has to come after them, not before.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # capture must not see a cold allocator
        for _ in range(3):
            model.forward_cached_graph(tok, cache, off)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_logits = model.forward_cached_graph(tok, cache, off)
    logits = None
    for p in range(ids.shape[1]):
        logits = model.forward_cached_graph(ids[:, p : p + 1], cache, p)
    out = ids.clone()
    for p in range(ids.shape[1], ids.shape[1] + steps):
        pick = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, pick], dim=1)
        tok.copy_(pick)
        off.fill_(p)
        graph.replay()
        logits = static_logits
    return out


@torch.no_grad()
def graph_vs_cache(model, ids, steps):
    """Lockstep logits: a token mismatch is only a bug if the logits differ, not if a near tie flips."""
    a, b = model.new_cache(ids.shape[0]), model.new_cache(ids.shape[0])
    off = torch.zeros(1, dtype=torch.long, device=ids.device)
    tok = torch.zeros(ids.shape[0], 1, dtype=torch.long, device=ids.device)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            model.forward_cached_graph(tok, b, off)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        capped = model.forward_cached_graph(tok, b, off)
    want = None
    for p in range(ids.shape[1]):
        want = model.forward_cached_static(ids[:, p : p + 1], a, p)
        model.forward_cached_graph(ids[:, p : p + 1], b, p)  # same tokens into the graph's cache
    worst = 0.0
    gap = 0.0
    for p in range(ids.shape[1], ids.shape[1] + steps):
        tok.copy_(want[:, -1].argmax(-1, keepdim=True))
        off.fill_(p)
        graph.replay()
        # Same position, same cache content, two paths: the static step is the reference for this one.
        want = model.forward_cached_static(tok, a, p)
        worst = max(worst, float((want - capped).abs().max()))
        top = want.topk(2, dim=-1).values
        gap = max(gap, float((top[..., 0] - top[..., 1]).min()))
    return worst, gap


def rate(fn, model, ids, steps, reps=3):
    """Best of `reps` runs. A contended timing is not a number, so the best is reported, not the mean."""
    fn(model, ids, 3)  # warm up kernels and any graph capture
    _sync()
    best = float("inf")
    for _ in range(reps):
        _sync()
        t0 = time.perf_counter()
        fn(model, ids, steps)
        _sync()
        best = min(best, time.perf_counter() - t0)
    return steps / best, best / steps * 1e3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="model_ref_codes.npz")
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--device", default="", help="default: cuda when present, else cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads; 0 leaves the default")
    ap.add_argument("--skip-compiled", action="store_true", help="CPU inductor needs omp.h; skip the two")
    ap.add_argument("--batch", type=int, default=1, help="replicate the prompt; decode is launch-bound")
    ap.add_argument("--backend", default="", help="torch.compile backend, e.g. cudagraphs")
    ap.add_argument("--check-graph", action="store_true", help="logit-level graph vs cache parity")
    n = ap.parse_args(argv)

    _OPTS["backend"] = n.backend
    if n.threads:
        torch.set_num_threads(n.threads)
    device = n.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyLM(get(n.rung).model)
    load_compressed(n.file, model)
    model.to(device).eval()
    sp = spm.SentencePieceProcessor(model_file=n.tokenizer)
    ids = torch.tensor([sp.encode("Once upon a time there was a little girl who", out_type=int)], device=device)
    if n.batch > 1:
        ids = ids.repeat(n.batch, 1)

    n_par = sum(p.numel() for p in model.parameters())
    print("device %s  threads %d  params %s  steps %d" % (device, torch.get_num_threads(), f"{n_par:,}", n.steps))
    reference = eager_plain(model, ids, n.steps)
    if n.check_graph:
        worst, gap = graph_vs_cache(model, ids, n.steps)
        print("graph vs static cache: max |logit diff| %.2e, smallest top-1 margin %.2e" % (worst, gap))

    arms = [("eager plain", eager_plain), ("eager cache", eager_cache)]
    if device == "cuda":
        arms.append(("graph cache", graph_cache))
    if not n.skip_compiled:
        arms += [("compiled cache", compiled_cache), ("compiled window", compiled_window)]
    for name, fn in arms:
        out = fn(model, ids, n.steps)
        same = torch.equal(out, reference)
        tok, ms = rate(fn, model, ids, n.steps)
        # Stability, not just speed: the same call must give the same tokens every time.
        again = fn(model, ids, n.steps)
        stable = torch.equal(again, out)
        print("%-16s %7.1f tok/s  %7.2f ms/step  identical %s  repeatable %s" % (name, tok * n.batch, ms, same, stable))


if __name__ == "__main__":
    main()
