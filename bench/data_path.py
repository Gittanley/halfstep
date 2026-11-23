"""Where the non-GEMM time of a step goes: the loader, the copy, and the attention backend.

Two items on the local-speed list were unpriced (`docs/REPORT.md` open items): the data path, which the
profiler could not see because it measures kernels only, and the SDPA backend choice, which was never
compared on this card. Both are cheap to measure and neither has been.

    python -u -m bench.data_path
"""

import time

import numpy as np
import torch
import torch.nn.functional as F

from trainer.configs import get
from trainer.data import Shards
from trainer.model import TinyLM

DEV = "cuda"
BATCH, SEQ = 32, 512


def _time(fn, warm=2, reps=7):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))


def loader(shards, tag=""):
    gen = np.random.default_rng(0)
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        shards.batch(BATCH, SEQ, gen)
    draw = (time.perf_counter() - t0) / n * 1e3
    x, y = shards.batch(BATCH, SEQ, gen)
    numpy_ms = _time(lambda: shards.batch(BATCH, SEQ, gen))
    copy_ms = _time(
        lambda: (torch.as_tensor(x, dtype=torch.long, device=DEV), torch.as_tensor(y, dtype=torch.long, device=DEV))
    )
    print(
        "loader %-7s draw %.2f ms  draw+copy %.2f ms  copy alone %.2f ms  (numpy path %.2f ms)"
        % (tag, draw, draw + copy_ms, copy_ms, numpy_ms)
    )
    return draw + copy_ms


def attention_backends(model, x):
    """SDPA backend cost on this card. Flash needs sm_80, so the choice is math or memory-efficient."""
    cfg = model.cfg
    B, T = x.shape
    hd = cfg.d // cfg.heads
    q = torch.randn(B, cfg.heads, T, hd, device=DEV, dtype=torch.float32) * 0.1
    k = torch.randn(B, cfg.heads, T, hd, device=DEV, dtype=torch.float32) * 0.1
    v = torch.randn_like(q)
    out = {}
    for name, ctx in (
        ("default", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)),
        ("math", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)),
        ("efficient", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION)),
    ):
        try:
            with ctx:
                ms = _time(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
            out[name] = ms
        except Exception as e:
            out[name] = "unavailable: %s" % type(e).__name__
    for kk, vv in out.items():
        print("attention %-10s %s" % (kk, ("%.2f ms" % vv) if isinstance(vv, float) else vv))


def main():
    rung = get("reference")
    model = TinyLM(rung.model).to(DEV)
    x = torch.randint(0, rung.model.vocab, (8, SEQ), device=DEV)
    ld = loader(Shards("data/shards_full"), "memmap")
    lc = loader(Shards("data/shards_full", cache=True), "cached")
    step = _time(lambda: model(x))
    print("forward %.0f ms at batch 8 x %d; loader is %.1f%% (memmap) %.1f%% (cached) of it"
          % (step, SEQ, ld / step * 100, lc / step * 100))
    attention_backends(model, x)


if __name__ == "__main__":
    main()
