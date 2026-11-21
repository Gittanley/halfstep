"""Task H2: what the handle API actually bought, measured step by step.

Baseline (per-call DLL entry points): 178 ms per step, 2,555 tok/s, with 11.65 ms per forward GEMM
against 0.065 ms of compute.

Run: python -m bench.step_v2
"""
import time

import numpy as np

from trainer.intdev import DeviceLayer
from trainer.intmlp import AdamW, Param

VOCAB, D, BATCH, SEQ = 8192, 64, 8, 64


def bench(f, n=10):
    f()
    start = time.perf_counter()
    for _ in range(n):
        f()
    return (time.perf_counter() - start) / n * 1e3


def main():
    rng = np.random.default_rng(0)
    M = BATCH * SEQ
    hidden = [DeviceLayer(D, D, M) for _ in range(2)]
    out = DeviceLayer(VOCAB, D, M)
    for layer in hidden:
        layer.set_weights(rng.normal(0, 1 / np.sqrt(D), (D, D)).astype(np.float32))
    out.set_weights(rng.normal(0, 1 / np.sqrt(D), (VOCAB, D)).astype(np.float32))

    x = rng.normal(size=(M, D)).astype(np.float32)
    params = {"emb": Param(rng.normal(size=(VOCAB, D))),
              **{"h%d" % i: Param(layer._w.copy()) for i, layer in enumerate(hidden)},
              "out": Param(out._w.copy())}
    opt = AdamW(params, lr=1e-3)
    params["emb"].grad = np.zeros_like(params["emb"].array)
    for layer in hidden:
        layer.close()
    out.close()

    # rebuild against the real handle so the timing measures the API, not a closed handle
    hidden = [DeviceLayer(D, D, M) for _ in range(2)]
    out = DeviceLayer(VOCAB, D, M)
    for layer, name in zip(hidden, ("h0", "h1"), strict=False):
        layer.set_weights(params[name].array)
    out.set_weights(params["out"].array)

    def forward():
        h = x
        for layer in hidden:
            h = np.maximum(layer.forward(h), 0.0)     # ReLU on the view, as the prototype does
        return out.forward(h)

    logits = forward()
    dy = rng.normal(size=logits.shape).astype(np.float32)

    def backward():
        dx, _ = out.backward_f32(dy)
        for layer in reversed(hidden):
            dx, _ = layer.backward_f32(dx)

    t_fwd = bench(forward)
    t_bwd = bench(backward)
    t_opt = bench(lambda: (opt.step(), [layer.set_weights(params[k].array)
                                        for layer, k in zip(hidden, ("h0", "h1"), strict=False)],
                          out.set_weights(params["out"].array)))
    t_ce = bench(lambda: np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1))

    total = t_fwd + t_bwd + t_opt + t_ce
    print("handle API, %d tokens per step" % M)
    print("  forward (3 GEMMs)   %7.2f ms" % t_fwd)
    print("  backward (3 dX+dW)  %7.2f ms" % t_bwd)
    print("  optimiser + refresh %7.2f ms   <- numpy AdamW and weight re-upload" % t_opt)
    print("  softmax partial     %7.2f ms   <- host softmax over the 16 MB logits view" % t_ce)
    print("  step                %7.2f ms   -> %6.0f tok/s" % (total, M / (total * 1e-3)))
    print("  baseline            %7.2f ms   ->   2555 tok/s" % 178.0)
    for layer in hidden:
        layer.close()
    out.close()


if __name__ == "__main__":
    main()
