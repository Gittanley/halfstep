"""The device-resident integer MLP step, against torch fp32 on identical shapes.

This is the measurement the handle prototype could not make: whether the 4.13 T-MAC/s in the GEMM
kernels is reachable once a whole step stays on the device.

Run: python -m bench.mlp_device
"""
import time

import numpy as np
import torch

from trainer.devmlp import DeviceMLP

VOCAB, D, HIDDEN, TOKENS = 8192, 512, 2, 512

# forward 2 * (T*D*D) + T*V*D, and the same again for dX and for dW
MACS = 3 * (HIDDEN * TOKENS * D * D + TOKENS * VOCAB * D)


def bench(f, n=10, warm=2):
    """Wall time per call, with the device drained on both ends. Without the trailing synchronise
    the last call's kernels are still queued and the rate comes out above the hardware's peak."""
    for _ in range(warm):
        f()
    _sync()
    start = time.perf_counter()
    for _ in range(n):
        f()
    _sync()
    return (time.perf_counter() - start) / n * 1e3


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_device(wgrad="float"):
    """wgrad="float" is the adopted split (dgrad integer, wgrad on the float pipe). "int" is the
    variant measured 1.44-3.11 loss worse and kept only as a speed reference."""
    model = DeviceMLP(vocab=VOCAB, d=D, hidden=HIDDEN, tokens=TOKENS, seed=0, wgrad=wgrad)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(TOKENS, D)).astype(np.float32)
    y = rng.integers(0, VOCAB, TOKENS)
    model.step(x, y, lr=1e-3, step=1)
    t = bench(lambda: model.step(x, y, lr=1e-3, step=2))
    model.close()
    return t


def run_torch():
    dev = "cuda"
    layers = [torch.nn.Linear(D, D).to(dev) for _ in range(HIDDEN)]
    head = torch.nn.Linear(D, VOCAB).to(dev)
    params = [p for layer in layers for p in layer.parameters()] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    x = torch.randn(TOKENS, D, device=dev)
    y = torch.randint(0, VOCAB, (TOKENS,), device=dev)

    def step():
        h = x
        for layer in layers:
            h = torch.relu(layer(h))
        loss = torch.nn.functional.cross_entropy(head(h), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    step()
    torch.cuda.synchronize()
    # fp32 reference on one big GEMM, so the training rate is interpretable against peak
    a = torch.randn(TOKENS, D, device=dev)
    b = torch.randn(D, VOCAB, device=dev)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        torch.mm(a, b)
    torch.cuda.synchronize()
    gemm_ms = (time.perf_counter() - start) / 20 * 1e3
    print("    torch fp32 single GEMM %dx%dx%d: %.3f ms -> %.3f T-MAC/s"
          % (TOKENS, VOCAB, D, gemm_ms, TOKENS * VOCAB * D / (gemm_ms * 1e-3) / 1e12))
    t = bench(step, n=20)
    return t


def main():
    print("integer device MLP vs torch fp32, %d tokens, d=%d, %d hidden, vocab %d"
          % (TOKENS, D, HIDDEN, VOCAB))
    print("forward+dX+dW MACs per step: %.2f G" % (MACS / 1e9))
    t_int = run_device("int")
    t_float = run_device("float")
    t_torch = run_torch()
    for name, t in (("integer wgrad (rejected on quality)", t_int),
                    ("float wgrad   (adopted split)", t_float),
                    ("torch fp32", t_torch)):
        print("  %-34s %6.2f ms -> %6.0f tok/s  %.3f T-MAC/s"
              % (name, t, TOKENS / (t * 1e-3), MACS / (t * 1e-3) / 1e12))
    print("  adopted design is %.2fx faster than torch; the integer-wgrad variant would be %.2fx"
          % (t_torch / t_float, t_torch / t_int))


if __name__ == "__main__":
    main()
