"""End-to-end cost of the integer linear as an autograd op, at the step's real shapes.

The kernel-only rates live in bench/fwd_shape.cu and bench/dx_shape.cu. This measures the same
work through torch autograd, so it includes packing the ternary codes each call, quantising the
activations, and the fp32 dW matmul that the adopted split keeps in torch.
"""
import statistics
import time

import torch

from trainer.inttorch import int_linear

SHAPES = [("proj", 512, 512), ("qkv", 512, 1536), ("w1", 2048, 512), ("w2", 512, 2048)]
T = 4096


def time_ms(fn, reps=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - s) * 1000)
    return statistics.median(ts)


def run(shape_fn, N, K):
    x = torch.randn(T, K, device="cuda", requires_grad=True)
    w = torch.randn(N, K, device="cuda", requires_grad=True)

    def step():
        y = shape_fn(x, w)
        w.grad = None
        torch.autograd.grad(y.sum(), (x, w))

    return time_ms(step)


def main():
    print("%-6s %6s %6s %9s %9s %7s" % ("shape", "N", "K", "torch ms", "int ms", "ratio"))
    tot_t = tot_i = 0.0
    for name, N, K in SHAPES:
        mt = run(lambda a, b: a @ b.t(), N, K)
        mi = run(int_linear, N, K)
        tot_t += mt
        tot_i += mi
        print("%-6s %6d %6d %9.3f %9.3f %6.2fx" % (name, N, K, mt, mi, mt / mi))
    print("%-6s %6s %6s %9.3f %9.3f %6.2fx" % ("layer", "", "", tot_t, tot_i, tot_t / tot_i))
    print("\nper step (8 layers + head), GEMM only: torch %.1f ms, integer-split %.1f ms"
          % (tot_t * 8, tot_i * 8))


if __name__ == "__main__":
    main()
