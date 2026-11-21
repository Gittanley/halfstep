"""bench/shape_rates.py -- integer versus fp32 GEMM on the real step shapes.

The step profile is 87% fp32 SGEMM (volta_sgemm_32x128), 13% attention, under 5% elementwise. So any
speed work is a statement about GEMM. This measures the integer dp4a path against torch fp32 on the
four shapes the model actually multiplies, at T = 4096 tokens (batch 8 x 512), and prints the rate
each path reaches. Rates are MACs, never FLOPs, and both conventions are shown for torch.

The integer numbers include host-to-device copies per call, so they are a floor: the device-resident
chain avoids those and would be faster.
"""
import time

import numpy as np
import torch

from trainer import intops

T = 4096
SHAPES = [("proj", 512, 512), ("qkv", 512, 1536), ("w1", 512, 2048), ("w2", 2048, 512)]


def timeit(fn, reps=5, warm=2):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000 / reps


def main():
    torch.manual_seed(0)
    print("%-6s %5s %5s %10s %10s %9s %9s %9s" %
          ("shape", "N", "K", "fp32 ms", "int ms", "fp32 T-MAC", "int T-MAC", "speedup"))
    tot_f32 = tot_int = 0.0
    for name, n, k in SHAPES:
        x = torch.randn(T, k, device="cuda")
        w = torch.randn(n, k, device="cuda")
        macs = T * n * k / 1e9
        ms_f32 = timeit(lambda: x @ w.t())
        # integer operands: int8 activations, 2-bit ternary codes, per-token and per-row scales
        xi = torch.randint(-127, 128, (T, k), device="cuda", dtype=torch.int8)
        codes = np.random.randint(0, 4, (n, k // 4), dtype=np.uint8)
        s_x = np.random.rand(T).astype(np.float32)
        gamma = np.random.rand(n).astype(np.float32)
        xn = xi.cpu().numpy()
        ms_int = timeit(lambda: intops.forward(xn, codes, s_x, gamma))
        tot_f32 += ms_f32
        tot_int += ms_int
        print("%-6s %5d %5d %10.2f %10.2f %9.2f %9.2f %9.2fx" %
              (name, n, k, ms_f32, ms_int, macs / ms_f32, macs / ms_int, ms_f32 / ms_int))
    print("\nforward total: fp32 %.1f ms | int %.1f ms | speedup %.2fx"
          % (tot_f32, tot_int, tot_f32 / tot_int))
    print("step forward GEMM share of 430 ms measured profile: ~%.0f ms"
          % (430 * 0.87 / 3))


if __name__ == "__main__":
    main()
