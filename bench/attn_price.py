"""Price a dp4a attention kernel against the SDPA it would replace (T9.5), reference shapes.

Three numbers are needed before writing a kernel:
  1. what the two GEMMs cost on the dp4a kernel that already exists (bench/attn_price.cu),
  2. what SDPA costs at the same shapes, forward and forward+backward,
  3. what the non-GEMM passes cost (int8 quantisation of q/k, the softmax exp, quantising P),
because the arithmetic is free (2.1e-05 nats in bench/mathlab.py) and the kernel is the only real cost.

Usage: python -u -m bench.attn_price [--sub _tmp/attn_price.exe]
"""

import argparse
import pathlib
import re
import statistics
import subprocess

import torch
import torch.nn.functional as F

B, H, T, HD, LAYERS = 8, 8, 512, 64, 8


def _time(fn, warm=3, reps=7):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b))
    return statistics.median(out)


def sdpa():
    q, k, v = (torch.randn(B, H, T, HD, device="cuda") for _ in range(3))
    one = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)  # noqa: E731
    fwd = _time(one) * LAYERS

    q2, k2, v2 = (t.clone().requires_grad_() for t in (q, k, v))

    def both():
        o = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True)
        o.sum().backward()
        q2.grad = k2.grad = v2.grad = None

    total = _time(both) * LAYERS
    return fwd, total


def passes():
    """Non-GEMM work a dp4a kernel still pays: int8 scales, exp, quantising the probability matrix."""
    q = torch.randn(B * H, T, HD, device="cuda")
    s = torch.randn(B * H, T, T, device="cuda")

    def quant():
        for x in (q, s):
            sc = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
            torch.round(x / sc).clamp_(-127, 127).to(torch.int8)

    def exp():
        s.exp()

    return _time(quant) * LAYERS, _time(exp) * LAYERS


def cu_price(sub):
    out = subprocess.run([sub], capture_output=True, text=True, check=False)
    nums = {}
    for line in out.stdout.splitlines():
        m = re.match(r"^(qk|pv)\s+\d+\s+\d+\s+\d+\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            nums[m.group(1)] = (float(m.group(2)), float(m.group(3)))
        if line.startswith("dense total"):
            nums["dense"] = float(line.split()[-2])
        if line.startswith("causal-adjusted"):
            nums["causal"] = float(line.split()[-2])
    assert "causal" in nums, out.stdout + out.stderr
    return nums


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="_tmp/attn_price.exe")
    args = ap.parse_args(argv)
    if not pathlib.Path(args.sub).exists():
        print("build first: nvcc -O3 -arch=native -o %s bench/attn_price.cu" % args.sub)
        return 1
    nums = cu_price(args.sub)
    fwd, total = sdpa()
    quant, exp = passes()
    print("%-34s %9.3f ms" % ("sdpa causal forward (8 layers)", fwd))
    print("%-34s %9.3f ms" % ("sdpa causal fwd+bwd", total))
    print("%-34s %9.3f ms" % ("dp4a gemms, dense", nums["dense"]))
    print("%-34s %9.3f ms" % ("dp4a gemms, causal x0.55", nums["causal"]))
    print("%-34s %9.3f ms" % ("int8 scales (q, P) 8 layers", quant))
    print("%-34s %9.3f ms" % ("softmax exp 8 layers", exp))
    price = nums["causal"] + quant + exp
    print("%-34s %9.3f ms" % ("dp4a forward price, all in", price))
    print("%-34s %9.3f x" % ("against sdpa forward", fwd / price))
    print("%-34s %9.3f x" % ("against sdpa fwd+bwd", total / price))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
