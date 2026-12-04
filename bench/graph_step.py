"""Prototype: capture one integer training step as a CUDA graph and replay it.

The profile measures sum self CPU 197.4 ms against a 206 ms step on this path (MEASURED, "two walls"),
so the host is the wall: 1,095 launches plus Python between them. A graph turns that sequence into one
launch. What must hold, checked in this order:

1. capture succeeds on the ctypes/dp4a path (nothing inside the region may sync with the host),
2. replay reproduces the eager iterate: weights within a stated tolerance after N steps,
3. replay is faster, and by how much (law 1.29 prices the difference in nats).

Limitations kept on purpose so the number stays honest: the LR is frozen at the captured value (a graph
replays fixed host scalars), the batch is written into static device buffers between replays, and the
returned loss is read outside the graph with a separate forward when a caller needs it.

    python -m bench.graph_step --dry
    python -m bench.graph_step --device cuda
"""

from __future__ import annotations

import argparse
import dataclasses
import time

import numpy as np
import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.loop import lr_at, make_optimizer
from trainer.model import TinyLM
from trainer.qat import apply_qat

BATCH = 8
CTX = 512
N_STEPS = 20


INT = True


def build(dev, seed=0):
    torch.manual_seed(seed)
    rung = get("reference")
    mcfg = dataclasses.replace(rung.model, int_gemm=INT, int_dw=INT, int_head=INT)
    tcfg = dataclasses.replace(
        rung.train, opt="rule_grad", batch_size=BATCH, seq_len=CTX, total_steps=N_STEPS, device=str(dev)
    )
    model = TinyLM(mcfg).to(dev)
    apply_qat(model, "token", boundary=(0.5, 0.05))
    opt = make_optimizer(model, tcfg)
    for g in opt.param_groups:
        g["lr"] = lr_at(0, tcfg)
    return model, opt, tcfg


def step(model, opt, x, y):
    """The trainer's step without the host scalar: `loss.item()` is what breaks a capture."""
    opt.zero_grad(set_to_none=True)
    loss = model.loss(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss


def snap(model):
    return {k: v.detach().clone() for k, v in model.named_parameters()}


def maxdiff(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def batches(n=N_STEPS, shard_dir="data/shards_full", seed=0):
    sh = Shards(shard_dir)
    gen = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x, y = sh.batch(BATCH, CTX, gen)
        out.append((torch.from_numpy(x.astype("int64")), torch.from_numpy(y.astype("int64"))))
    return out


def eager_curve(dev, data, n=N_STEPS):
    if n > len(data):
        raise SystemExit("asked for %d steps from %d batches" % (n, len(data)))
    model, opt, _ = build(dev)
    losses = [float(step(model, opt, data[i][0].to(dev), data[i][1].to(dev)).detach()) for i in range(n)]
    return losses, snap(model)


def main(dev):
    data = batches(N_STEPS)
    losses, ref = eager_curve(dev, data)

    model, opt, _ = build(dev)
    xd = torch.empty_like(data[0][0], device=dev)
    yd = torch.empty_like(data[0][1], device=dev)
    # a capture runs on whatever the buffers hold, and uninitialised ids assert in embedding
    xd.copy_(data[0][0])
    yd.copy_(data[0][1])
    for _ in range(3):  # warmup outside capture: allocator pool + dp4a init
        step(model, opt, xd, yd)
    g = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(g):
            step(model, opt, xd, yd)
    except Exception as exc:  # a failed capture must name its cause, never pass
        print("CAPTURE FAILED: %s: %s" % (type(exc).__name__, str(exc).splitlines()[0][:200]))
        return 2

    # replay from a fresh state so it can be compared with the eager curve step for step
    model2, opt2, _ = build(dev)
    xd2 = torch.empty_like(data[0][0], device=dev)
    yd2 = torch.empty_like(data[0][1], device=dev)
    xd2.copy_(data[0][0])
    yd2.copy_(data[0][1])
    for _ in range(3):
        step(model2, opt2, xd2, yd2)
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        step(model2, opt2, xd2, yd2)
    for i in range(N_STEPS):
        xd2.copy_(data[i % len(data)][0])
        yd2.copy_(data[i % len(data)][1])
        g2.replay()
    d = maxdiff(ref, snap(model2))
    print("capture ok; eager loss %.6f -> %.6f" % (losses[0], losses[-1]))
    print("weights after %d steps: max|eager - graph| %.3e" % (N_STEPS, d))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(50):
        xd2.copy_(data[i % len(data)][0])
        yd2.copy_(data[i % len(data)][1])
        g2.replay()
    torch.cuda.synchronize()
    t_graph = 1e3 * (time.perf_counter() - t0) / 50
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(10):
        step(model, opt, data[i % len(data)][0].to(dev), data[i % len(data)][1].to(dev))
    torch.cuda.synchronize()
    t_eager = 1e3 * (time.perf_counter() - t0) / 10
    print("eager %.1f ms/step, graph %.1f ms/step, ratio %.3f" % (t_eager, t_graph, t_graph / t_eager))
    print("law 1.29 at b=0.572: %.3f nats if the ratio holds for a whole run" % (0.572 * -np.log(t_graph / t_eager)))
    # measured after the timing, because a scheduled optimiser makes a parity FAIL structural rather
    # than a defect and the speed number is still the point of the run
    print("parity %s (threshold 1e-5)" % ("PASS" if d < 1e-5 else "FAIL"))
    return 0 if d < 1e-5 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="capture the dense step instead of the int one")
    a = ap.parse_args()
    INT = not a.fp32
    if a.dry:
        print("plan: reference rung, int gemm+dw+head, qat token, boundary (0.5, 0.05), %d steps" % N_STEPS)
        raise SystemExit(0)
    raise SystemExit(main(a.device))
