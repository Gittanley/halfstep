"""GPU joules per MAC: the ternary integer path vs torch fp32, at the same shapes and MAC count.

Run: `PYTHONPATH=. python -m bench.gpu_joules` (one GPU job, about 2 min).
Power comes from nvidia-smi's own sampler (`-lms 200`), which works on this box where CPU RAPL does not.
Two readings are printed: J/MAC at the wall (P_load / rate) and the marginal J/MAC over idle
((P_load - P_idle) / rate), because a 100 W card idles at ~26 W and that idle draw is not the work.

Price of the measurement: one GPU job, ~2 min. Power comes from nvidia-smi's own sampler (`-lms 200`),
which works on this box where CPU RAPL does not. Reported two ways: J/MAC at the wall (P_load / rate) and
the marginal J/MAC over idle ((P_load - P_idle) / rate), because a 100 W card idles at ~26 W.
"""
import contextlib
import statistics
import subprocess
import sys
import threading
import time

import torch

from trainer.inttorch import int_linear

SHAPES = [("proj", 512, 512), ("qkv", 512, 1536), ("w1", 2048, 512), ("w2", 512, 2048)]
T = 4096
MACS_PER_ITER = sum(T * N * K for _n, N, K in SHAPES)


class Power:
    def __init__(self):
        self.samples = []
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, text=True)
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in iter(self.proc.stdout.readline, ""):
            with contextlib.suppress(ValueError):
                self.samples.append((time.perf_counter(), float(line.strip())))

    def mean_between(self, t0, t1):
        v = [w for (t, w) in self.samples if t0 <= t <= t1]
        return statistics.mean(v) if v else float("nan"), len(v)

    def close(self):
        self.proc.terminate()


def arms():
    xs = [(torch.randn(T, K, device="cuda"), torch.randn(N, K, device="cuda")) for _n, N, K in SHAPES]
    return {
        "torch fp32": lambda: [x @ w.t() for x, w in xs],
        "ternary int": lambda: [int_linear(x, w) for x, w in xs],
    }, xs


def measure(label, fn, seconds=20.0) -> dict:
    with torch.no_grad():
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        n, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            fn()
            n += 1
            if n % 20 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    return {"label": label, "iters": n, "wall_s": round(wall, 3),
            "mac_per_s": MACS_PER_ITER * n / wall, "window": (t0, t0 + wall)}


def main():
    pw = Power()
    time.sleep(3.0)
    t_idle0 = time.perf_counter()
    time.sleep(4.0)
    p_idle, k_idle = pw.mean_between(t_idle0, time.perf_counter())
    print("idle: %.2f W over %d samples" % (p_idle, k_idle), flush=True)
    fns, _xs = arms()
    rows = []
    for label, fn in fns.items():
        r = measure(label, fn)
        p, k = pw.mean_between(*r["window"])
        rows.append({**r, "power_w": round(p, 2), "watts_n": k})
        print("%-12s %5d iters  %6.1f G-MAC/s  %6.2f W (%2d samples)  J/MAC %.3e  marginal %.3e"
              % (label, r["iters"], r["mac_per_s"] / 1e9, p, k, p / r["mac_per_s"],
                 (p - p_idle) / r["mac_per_s"]), flush=True)
    pw.close()
    ta = rows[0]["mac_per_s"] / rows[1]["mac_per_s"]
    ea = rows[0]["power_w"] / rows[1]["power_w"]
    print(chr(10) + "speed ratio fp32/int %.2fx, power ratio %.2fx, energy per MAC ratio %.2fx"
          % (ta, ea, (rows[0]["power_w"] / rows[0]["mac_per_s"]) / (rows[1]["power_w"] / rows[1]["mac_per_s"])))


if __name__ == "__main__":
    sys.exit(main())
