"""A8: energy per token, sampled from the card's own power counter.

The ledger has time and VRAM but no energy, and energy is the axis an edge deployment pays.
This samples `nvidia-smi power.draw` while one real training process runs, integrates it by
the trapezoid rule over the sample timestamps, and reports J/token and J/nat.

Two numbers are printed because they answer different questions: the total includes the host
and idle draw while the process runs, the subtracted one is the marginal cost of the tokens.

    python -u -m bench.energy --steps 60
"""

from __future__ import annotations

import argparse
import contextlib
import subprocess
import sys
import threading
import time

from trainer.configs import get

IDLE_S = 3.0


def _draw() -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
        text=True,
    )
    return float(out.strip().splitlines()[0])


def sample(stop: threading.Event, out: list[tuple[float, float]]) -> None:
    t0 = time.time()
    while not stop.is_set():
        with contextlib.suppress(ValueError, subprocess.CalledProcessError):
            out.append((time.time() - t0, _draw()))
        stop.wait(0.5)


def integrate(pts: list[tuple[float, float]]) -> float:
    """Joules from (seconds since launch, watts): trapezoid, which needs two samples minimum."""
    if len(pts) < 2:
        raise ValueError("fewer than two power samples")
    return sum((pts[i + 1][0] - pts[i][0]) * (pts[i + 1][1] + pts[i][1]) / 2 for i in range(len(pts) - 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=0, help="0 reads the rung's own ctx")
    ap.add_argument("--argv", default="")
    args = ap.parse_args()

    idle: list[tuple[float, float]] = []
    st = threading.Event()
    th = threading.Thread(target=sample, args=(st, idle))
    th.start()
    time.sleep(IDLE_S)
    st.set()
    th.join()
    idle_w = integrate(idle) / IDLE_S
    print(f"idle draw {idle_w:.2f} W over {len(idle)} samples")

    cmd = [
        sys.executable,
        "-u",
        "-m",
        "trainer.train",
        "--rung",
        "reference",
        "--steps",
        str(args.steps),
        "--batch",
        str(args.batch),
        "--eval-every",
        "0",
        "--save-every",
        "0",
        "--no-deterministic",
        "--shards",
        "data/shards_full",
        "--eval-shards",
        "data/shards_valid",
        *args.argv.split(),
    ]
    pts: list[tuple[float, float]] = []
    st2 = threading.Event()
    th2 = threading.Thread(target=sample, args=(st2, pts))
    th2.start()
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    wall = time.time() - t0
    st2.set()
    th2.join()
    tail = [ln for ln in proc.stdout.splitlines() if "loss" in ln and "step" in ln]
    print(tail[-1] if tail else "no step line in stdout", "| rc", proc.returncode)

    if proc.returncode != 0 or not pts:
        print((proc.stderr or "")[-2000:])
        raise SystemExit(1)
    total_j = integrate(pts)
    seq = get("reference").model.ctx if args.seq == 0 else args.seq
    tokens = args.steps * args.batch * seq
    marginal_j = max(0.0, total_j - idle_w * wall)
    print(
        f"wall {wall:.1f} s, {tokens} tokens, {len(pts)} samples, mean {total_j / wall:.1f} W\n"
        f"J/token total {total_j / tokens * 1e3:.3f} mJ | marginal {marginal_j / tokens * 1e3:.3f} mJ"
    )


if __name__ == "__main__":
    main()
