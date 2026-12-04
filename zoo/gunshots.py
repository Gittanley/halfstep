"""What is actually in the gunshot corpus: onsets, decays, spectra, and the bits/sample a predictor must beat.

Before any model, the corpus has to be described in its own units, because a generator is only judged against
a baseline and the baseline here is the price of the samples themselves. Two numbers come out of this file:

  * an 8-bit mu-law sample stream is the target (that is 1 byte/sample at 8 kHz = 64 kbit/s for the raw file);
  * a linear predictor of order N leaves a residual variance whose log2 is the bits/sample to beat.

    python -m zoo.gunshots --dir _tmp/gun --per-class 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

CLASSES = ("glock_17_9mm_caliber", "remington_870_12_gauge", "ruger_ar_556_dot223_caliber", "38s&ws_dot38_caliber")


def load(path: Path, rate: int = 8000) -> np.ndarray:
    sr, x = wavfile.read(str(path))
    x = np.asarray(x, np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != rate:  # decimate by averaging blocks: a 5 s file at 44.1 kHz is 220k samples, and 8 kHz is plenty
        k = max(1, round(sr / rate))
        n = len(x) // k * k
        x = x[:n].reshape(-1, k).mean(axis=1)
    return x / max(1e-9, np.abs(x).max())


def mu_law(x: np.ndarray, bits: int = 8, mu: float = 255.0) -> np.ndarray:
    y = np.sign(x) * np.log1p(mu * np.abs(np.clip(x, -1, 1))) / np.log1p(mu)
    half = 2 ** (bits - 1) - 1
    return np.round(y * half).astype(np.int16)


def describe(x: np.ndarray, rate: int) -> dict:
    env = np.abs(x)
    peak = int(np.argmax(env))
    thr = 0.05 * env[peak]
    above = np.flatnonzero(env > thr)
    life = (above[-1] - above[0]) / rate if len(above) else 0.0
    # decay time: the 1/e point of the energy envelope after the peak, fitted on the envelope in dB
    # time to fall 20 dB from the peak. A fit on the first millisecond reads 0 because an impulse drops
    # faster than any window it is fitted in, so measure the crossing instead and let the reader see it.
    tail = 20 * np.log10(np.maximum(env[peak : peak + int(1.0 * rate)], 1e-6))
    guard = int(0.001 * rate)  # skip the first millisecond: the front of an N-wave is not a decay
    below = np.flatnonzero(tail[guard:] < tail[0] - 20.0)
    t20 = (guard + below[0]) / rate if len(below) else tail.size / rate
    win = np.hanning(min(1024, len(x)))
    spec = np.abs(np.fft.rfft(x[peak : peak + win.size] * win))
    freq = np.fft.rfftfreq(win.size, 1 / rate)
    centroid = float((spec * freq).sum() / max(1e-9, spec.sum()))
    return {
        "onset_s": peak / rate,
        "life_s": life,
        "t20_s": t20,
        "centroid_hz": centroid,
        "peak_dbfs": float(20 * np.log10(max(1e-9, env[peak]))),
        "samples": x.size,
    }


def lpc_bits(x: np.ndarray, order: int = 16) -> float:
    """Residual variance of an order-N linear predictor, in bits/sample of the 8-bit mu-law target."""
    # silence dominates an untrimmed 5 s file and would make every predictor look great, so predict only the
    # loud half: the shot and its tail are the part a generator has to reproduce.
    env = np.abs(x)
    thr = 0.02 * env.max()
    loud = np.flatnonzero(env > thr)
    seg = x[loud[0] : loud[-1]] if len(loud) else x
    seg = seg[: 4 * 8000]
    q = mu_law(seg).astype(np.float64) / 127.0
    if len(q) <= order + 1:
        return float("nan")
    # autocorrelation method: solve the normal equations on the windowed signal
    from scipy.linalg import solve_toeplitz  # noqa: PLC0415 -- one call, keeps the import local to the fit

    r = np.correlate(q, q, mode="full")[len(q) - 1 : len(q) + order]
    a = solve_toeplitz(r[:order], r[1 : order + 1])
    coef = np.concatenate(([1.0], -a))
    resid = np.convolve(q, coef, mode="valid")
    # bits/sample for the residual against the 8-bit mu-law target: 8 - 0.5 log2(var_signal / var_residual)
    gain = 0.5 * np.log2(max(q.var(), 1e-12) / max(resid.var(), 1e-12))
    return float(min(8.0, max(0.0, 8.0 - gain)))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="describe a gunshot corpus and price its baseline")
    ap.add_argument("--dir", default="_tmp/gun")
    ap.add_argument("--per-class", type=int, default=40)
    ap.add_argument("--order", type=int, default=16)
    args = ap.parse_args(argv)

    root = Path(args.dir)
    if not root.is_dir():
        print(f"not a directory: {root}")
        return 2
    rows, bits, entropy = [], [], []
    for name in CLASSES:
        files = sorted(root.rglob(f"{name}/*.wav"))[: args.per_class]
        if not files:
            print(f"{name}: no files")
            continue
        ds, bs = [], []
        for f in files:
            try:
                x = load(f)
            except (ValueError, OSError):
                continue
            if x.size < 2048:
                continue
            ds.append(describe(x, 8000))
            bs.append(lpc_bits(x, args.order))
            q = mu_law(x[: 8000 * 4])
            counts = np.bincount(q - q.min(), minlength=int(q.max() - q.min() + 1))
            p = counts / counts.sum()
            entropy.append(float(-(p[p > 0] * np.log2(p[p > 0])).sum()))
        for key in ("t20_s", "centroid_hz", "life_s"):
            vals = np.array([d[key] for d in ds])
            rows.append((name, key, float(np.median(vals))))
        bits.append(np.nanmedian(bs))
        print(
            f"{name:30s} n={len(ds):3d}  t20 {np.median([d['t20_s'] for d in ds]):.3f}s  "
            f"centroid {np.median([d['centroid_hz'] for d in ds]):7.0f} Hz  "
            f"life {np.median([d['life_s'] for d in ds]):.2f}s  "
            f"lpc{args.order} {np.nanmedian(bs):.2f} bits/sample"
        )
    if not bits:
        print("no files parsed")
        return 1
    print(
        f"\nbaseline to beat: order-{args.order} linear predictor at {np.nanmedian(bits):.2f} bits/sample "
        f"(8-bit mu-law target)"
    )
    print(f"mu-law 8-bit stream: 8.00 bits/sample; measured sample entropy of 4 s {np.median(entropy):.2f} bits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
