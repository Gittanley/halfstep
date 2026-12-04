"""Render a .mid to a .wav so a composition can be heard without a synthesizer installed.

A small additive piano-ish voice: harmonics with a decaying envelope, one voice per pitch, mixed and
normalised. Not a GM instrument, just enough to hear the notes and the harmony.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.midi_corpus import parse

SR = 44100


def freq(note: int) -> float:
    return 440.0 * 2.0 ** ((note - 69) / 12.0)


def voice(n: int, f: float, amp: float) -> np.ndarray:
    t = np.arange(n) / SR
    out = np.zeros(n)
    for k, w in ((1, 1.0), (2, 0.32), (3, 0.14), (4, 0.06)):
        out += w * np.sin(2 * np.pi * f * k * t)
    # percussive decay plus a short attack so notes do not click
    env = np.exp(-t / 0.55)
    attack = min(n, int(0.006 * SR))
    if attack:
        env[:attack] *= np.linspace(0.0, 1.0, attack)
    return out * env * amp


def render(path: Path, out: Path, bpm: float = 100.0, hold: float = 0.36) -> int:
    """`parse` yields (tick, note, velocity, duration_ticks, channel); duration caps `hold`."""
    data = parse(path)
    div = data["division"] or 480
    spq = 60.0 / bpm
    end = max((n[0] for n in data["notes"]), default=0) / div * spq + 1.5
    buf = np.zeros(int(end * SR) + 1)
    peak_vel = max((n[2] for n in data["notes"]), default=100)
    for tick, pitch, vel, dur, _chan in data["notes"]:
        start = int(tick / div * spq * SR)
        longest = max(hold, min(2.0, dur / div * spq)) if dur > 0 else hold
        n = int(longest * SR)
        if start >= len(buf):
            continue
        seg = voice(min(n, len(buf) - start), freq(pitch), 0.45 * vel / max(1, peak_vel))
        buf[start : start + len(seg)] += seg
    peak = float(np.abs(buf).max()) or 1.0
    pcm = (np.clip(buf / peak * 0.85, -1.0, 1.0) * 32767).astype(np.int16)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return len(data["notes"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="render a .mid to .wav")
    ap.add_argument("mid")
    ap.add_argument("--out", default="")
    ap.add_argument("--bpm", type=float, default=100.0)
    args = ap.parse_args(argv)
    src = Path(args.mid)
    dst = Path(args.out) if args.out else src.with_suffix(".wav")
    n = render(src, dst, args.bpm)
    print(f"{src} -> {dst}  {n} notes, {dst.stat().st_size / 1024:.0f} KiB, {dst.stat().st_size / SR / 2:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
