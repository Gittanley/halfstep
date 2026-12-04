"""Turn the 9 mm WAVs into the repo's own shard format, so the audio model runs on the trainer we already measured.

A gunshot is a token stream if the samples are mu-law quantised, and the existing ternary LM reads token
streams. That is the whole trick: no new training code, no new artifact format, and the bits/event currency
carries over (8 bits/sample mu-law, order-16 linear predictor 7.33 bits/sample to beat).

    python -m zoo.gun_shards --dir _tmp/gun --class glock_17_9mm_caliber --out data/shards_gun9mm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

RATE = 8000
WINDOW_S = 1.5  # one shot plus its tail: the measured 20 dB fall is 1-2 ms, the audible tail 0.5-2.5 s


def mu_law_tokens(x: np.ndarray, bits: int = 8, mu: float = 255.0) -> np.ndarray:
    y = np.sign(x) * np.log1p(mu * np.abs(np.clip(x, -1.0, 1.0))) / np.log1p(mu)
    half = 2 ** (bits - 1) - 1
    return (np.round(y * half) + half).astype(np.uint16)  # 0..2*half -> unsigned codes


def load_window(path: Path) -> np.ndarray:
    """Resample to 8 kHz by block averaging, normalise, and cut one window around the loudest sample."""
    sr, x = wavfile.read(str(path))
    x = np.asarray(x, np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != RATE:
        k = max(1, round(sr / RATE))
        x = x[: len(x) // k * k].reshape(-1, k).mean(axis=1)
    x = x / max(1e-9, float(np.abs(x).max()))
    peak = int(np.argmax(np.abs(x)))
    start = max(0, peak - int(0.02 * RATE))
    win = x[start : start + int(WINDOW_S * RATE)]
    if win.size < int(WINDOW_S * RATE):  # pad the end with silence, never wrap
        win = np.pad(win, (0, int(WINDOW_S * RATE) - win.size))
    return win.astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="mu-law tokenise gunshots into the repo shard format")
    ap.add_argument("--dir", default="_tmp/gun")
    ap.add_argument("--class", dest="klass", default="glock_17_9mm_caliber")
    ap.add_argument("--out", default="data/shards_gun9mm")
    ap.add_argument("--val-frac", type=float, default=0.05, help="files held out, split by file not by window")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)

    files = sorted(Path(args.dir).rglob(f"{args.klass}/*.wav"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"no wav files under {args.dir}/{args.klass}")
        return 2
    toks, bad = [], 0
    for f in files:
        try:
            toks.append(mu_law_tokens(load_window(f)))
        except (ValueError, OSError) as exc:
            bad += 1
            if bad <= 3:
                print(f"unreadable {f.name}: {exc}")
    if not toks:
        print("nothing parsed")
        return 1
    n_val = max(1, round(len(toks) * args.val_frac))
    val, train = toks[:n_val], toks[n_val:]
    for name, part in (("", train), ("_valid", val)):
        out = Path(f"{args.out}{name}")
        out.mkdir(parents=True, exist_ok=True)
        arr = np.concatenate(part)
        arr.astype(np.uint16).tofile(out / "shard-000000.bin")
        manifest = {
            "source": f"data/raw/gun/{args.klass}",
            "source_bytes": int(len(part) * WINDOW_S * RATE),
            "tokens": int(arr.size),
            "tokens_per_byte": 1.0,
            "vocab": 256,
            "note": "mu-law 8-bit samples at 8 kHz, one shot window per file, earlier version of this "
            "manifest field is a sample count not a byte count",
            "dtype": "uint16",
            "tokens_per_shard": int(arr.size),
            "shards": [{"file": "shard-000000.bin", "tokens": int(arr.size)}],
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"{out}: {arr.size:,} tokens from {len(part)} files ({arr.size / max(1, len(part)):.0f} tokens/file)")
    print(f"unreadable files {bad}; vocab 256; beating 7.33 bits/sample order-16 LPC")
    return 0


if __name__ == "__main__":
    sys.exit(main())
