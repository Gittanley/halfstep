"""Measured step walls, one source of truth for every throughput number this repo quotes.

Torch-free on purpose: `tools/sched.py` prices a queue entry on every `add`, and importing
`trainer.configs` costs 3.2 s of `import torch` per call.

The trap this module exists for: **tok/s is not comparable across rungs.** `micro` moves 4,096 tokens per
step through a 5.3M model and `reference` moves the same 4,096 through a 29.6M one, so micro reads 4.4x the
tok/s while doing less work per second in the only currency that transfers -- MACs. Quote the MAC rate
(T-MAC/s) or nats per hour; quote tok/s only with its rung attached.

    python -m bench.walls          # table + VERDICT
"""

from __future__ import annotations

# params / tokens per step from `trainer.configs` (d 512, 8 layers, 8 heads, ffn 2048, tied, vocab 8192 at
# the reference rung); ms from the log named in `src`.
RUNGS: dict[str, dict] = {
    "tiny": {
        "params": 1_459_456,
        "batch": 4,
        "ctx": 128,
        "ms": 31.0,
        "src": "docs/MEASURED.md 2026-11-19 rung table (launch-bound)",
    },
    "micro": {
        "params": 5_313_024,
        "batch": 16,
        "ctx": 256,
        "ms": 104.0,
        "src": "queue id 51: 30,000 steps in 3,120 s, batch 16 x ctx 256, --qat acts",
    },
    "small": {
        "params": 13_969_152,
        "batch": 12,
        "ctx": 512,
        "ms": 334.0,
        "src": "bench.method_screen AdamW arm, batch 12 x ctx 512, wt2 (371 ms on the fp32 a_ts_small arm)",
    },
    "reference": {
        "params": 29_639_680,
        "batch": 8,
        "ctx": 512,
        "ms": 459.0,
        "src": "logs/train_resume.log: 4,545 steps in 2,085.9 s = 459 ms, 8,925 tok/s (the hero run)",
    },
}

STEP_MS = {name: rung["ms"] for name, rung in RUNGS.items()}


def tok_per_step(rung: str) -> int:
    """Tokens the rung's own step carries: batch x ctx."""
    r = RUNGS[rung]
    return int(r["batch"] * r["ctx"])


def tok_per_s(rung: str) -> float:
    """Measured throughput. Only comparable to itself: see the module docstring."""
    return tok_per_step(rung) / (RUNGS[rung]["ms"] / 1e3)


def macs_per_step(rung: str) -> float:
    """3 MAC per parameter per token for one forward+backward step."""
    return 3.0 * RUNGS[rung]["params"] * tok_per_step(rung)


def tmac_s(rung: str) -> float:
    """T-MAC/s -- the rate that does transfer between rungs and models."""
    return macs_per_step(rung) / (RUNGS[rung]["ms"] / 1e3) / 1e12


def main() -> int:
    print("%-10s %12s %6s %10s %10s %9s %10s" % ("rung", "params", "tok/st", "ms/step", "tok/s", "T-MAC/s", "src"))
    for name in RUNGS:
        print(
            "%-10s %12s %6d %10.1f %10.0f %9.3f  %s"
            % (
                name,
                f"{RUNGS[name]['params']:,}",
                tok_per_step(name),
                RUNGS[name]["ms"],
                tok_per_s(name),
                tmac_s(name),
                RUNGS[name]["src"],
            )
        )
    # A rate that transfers must order the compute-bound rungs: the reference step is the most MAC-dense.
    ok = tmac_s("micro") < tmac_s("small") < tmac_s("reference") <= 0.94
    print(
        "\nVERDICT %s: T-MAC/s orders micro < small < reference and never exceeds the card's 0.94 fp32 SIMT"
        " peak; tok/s spans %.1fx across rungs, so it is not a cross-rung metric"
        % ("PASS" if ok else "FAIL", tok_per_s("micro") / tok_per_s("reference"))
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
