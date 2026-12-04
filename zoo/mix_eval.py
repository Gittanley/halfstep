"""Does mixing a ternary byte LM with adaptive byte counters beat the LM alone?

Both are decoders that need no side information: the counters are updated as the decoder runs, so they add
zero archive bytes. The mix is a fixed-weight geometric blend in log space (`w` is written into the program,
costing nothing), which is the cheapest honest first test of the "context mixing" axis. Grid over the weights.

    python -m zoo.mix_eval --probs _tmp/enwik8_d384_probs.npz --data data/shards_enwik8_test
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from trainer.data import Shards

ALPHA = 0.25  # Laplace strength: small, because a context that has been seen 20 times should be believed


def counters_stream(tokens: np.ndarray, n: int):
    """Yield (p1, p2) adaptive predictions for each byte, before seeing it."""
    c1 = np.zeros((256, 256), np.float32)
    c2 = np.zeros((65536, 256), np.float32)
    prev1, prev2 = 0, 0
    for i in range(n):
        p1 = c1[prev1] + ALPHA
        p1 /= p1.sum()
        ctx2 = prev2 | (prev1 << 8)
        p2 = c2[ctx2] + ALPHA
        p2 /= p2.sum()
        yield p1, p2
        sym = int(tokens[i])
        c1[prev1, sym] += 1.0
        c2[ctx2, sym] += 1.0
        prev2, prev1 = prev1, sym


def bits(p: np.ndarray, syms: np.ndarray) -> float:
    q = np.clip(p[np.arange(len(syms)), syms], 1e-9, None)
    return float(-np.log2(q).mean())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="mixing sweep: ternary LM vs adaptive counters")
    ap.add_argument("--probs", required=True)
    ap.add_argument("--data", default="data/shards_enwik8_test")
    ap.add_argument("--start", type=int, default=0, help="byte offset of the coded slice inside the shard")
    ap.add_argument("--n", type=int, default=200_000)
    args = ap.parse_args(argv)

    blob = np.load(args.probs)
    p_nn = blob["probs"].astype(np.float64)
    syms = blob["syms"]
    n = min(args.n, len(syms))
    p_nn, syms = p_nn[:n], syms[:n]
    # the counters must see the same bytes as the model: they stream from the shard's start + 1, as the
    # coded symbols are `tokens[start + j + 1]`
    tokens = Shards(args.data, cache=True).shard(0)
    stream = tokens[args.start + 1 : args.start + 1 + n].astype(np.int64)
    if not np.array_equal(stream, syms):
        raise SystemExit("probability file does not match this shard slice; regenerate with --save-probs")

    p1 = np.empty((n, 256))
    p2 = np.empty((n, 256))
    for i, (a, b) in enumerate(counters_stream(stream, n)):
        p1[i] = a
        p2[i] = b

    lp_nn = np.log(np.clip(p_nn, 1e-9, None))
    lp_1 = np.log(np.clip(p1, 1e-9, None))
    lp_2 = np.log(np.clip(p2, 1e-9, None))
    print(
        f"{n:,} bytes: NN alone {bits(p_nn, syms):.4f}, order-1 {bits(p1, syms):.4f}, "
        f"order-2 {bits(p2, syms):.4f} bits/byte"
    )

    best = (1e9, None)
    rows = []
    grid = [i / 10 for i in range(0, 11)]
    for w1 in grid:
        for w2 in grid:
            if w1 + w2 > 1.0 + 1e-9:
                continue
            w0 = 1.0 - w1 - w2
            lp = w0 * lp_nn + w1 * lp_1 + w2 * lp_2
            lp -= lp.max(axis=1, keepdims=True)
            p = np.exp(lp)
            p /= p.sum(axis=1, keepdims=True)
            b = bits(p, syms)
            rows.append((b, w1, w2))
            if b < best[0]:
                best = (b, (w1, w2))
    rows.sort()
    print("\nbest blends (bits/byte on the same slice):")
    for b, w1, w2 in rows[:6]:
        print(f"  w_nn {1 - w1 - w2:.1f}  w_o1 {w1:.1f}  w_o2 {w2:.1f}  ->  {b:.4f}")
    gain = bits(p_nn, syms) - best[0]
    print(
        f"\nmixing gain {gain:+.4f} bits/byte ({gain / bits(p_nn, syms):.1%} of the archive) "
        f"at w_o1 {best[1][0]:.1f} w_o2 {best[1][1]:.1f}; counters add 0 archive bytes"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
