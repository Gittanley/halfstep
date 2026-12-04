"""Do PAQ-class contexts (word, sparse) beat the ternary byte LM where order-1/2 could not?

`zoo/mix_eval.py` measured +0.0086 bits/byte for order-1 and order-2 counters: a trained NN subsumes
short contexts. PAQ's edge on text does not come from those, it comes from contexts a token-only model
cannot afford to memorise: the word being typed and bytes two and four back. Both are decoders that
update as they decode, so they add zero archive bytes; only a fixed weight set is written into the
program. Coordinate descent over the weights, log-space geometric blend.

    python -m zoo.mix_extra --probs _tmp/enwik8_30k_probs.npz
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from trainer.data import Shards

ALPHA = 0.25  # Laplace strength, same as mix_eval
LETTERS = frozenset(range(ord("a"), ord("z") + 1)) | frozenset(range(ord("A"), ord("Z") + 1))


def order2_stream(tokens: np.ndarray, n: int):
    c = np.zeros((65536, 256), np.float32)
    p1, p2 = 0, 0
    for i in range(n):
        ctx = (p2 << 8) | p1
        row = c[ctx] + ALPHA
        yield row / row.sum()
        sym = int(tokens[i])
        c[ctx, sym] += 1.0
        p2, p1 = p1, sym


def word_stream(tokens: np.ndarray, n: int):
    """Context is (the word typed so far, the previous word), so the model completes words it has seen.

    That is the context a WordPiece vocabulary gets for free and a byte LM has to spend layers on.
    """
    counts: dict[tuple[int, int], np.ndarray] = {}
    word: list[int] = []
    prev_word = 0
    for i in range(n):
        key = (hash(bytes(word)) & 0xFFFF, prev_word)
        row = counts.get(key)
        if row is None:
            row = np.full(256, ALPHA, np.float32)
            counts[key] = row
        yield row / row.sum()
        sym = int(tokens[i])
        row[sym] += 1.0
        if sym in LETTERS or sym == ord("'"):
            word.append(sym)
        elif word:
            prev_word = hash(bytes(word)) & 0xFFFF
            word = []


def sparse_stream(tokens: np.ndarray, n: int, d1: int = 2, d2: int = 4):
    """Bytes d1 and d2 back, skipping the two in between: the classic PAQ 'sparse' model."""
    c = np.zeros((65536, 256), np.float32)
    for i in range(n):
        a = int(tokens[i - d1]) if i >= d1 else 0
        b = int(tokens[i - d2]) if i >= d2 else 0
        ctx = (a << 8) | b
        row = c[ctx] + ALPHA
        yield row / row.sum()
        c[ctx, int(tokens[i])] += 1.0


def bits(p: np.ndarray, syms: np.ndarray) -> float:
    q = np.clip(p[np.arange(len(syms)), syms], 1e-9, None)
    return float(-np.log2(q).mean())


def logprobs(stream, n: int) -> np.ndarray:
    out = np.empty((n, 256), np.float32)
    for i, p in enumerate(stream):
        out[i] = np.log(np.clip(p, 1e-9, None))
    return out


def blend(lps: list[np.ndarray], w: np.ndarray, syms: np.ndarray) -> float:
    lp = np.zeros_like(lps[0])
    for wi, lpi in zip(w, lps, strict=True):
        lp += wi * lpi
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    p /= p.sum(axis=1, keepdims=True)
    return bits(p, syms)


def descend(lps: list[np.ndarray], syms: np.ndarray, steps: int = 6, grid=(0.0, 0.02, 0.05, 0.1, 0.2, 0.35)):
    """Coordinate descent on the weights, renormalised each move: the lean version of a mixer."""
    w = np.zeros(len(lps))
    w[0] = 1.0
    best = blend(lps, w, syms)
    for _ in range(steps):
        improved = False
        for j in range(1, len(lps)):
            for g in grid:
                cand = w.copy()
                cand[j] = g
                cand[0] = max(0.0, 1.0 - g)
                if cand.sum() <= 0:
                    continue
                cand /= cand.sum()
                b = blend(lps, cand, syms)
                if b < best - 1e-6:
                    best, w, improved = b, cand, True
        if not improved:
            break
    return best, w


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="PAQ-class contexts against the ternary byte LM")
    ap.add_argument("--probs", required=True)
    ap.add_argument("--data", default="data/shards_enwik8_test")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=200_000)
    args = ap.parse_args(argv)

    blob = np.load(args.probs)
    p_nn = blob["probs"].astype(np.float64)
    syms = blob["syms"]
    n = min(args.n, len(syms))
    p_nn, syms = p_nn[:n], syms[:n]
    tokens = Shards(args.data, cache=True).shard(0)
    stream = tokens[args.start + 1 : args.start + 1 + n].astype(np.int64)
    if not np.array_equal(stream, syms):
        raise SystemExit("probability file does not match this shard slice; regenerate with --save-probs")

    lp_nn = np.log(np.clip(p_nn, 1e-9, None)).astype(np.float32)
    lps = [
        lp_nn,
        logprobs(order2_stream(stream, n), n),
        logprobs(word_stream(stream, n), n),
        logprobs(sparse_stream(stream, n), n),
    ]
    names = ["NN", "order2", "word", "sparse"]
    for name, lp in zip(names, lps, strict=True):
        p = np.exp(lp)
        p /= p.sum(axis=1, keepdims=True)
        print(f"  {name:7s} alone {bits(p, syms):.4f} bits/byte")
    best, w = descend(lps, syms)
    print("  weights " + "  ".join(f"{nm} {wi:.2f}" for nm, wi in zip(names, w, strict=True)))
    base = bits(p_nn, syms)
    gain = base - best
    print(f"\nblend {best:.4f} bits/byte, gain {gain:+.4f} ({gain / base:.1%}); contexts add 0 archive bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
