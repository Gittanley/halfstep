"""Code rewrite: is the low-rank patch's nats expressible as ternary code flips instead of patch bytes?

`bench/patch_delta.py` buys -0.0052 nats for 0.125 MiB of int8 factors applied at load time. That
correction is continuous, and the model is not: after quantisation the only free thing a code carries is
its own value. So the question this file answers is whether the direction the patch learned can be paid
in code flips - sparse, and each flip is a position and a new sign, not a float - so the same nats cost a
different, possibly smaller, number of bytes.

    W_target = gamma_r * code_rj + (A B)_rj * dscale
    new_code = clip(round(W_target / gamma_r), -1, 1)

Gate, declared before the run: the rewritten file must land within 0.0020 nats of the patched file
(1.4091 on 32 held-out batches). Inside the gate, continuous correction is redundant; outside it, the
artifact needs its float factors and code-space repair stays closed (the ninth such attempt).

shortcut: one projection, no iterative error feedback or flip search; upgrade if the projection loses
more than the gate - then the flips to try are the ones the projection misses worst.
Run: python -u -m bench.code_rewrite --src artifacts/kaggle_hero_v32_repaired.npz \\
        --out artifacts/kaggle_hero_v32_codes.npz
"""

import argparse
import time

import numpy as np

from trainer.configs import get
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM
from trainer.q158 import unpack_codes


def pack(q):
    """(rows, cols) int8 codes -> the uint8 blob `decode()` expects, four 2-bit lanes per byte."""
    lanes = (np.asarray(q, dtype=np.int8) + 1).astype(np.uint8)  # DECODE is [-1, 0, 1, 0]
    return lanes[:, 0::4] | (lanes[:, 1::4] << 2) | (lanes[:, 2::4] << 4) | (lanes[:, 3::4] << 6)


def patch_delta(z, name):
    """The stored correction, rebuilt in fp32: two int8 factors and one scale per tensor."""
    a = z[name + "|a"].astype(np.float32)
    b = z[name + "|b"].astype(np.float32)
    return (a @ b) * float(z[name + "|dscale"])


def rewrite(src, dst):
    """Copies the file, folds the patch into the signed codes, drops the factors. Returns flip stats."""
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
        tern = [n for n in z["meta_ternary"].tolist() if n + "|a" in z.files]
        stats = []
        for name in tern:
            gamma = arrays[name + "|gamma"].astype(np.float32)
            q = unpack_codes(arrays[name]).astype(np.float32)
            tgt = gamma[:, None] * q + patch_delta(z, name)
            codes = np.clip(np.rint(tgt / gamma[:, None]), -1.0, 1.0)
            flips = int((codes != q).sum())
            stats.append((name, flips, q.size))
            arrays[name] = pack(codes)
            for suffix in ("|a", "|b", "|dscale"):
                arrays.pop(name + suffix, None)
    np.savez_compressed(dst, **arrays)
    return stats


def score(path, batches, dev="cpu"):
    model = TinyLM(read_cfg(path) or get("reference").model)
    load_compressed(path, model)
    t0 = time.perf_counter()
    loss = eval_loss(model, heldout_batches("data/shards_valid", batches, 8, 512), dev)
    return loss, time.perf_counter() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="artifacts/kaggle_hero_v32_repaired.npz")
    ap.add_argument("--base", default="artifacts/kaggle_hero_v32_scales.npz", help="the file the patch was fitted on")
    ap.add_argument("--out", default="artifacts/kaggle_hero_v32_codes.npz")
    ap.add_argument("--batches", type=int, default=32)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-score", action="store_true")
    args = ap.parse_args(argv)

    stats = rewrite(args.src, args.out)
    flips = sum(s[1] for s in stats)
    total = sum(s[2] for s in stats)
    print(
        "%s -> %s: %d of %d codes rewritten (%.2f%%), %d tensors"
        % (args.src, args.out, flips, total, 100.0 * flips / total, len(stats)),
        flush=True,
    )
    worst = sorted(stats, key=lambda s: -s[1] / s[2])[:3]
    for name, n, tot in worst:
        print("  densest flips %-28s %6d / %6d (%.2f%%)" % (name, n, tot, 100.0 * n / tot))
    # A flip list is (row, col, sign) per flip; at 3 bytes each this is what the codes cost as a delta.
    print("a 3-byte-per-flip delta would be %.3f MiB" % (3.0 * flips / 2.0**20))
    if args.no_score:
        return 0
    for path in (args.base, args.out):
        loss, dt = score(path, args.batches, args.device)
        print("%-44s %.4f nats  (%.0f s)" % (path, loss, dt), flush=True)
    return 0


if __name__ == "__main__":
    main()
