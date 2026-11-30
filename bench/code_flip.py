"""Code-flip repair: buy nats by flipping ternary CODES instead of adding deltas.

MATH 1.46c found the value-space repair hump: a continuous delta stops paying at
about 0.04 code steps and turns negative near 0.09, because a delta smaller than a
code step can only move weights inside their own dead zone.

This probe spends the same capacity in the discrete direction. A flip is one code
change (a full gamma step) and the only thing that must be stored is WHICH
elements flipped, about 4 bytes each, against 0.125 MiB for a rank-2 patch. So the
question is what a byte buys here versus there.

    python -m bench.code_flip --artifact artifacts/kaggle_hero_v35_gctrl16.npz \
        --ks 1000 4000 16000 64000 --eval-batches 32
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np

from trainer.configs import get as get_rung
from trainer.eval import heldout_batches
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM
from trainer.q158 import pack_codes, unpack_codes

ROOT_TER = "meta_ternary"


def load(path: str) -> tuple[TinyLM, dict[str, np.ndarray]]:
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    cfg = read_cfg(path) or get_rung("reference").model
    model = TinyLM(cfg)
    load_compressed(path, model)
    return model, arrays


def codes_of(model, arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Unpacked int8 codes per ternary matrix, in the order the artifact stores them."""
    out = {}
    for name in [str(x) for x in arrays[ROOT_TER]]:
        cols = model.state_dict()[name].shape[1]
        out[name] = unpack_codes(arrays[name])[:, :cols]
    return out


def candidates(model, codes, arrays, batches):
    """Best single-code action per element and the loss it should remove, first order.

    For a code c the two moves are c -> 0 and c -> -c; for c == 0 they are 0 -> +1 and
    0 -> -1. The estimate is elementwise: dL ~= grad * dw, so the reduction is -(grad * dw).
    Summing over rows would rank COLUMNS and broadcast that rank onto every row, which
    silently picks flips from the wrong row.
    """
    for p in model.parameters():
        p.grad = None
    for x, y in batches:
        loss = model.loss(model(x), y)
        loss.backward()
    params = dict(model.named_parameters())  # state_dict tensors are detached
    red, newv = {}, {}
    for name, q in codes.items():
        g = params[name].grad
        if g is None:
            raise SystemExit("no gradient reached %s; the artifact is not trainable as loaded" % name)
        g = g.detach().cpu().numpy()
        step = arrays[name + "|gamma"].astype(np.float32)[:, None]
        zeros = np.zeros_like(q)
        opts = (
            (-(g * (-q * step)), zeros),  # to 0
            (-(g * (-2 * q * step)), -q),  # to -c
            (-(g * (step * (q == 0))), np.ones_like(q)),  # 0 -> +1
            (-(g * (-step * (q == 0))), -np.ones_like(q)),  # 0 -> -1
        )
        best_red = np.full(q.shape, -np.inf, dtype=np.float32)
        best_val = q.copy()
        for r, v in opts:
            take = r > best_red
            best_red = np.where(take, r, best_red)
            best_val = np.where(take, np.broadcast_to(v, q.shape), best_val)
        red[name], newv[name] = best_red.reshape(-1), best_val.reshape(-1)
    return red, newv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--shards", default="data/shards_valid")
    ap.add_argument("--grad-batches", type=int, default=4)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--ks", nargs="+", type=int, default=[1000, 4000, 16000, 64000])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out-prefix", default="artifacts/flip")
    args = ap.parse_args(argv)

    def score(path: str) -> None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "bench.score",
                path,
                "--batches",
                str(args.eval_batches),
                "--shards",
                args.shards,
                "--device",
                "cpu",
            ],
            check=True,
        )

    model, arrays = load(args.artifact)
    codes = codes_of(model, arrays)
    gb = heldout_batches(args.train, args.grad_batches, args.batch, args.seq, seed=args.seed)
    red, newv = candidates(model, codes, arrays, gb)
    del model

    flat = [(float(r[i]), name, i) for name, r in red.items() for i in np.argsort(r)[::-1]]
    flat.sort(reverse=True)
    positive = [(g, n, i) for g, n, i in flat if g > 0]
    print("candidate flips with positive first-order gain: %d" % len(positive))
    score(args.artifact)

    for k in args.ks:
        chosen = positive[:k]
        work = {name: codes[name].reshape(-1).copy() for name in codes}
        for _g, name, i in chosen:
            work[name][i] = newv[name][i]
        out = "%s_k%d.npz" % (args.out_prefix, k)
        new_arrays = dict(arrays)
        for name, w in work.items():
            new_arrays[name] = pack_codes(w.reshape(codes[name].shape))
        np.savez_compressed(out, **new_arrays)
        print("wrote %s: %d flips, %d stored bytes at 4 B each" % (out, len(chosen), 4 * len(chosen)))
        score(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
