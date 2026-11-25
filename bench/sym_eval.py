"""Score a checkpoint on the symbolic target: does it emit a parseable EXPR, and is the EXPR right?

Two numbers matter separately. A valid expression at a wrong value means the model has learned the tool
grammar and is failing the translation; an invalid expression means the grammar itself is missing.
"""

import argparse
import json
import pathlib
import sys

import sentencepiece as spm
import torch

from bench.gsm8k import EXPR, from_ckpt, gold, load, sample, tool_value
from bench.gsm8k_symbolic import row as srow


def gen(model, cfg, sp, dev, q, n):
    ids = sp.encode("Q: " + q + "\nA:", out_type=int)
    budget = max(8, min(n, cfg.ctx - len(ids)))
    out = sample(model, torch.tensor([ids], device=dev), budget, 0.0)
    return sp.decode(out[0, len(ids) :].tolist())


def score(model, cfg, sp, rows, n):
    dev = next(model.parameters()).device
    valid = hit = 0
    for q, want in rows:
        txt = gen(model, cfg, sp, dev, q, n)
        if EXPR.findall(txt):
            valid += 1
        got = tool_value(txt, q)
        if got is not None and want is not None and abs(got - want) <= 1e-3 * max(1.0, abs(want)):
            hit += 1
    return valid / len(rows), hit / len(rows)


def train_rows(path, limit):
    out = []
    for r in load(path=pathlib.Path(path), limit=limit * 3):
        got = srow(r["question"], r["answer"])
        if got:
            out.append((got["question"], float(got["answer"])))
        if len(out) >= limit:
            break
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rung", default="small")
    ap.add_argument("--int", action="store_true")
    ap.add_argument("--qat", default="acts")
    ap.add_argument("--boundary", nargs=2, type=float, default=(0.5, 0.05))
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--train", default="data/gsm8k/train.jsonl", help="jsonl rows for the memorisation check")
    ap.add_argument("--questions", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    model, cfg = from_ckpt(a.ckpt, a.device, rung=a.rung, int_path=a.int, qat=a.qat, boundary=tuple(a.boundary))
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    tr = train_rows(a.train, a.questions)
    held = load(limit=a.questions)
    vt, et = score(model, cfg, sp, tr, a.max_new)
    vh, eh = score(model, cfg, sp, [(r["question"], gold(r["answer"])) for r in held], a.max_new)
    print("train  valid %.2f  em %.2f  (n=%d)" % (vt, et, len(tr)))
    print("held   valid %.2f  em %.2f  (n=%d)" % (vh, eh, len(held)))
    if a.out:
        pathlib.Path(a.out).write_text(
            json.dumps(
                {"ckpt": a.ckpt, "train": [vt, et, len(tr)], "held": [vh, eh, len(held)]},
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
