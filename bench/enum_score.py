"""bench/enum_score.py -- does the model's own log-prob order the candidate set better than a heuristic?

`bench/enum_rank.py` measured that a one-neighbour heuristic keeps the gold answer inside the top 32 of
a 4,000-wide set for 40% of rows, while its recall@1 is the retrieval floor (0.012). The candidates are
VALUES there; this keeps the expression that produced each value, scores `EXPR: <expr>` by teacher-forced
log-prob under the model, and asks whether that ordering lifts recall@1 above the heuristic.

    python -u -m bench.enum_score --ckpt data/math/small_gsm8k_sym.pt --limit 200 --int --qat acts
"""

import argparse
import json
import operator
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from bench.enum_math import parse
from bench.enum_rank import _plausibility
from bench.gsm8k import from_ckpt
from bench.knn_math import sims_for, transfer_nums
from bench.symbolic_math import question_numbers

OPS = (("+", operator.add), ("-", operator.sub), ("*", operator.mul), ("/", operator.truediv))
KS = (1, 8, 32)
CAP = 4000


def trees(nums, nodes: int = 2) -> dict:
    """value -> (expression, is_compound) over n1..nk using at most `nodes` operators.

    Rendered the way the training corpus writes a target: an operand that is itself a compound gets
    parentheses, the whole expression does not (`n1+(n1/2)`, not `(n1+(n1/2))`).
    """
    level = {}
    for i in range(len(nums)):
        level.setdefault(round(float(nums[i]), 9), ("n%d" % (i + 1), False))
    seen = dict(level)
    for _ in range(nodes):
        nxt = {}
        for va, (ea, ca) in seen.items():
            for vb, (eb, cb) in level.items():
                for sym, fn in OPS:
                    try:
                        v = float(fn(va, vb))
                    except ZeroDivisionError:
                        continue
                    if not np.isfinite(v) or abs(v) > 1e12:
                        continue
                    k = round(v, 9)
                    e = "%s%s%s" % ("(%s)" % ea if ca else ea, sym, "(%s)" % eb if cb else eb)
                    if k in seen or (k in nxt and len(nxt[k][0]) <= len(e)):
                        continue
                    nxt[k] = (e, True)
        seen.update(nxt)
        level = nxt
    return seen


def _encode(sp, text: str) -> list[int]:
    return sp.EncodeAsIds(text)


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def sequences(sp, question: str, exprs: list[str]):
    """(ids, start) pairs: the prompt is `Q: ..\nA: ` and the scored span is `EXPR: <expr>`."""
    prompt = "Q: %s\nA: " % question
    pids = _encode(sp, prompt)
    out, starts = [], []
    for e in exprs:
        cont = "EXPR: %s" % e
        full = _encode(sp, prompt + cont)
        s = _common_prefix(full, pids)
        if s < 1:
            s = len(pids) - 1
        out.append(full)
        starts.append(s)
    return out, starts


def score(model, sp, question: str, exprs: list[str], dev: str, batch: int = 64) -> np.ndarray:
    seqs, starts = sequences(sp, question, exprs)
    width_max = max(len(s) for s in seqs)
    if width_max < 2:
        return np.zeros(len(exprs))
    out = np.full(len(exprs), -np.inf)
    order = np.argsort([len(s) for s in seqs])
    for at in range(0, len(order), batch):
        rows = order[at : at + batch]
        width = max(len(seqs[i]) for i in rows)
        x = torch.zeros(len(rows), width, dtype=torch.long, device=dev)
        for r, i in enumerate(rows):
            x[r, : len(seqs[i])] = torch.tensor(seqs[i], device=dev)
        with torch.no_grad():
            lp = torch.log_softmax(model(x).float(), dim=-1)
        for r, i in enumerate(rows):
            s = max(1, starts[i])
            tgt = torch.tensor(seqs[i][s:], device=dev)
            if tgt.numel() == 0:
                out[i] = 0.0
                continue
            out[i] = lp[r, s - 1 : s - 1 + tgt.numel()].gather(1, tgt[:, None]).sum().item()
    return out


def rank_one(model, sp, row, others, sims_row, dev: str, pool: int = 0) -> tuple[dict, dict]:
    nums = row["nums"]
    gold = row["answer"]
    cand = trees(nums, nodes=2)
    if not cand:
        return {}, {}
    if gold not in cand:
        return {"skipped": 1}, {}
    items = list(cand.items())[:CAP]
    if pool:  # the reranker question: keep the cheap ranker's head and let the model order only that
        items = sorted(items, key=lambda kv: _plausibility(kv[0], nums))[:pool]
    vals = [v for v, _ in items]
    exprs = [e for _, (e, _) in items]
    if pool and not any(abs(v - gold) < 1e-9 for v in vals):
        return {"pool_miss": 1}, {}
    lp = score(model, sp, row["question"], exprs, dev)
    order = np.argsort(-lp)
    pos = int(np.where(np.isclose(np.array(vals)[order], gold, rtol=0, atol=1e-9))[0][0])

    near = np.argsort(-sims_row)
    near = [j for j in near if j != row["_i"]][:3]
    knn_first = []
    for j in near:
        v = transfer_nums(others[j]["expr"], nums)
        if v is not None:
            knn_first.append(round(float("%.9g" % v), 9))
    triv = set(trees(nums, nodes=1))
    tri_order = sorted(vals, key=lambda v: (0 if v in triv else 1, _plausibility(v, nums)))
    res = {"width": len(vals), "model": pos, "model_top1": float(np.isclose(vals[order[0]], gold))}
    for name, ordered in (
        ("knn", sorted(vals, key=lambda v: (0 if v in knn_first else 1, knn_first.index(v) if v in knn_first else 0))),
        ("plausible", tri_order),
    ):
        res[name] = ordered.index(gold)
    return res, {"gold": gold, "top": float(vals[order[0]]), "expr": exprs[order[0]], "lp": float(lp[order[0]])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/math/small_gsm8k_sym.pt")
    ap.add_argument("--src", default="data/math/gsm8k_sym.txt")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--rung", default="small")
    ap.add_argument("--int", dest="int_path", action="store_true")
    ap.add_argument("--qat", default="acts")
    ap.add_argument("--boundary", nargs=2, type=float, default=[0.5, 0.05])
    ap.add_argument("--pool", type=int, default=0, help="keep this many of the cheap ranker's head")
    ap.add_argument("--out", default="logs/enum_score.json")
    a = ap.parse_args()

    rows = []
    for q, e, ans in parse(a.src)[: a.limit]:
        try:
            nums = question_numbers(q)
            rows.append({"question": q, "expr": e, "answer": float(ans), "nums": nums})
        except (TypeError, ValueError):
            continue
    rows = [r for r in rows if r["nums"]]
    for i, r in enumerate(rows):
        r["_i"] = i
    model, cfg = from_ckpt(a.ckpt, "cuda", rung=a.rung, int_path=a.int_path, qat=a.qat, boundary=tuple(a.boundary))
    sp = spm.SentencePieceProcessor(model_file="data/tokenizer/ts8k.model")
    sims = sims_for([r["question"] for r in rows])
    hits = {n: {k: 0 for k in KS} for n in ("model", "knn", "plausible")}
    done = 0
    missed = 0
    examples = []
    for i, row in enumerate(rows):
        res, ex = rank_one(model, sp, row, rows, sims[i], "cuda", pool=a.pool)
        if "pool_miss" in res:
            missed += 1
            continue
        if "model" not in res:
            continue
        done += 1
        for n, rec in hits.items():
            for k in KS:
                if res[n] < k:
                    rec[k] += 1
        if len(examples) < 8:
            examples.append(
                {
                    "question": row["question"][:90],
                    "gold": ex["gold"],
                    "top": ex["top"],
                    "expr": ex["expr"],
                    "model_rank": res["model"],
                }
            )
    out = {
        "ckpt": a.ckpt,
        "rows": len(rows),
        "scored": done,
        "cfg_layers": cfg.layers,
        "recall": {n: {str(k): (hits[n][k] / done if done else 0.0) for k in KS} for n in hits},
        "examples": examples,
    }
    for n, rec in out["recall"].items():
        print("%-10s " % n + "  ".join("k=%d: %.4f" % (k, rec[str(k)]) for k in KS))
    print(
        "rows %d  scored %d  mean width %.1f"
        % (len(rows), done, float(np.mean([v for v in (len(trees(r["nums"])) for r in rows)])))
    )
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
