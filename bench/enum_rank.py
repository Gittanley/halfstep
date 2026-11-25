"""bench/enum_rank.py -- can a cheap scorer put the gold answer in the top k of the candidate set?

T22.11 was re-specified by `bench/enum_math.py`: the gold value is reachable at 2 nodes in 92% of
rows, but the set holds a median of 4,064 distinct values, so the route lives or dies on ranking.
This measures three parameter-free rankers against the random baseline of the same set size:

  knn        the nearest question's expression, instantiated with this question's numbers (the
             retrieval floor measured at 0.015 EM, so it also serves as a self-check that the
             ordering machinery is wired right)
  trivial    values reachable with at most one operator first (22% of hits are of this kind)
  plausible  integers, non-negative, and within a factor of the question's own numbers first

Every ranker is a sort key over the SAME candidate set, so a hit is a hit at the same set size and
only the order differs. Anything that cannot beat 8/4064 = 0.002 at k=8 is not a ranker.

    python -m bench.enum_rank --limit 800 --out logs/enum_rank.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from bench.enum_math import CONSTANTS, parse, reachable
from bench.knn_math import sims_for, transfer_nums
from bench.symbolic_math import question_numbers

CAP = 4000
KS = (1, 8, 32)
FIT_K = 32


def fit_rate(recall_at_k: float, k: int = FIT_K) -> float:
    """One-parameter rank law: if the gold's rank is geometric with rate p, recall@k = 1-(1-p)^k."""
    rate = 1.0 - max(0.0, min(1.0, 1.0 - recall_at_k)) ** (1.0 / k)
    return rate


def geometric_recall(p: float, k: int) -> float:
    return 1.0 - (1.0 - p) ** k


def _plausibility(v: float, nums: list[float]) -> float:
    """Lower is better: integral, non-negative, and the same order of magnitude as the question."""
    mag = max(nums) if nums else 1.0
    penalty = 0.0
    if abs(v - round(v)) > 1e-9:
        penalty += 2.0
    if v < 0:
        penalty += 2.0
    penalty += abs(math.log10(max(abs(v), 1e-9)) - math.log10(max(mag, 1e-9)))
    return penalty


def rank_rows(rows: list[dict], sims: np.ndarray, knots: int = 2, consts: bool = False) -> dict:
    names = ("knn", "trivial", "plausible", "both", "random")
    hit = {name: {k: 0 for k in KS} for name in names}
    ranks = {name: [] for name in names}
    scored = 0
    for i, row in enumerate(rows):
        nums = row["nums"]
        gold = row["answer"]
        base = list(nums) + (list(CONSTANTS) if consts else [])
        cand = reachable(base, nodes=knots)
        if len(cand) > CAP:
            cand = set(list(cand)[:CAP])
        if gold not in cand:
            continue
        scored += 1
        order = np.argsort(-sims[i])
        near = order[order != i][:3]
        knn_first = []
        for j in near:
            v = transfer_nums(rows[j]["expr"], nums)
            if v is not None:
                knn_first.append(round(float(f"{v:.9g}"), 9))
        trivial = reachable(base, nodes=1)
        keys = {
            "knn": lambda v, first=knn_first: (0 if v in first else 1, first.index(v) if v in first else 0),
            "trivial": lambda v, triv=trivial: (0 if v in triv else 1,),
            "plausible": lambda v, ns=nums: (_plausibility(v, ns),),
            "both": lambda v, first=knn_first, triv=trivial, ns=nums: (
                0 if v in first else (1 if v in triv else 2),
                _plausibility(v, ns),
            ),
        }
        for name, key in keys.items():
            ordered = sorted(cand, key=key)
            pos = ordered.index(gold)
            ranks[name].append(pos + 1)
            for k in KS:
                if pos < k:
                    hit[name][k] += 1
        for k in KS:
            hit["random"][k] += min(1.0, k / len(cand))
    recall = {n: {str(k): (hit[n][k] / scored if scored else 0.0) for k in KS} for n in hit}
    law = {}
    for name in names:
        rate = fit_rate(recall[name][str(FIT_K)])
        law[name] = {
            "rate": rate,
            "mean_rank": 1.0 / rate if rate > 0 else float("inf"),
            "observed_mean_rank": float(np.mean(ranks[name])) if ranks[name] else float("inf"),
            "pred": {str(k): geometric_recall(rate, k) for k in (*KS, 128)},
            "max_err": max(abs(geometric_recall(rate, k) - recall[name][str(k)]) for k in KS),
        }
    out = {
        "rows": len(rows),
        "scored": scored,
        "recall": recall,
        "law": law,
        "fit_k": FIT_K,
        "median_set": float(
            np.median(
                [len(reachable(list(r["nums"]) + (list(CONSTANTS) if consts else []), nodes=knots)) for r in rows]
            )
        ),
        "consts": consts,
    }
    return out


def _rows(path: str, limit: int) -> list[dict]:
    rows = parse(path)
    rows = rows[:limit] if limit else rows
    out = []
    for q, e, a in rows:
        try:
            gold = float(a)
            nums = question_numbers(q)
        except (TypeError, ValueError):
            continue
        if nums:
            out.append({"question": q, "expr": e, "answer": gold, "nums": nums})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/math/gsm8k_sym.txt")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--nodes", type=int, default=2)
    ap.add_argument("--constants", action="store_true")
    ap.add_argument("--out", default="logs/enum_rank.json")
    a = ap.parse_args()
    rows = _rows(a.src, a.limit)
    sims = sims_for([r["question"] for r in rows])
    out = rank_rows(rows, sims, knots=a.nodes, consts=a.constants)
    for name, rec in out["recall"].items():
        print(f"{name:10s} " + "  ".join(f"k={k}: {rec[str(k)]:.4f}" for k in KS))
    for name, law in out["law"].items():
        print(
            f"law {name:10s} p {law['rate']:.4f}  pred@1 {law['pred']['1']:.4f} "
            f"pred@8 {law['pred']['8']:.4f}  pred@128 {law['pred']['128']:.4f}  "
            f"max err {law['max_err']:.4f}  mean rank {law['mean_rank']:.0f} "
            f"(observed {law['observed_mean_rank']:.0f})"
        )
    print(f"rows {out['rows']}  scored {out['scored']}  median set {out['median_set']:.0f}")
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
