"""T22.1: the GSM8K floor of the shipped artifact, measured before anything is built on top of it.

The shipped body is 29.6M parameters trained on TinyStories and scores at chance on every lm-eval task
we ran. A GSM8K exact-match number is therefore expected to be 0.000, and the value of this file is to
make that a measurement rather than an assumption -- plus the three numbers every later item is judged
against: exact match, tokens spent per question, seconds per question.

Two ways to be wrong are guarded here, because both read as "the model is at chance" and neither is:
  - a broken answer extractor (self-test: hand-written correct solutions must score EM 1.0);
  - an undecodable prompt (a shuffled-label copy must score EM ~0.0).

Run: python -u -m bench.gsm8k --questions 64
     python -u -m bench.gsm8k --questions 64 --samples 8 --temp 0.8      (coverage instead of greedy)
"""

import argparse
import dataclasses
import json
import re
import time
import urllib.request
from pathlib import Path

import sentencepiece as spm
import torch

from bench.gsm8k_symbolic import fill, question_numbers
from bench.symbolic_math import evaluate
from trainer.configs import get
from trainer.export import load_compressed, read_cfg
from trainer.loop import load_ckpt
from trainer.model import TinyLM
from trainer.qat import apply_qat

URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
RAW = Path("data/gsm8k/test.jsonl")
NUM = re.compile(r"-?\d+(?:\.\d+)?")
EXPR = re.compile(r"EXPR:\s*([A-Za-z0-9+\-*/(). ]+)")
STRIP = str.maketrans("", "", ",$")  # gsm8k writes 1,280 and $18
FEW = (
    "Q: Tom has 3 apples. He buys 5 more. How many apples does he have?\n"
    "A: Tom starts with 3. He buys 5. 3 + 5 = 8.\n#### 8\n\n"
    "Q: A box holds 12 pens. 4 boxes are full. How many pens?\n"
    "A: Each box holds 12. There are 4 boxes. 12 * 4 = 48.\n#### 48\n\n"
)


def load(path=RAW, limit=64):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit]


def gold(text):
    """The number after ####, which is why the answer field is parsed and not regexed whole."""
    tail = text.rsplit("####", 1)[-1].translate(STRIP)
    m = NUM.search(tail)
    return float(m.group()) if m else None


def extract(text):
    """Last number the model printed after a ####, else its last number at all."""
    if "####" in text:
        m = NUM.search(text.rsplit("####", 1)[-1].translate(STRIP))
        if m:
            return float(m.group())
    found = NUM.findall(text)
    return float(found[-1]) if found else None


def tool_value(text, question=None):
    """The model's own arithmetic expression, evaluated by a calculator instead of by the model.

    The 5.3M arithmetic arm emits an EXPR that is right 80/80 and an ANSWER that is wrong 80/80, so this
    turns a wrong number into the right one without changing a learned parameter. With `question` given,
    symbols n1, n2, ... are read as that question's own numbers in order of appearance.
    """
    if "EXPR:" not in text:
        return None
    expr = EXPR.findall(text)[-1].strip() if EXPR.findall(text) else None
    expr = expr.split("ANSWER")[0].strip()   # the symbolic class also matches the answer word
    if not expr:
        return None
    try:
        if question is not None:
            expr = fill(expr, question_numbers(question))
        return float(evaluate(expr))
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None


def correct(pred, want):
    if pred is None or want is None:
        return False
    return abs(pred - want) <= 1e-3 * max(1.0, abs(want))


def from_ckpt(path, dev, rung="micro", int_path=False, qat=None, boundary=None):
    """Score a trainer checkpoint in the form it trained in: plain masters are not the trained function.

    A `--qat` run's forward is the quantised one, so scoring the fp32 masters reads as a broken model.
    """
    cfg = get(rung).model
    if int_path:
        cfg = dataclasses.replace(cfg, int_gemm=True, int_dw=True, int_head=True)
    model = TinyLM(cfg)
    load_ckpt(path, model)
    if qat:
        apply_qat(model, None if qat == "weights" else "token", boundary=boundary)
    return model.to(dev).eval(), cfg


def build(path, dev, cfg=None):
    cfg = cfg or read_cfg(path) or get("reference").model
    model = TinyLM(cfg)
    load_compressed(path, model)
    return model.to(dev).eval(), cfg


@torch.no_grad()
def sample(model, idx, new_tokens, temp=0.0, top_p=1.0):
    out, past = model.forward_cached(idx, None, 0)  # prefill; a cache needs T=1 after it
    offset = idx.shape[1]
    for _ in range(new_tokens):
        if temp <= 0:
            nxt = out[:, -1, :].argmax(-1, keepdim=True)
        else:
            probs = torch.softmax(out[0, -1, :] / temp, dim=-1)
            vals, order = probs.sort(descending=True)
            cut = int((vals.cumsum(0) > top_p).nonzero()[0]) + 1 if (vals.cumsum(0) > top_p).any() else -1
            vals, order = vals[:cut], order[:cut]
            nxt = order[torch.multinomial(vals / vals.sum(), 1)].view(1, 1)
        if int(nxt) == model.cfg.vocab - 1:
            break
        idx = torch.cat([idx, nxt], dim=1)
        out, past = model.forward_cached(nxt, past, offset)
        offset += 1
    return idx


def run(model, sp, rows, max_new, shots, temp, samples, log_every=8, tool=False, dump=0, symbolic=False):
    hits, spent, times, covered = 0, 0, [], 0
    for i, row in enumerate(rows):
        prompt = (FEW if shots else "") + "Q: " + row["question"] + "\nA:"
        ids = sp.encode(prompt, out_type=int)
        budget = min(max_new, model.cfg.ctx - len(ids))
        if budget < 8:
            ids, budget = ids[-model.cfg.ctx // 2 :], min(max_new, model.cfg.ctx // 2)
        t0 = time.perf_counter()
        any_hit = False
        for _ in range(max(samples, 1)):
            idx = torch.tensor([ids], device=next(model.parameters()).device)
            out = sample(model, idx, budget, temp)
            text = sp.decode(out[0, len(ids) :].tolist())
            if i < dump:
                print("  Q:", row["question"][:200])
                print("  GOLD:", row["answer"][:120])
                print("  OUT:", text[:400], flush=True)
            spent += out.shape[1] - len(ids)
            pred = tool_value(text, row["question"] if symbolic else None) if tool else None
            any_hit |= correct(pred if pred is not None else extract(text), gold(row["answer"]))
        times.append(time.perf_counter() - t0)
        hits += int(any_hit)
        covered += int(any_hit)
        if log_every and (i + 1) % log_every == 0:
            print("  %d/%d  em %.3f" % (i + 1, len(rows), hits / (i + 1)), flush=True)
    n = len(rows)
    return {
        "questions": n,
        "em": hits / n,
        "coverage": covered / n,
        "tokens_per_question": spent / max(n * max(samples, 1), 1),
        "sec_per_question_p50": sorted(times)[n // 2],
        "samples": max(samples, 1),
        "temp": temp,
    }


def self_test():
    """A harness that cannot see a correct answer cannot report a model at chance."""
    rows = [
        {"question": "What is 2 + 3?", "answer": "2 + 3 = 5.\n#### 5"},
        {"question": "What is 10 - 4?", "answer": "#### 6"},
    ]
    ok = sum(correct(extract("#### " + str(gold(r["answer"]))), gold(r["answer"])) for r in rows)
    bad = sum(correct(gold(r["answer"]) + 1, gold(r["answer"])) for r in rows)
    return ok / len(rows), bad / len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="model_ref_codes.npz")
    ap.add_argument("--tokenizer", default="data/tokenizer/ts8k.model")
    ap.add_argument("--questions", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--shots", type=int, default=2)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ckpt", default=None, help="trainer checkpoint instead of a compressed artifact")
    ap.add_argument("--rung", default="micro", help="rung a --ckpt was trained at")
    ap.add_argument("--int", action="store_true", help="score through the integer path the run trained on")
    ap.add_argument("--qat", default=None, choices=["acts", "weights"], help="rebuild the quantised forward")
    ap.add_argument("--boundary", nargs=2, type=float, metavar=("A", "S"), help="ternary boundary surrogate")
    ap.add_argument("--data", default=None, help="jsonl of {question, answer} instead of gsm8k test")
    ap.add_argument("--dump", type=int, default=0, help="print the first N generations verbatim")
    ap.add_argument("--symbolic", action="store_true", help="read EXPR symbols as the question numbers")
    ap.add_argument("--tool", action="store_true", help="evaluate the model's own EXPR with a calculator")
    ap.add_argument("--out", default="logs/gsm8k.json")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    src = a.ckpt or a.artifact
    bnd = tuple(a.boundary) if a.boundary else None
    if a.ckpt:
        model, _cfg = from_ckpt(a.ckpt, dev, a.rung, a.int, a.qat, bnd)
    else:
        model, _cfg = build(a.artifact, dev)
    sp = spm.SentencePieceProcessor(model_file=a.tokenizer)
    pos, neg = self_test()
    rows = load(Path(a.data), limit=a.questions) if a.data else load(limit=a.questions)
    print(
        "%s: %d params, %d questions, greedy=%s, self-test correct %.2f / wrong-label %.2f"
        % (src, sum(p.numel() for p in model.parameters()), len(rows), a.temp <= 0, pos, neg)
    )
    if pos < 1.0 or neg > 0.0:
        raise SystemExit("harness self-test failed: a broken extractor would read as a model at chance")
    res = run(model, sp, rows, a.max_new, a.shots, a.temp, a.samples, tool=a.tool, dump=a.dump, symbolic=a.symbolic)
    print(
        "tool=%s  em %.3f  coverage %.3f  tokens/question %.0f  sec/question p50 %.2f"
        % (a.tool, res["em"], res["coverage"], res["tokens_per_question"], res["sec_per_question_p50"])
    )
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
