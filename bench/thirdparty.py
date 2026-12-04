"""Zero-shot multiple-choice scores with a Hugging Face checkpoint.

Why this exists (docs/PLAYBOOK.md, gate P12.1): every comparison this repo has ever made was against its
own bits/token, so a published number was never reproduced here. This harness scores a checkpoint it did
not train on four standard tasks and prints `acc` (argmax over raw log-likelihood) and `acc_norm` (the same
divided by the number of continuation tokens, which is the convention the published figures use).

    python -u -m bench.thirdparty --model HuggingFaceTB/SmolLM2-135M --tasks hellaswag,piqa,arc_easy
    python -u -m bench.thirdparty --model _tmp/hf/... --limit 200 --device cpu

Data comes from the Hub, or from `--data-dir` when the files are already there (direct hub access is blocked
on this box; the local files were fetched through the local proxy). Scores are ours; the number to beat is
the model card's.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SOURCES = {
    "hellaswag": ("Rowan/hellaswag", None, "validation", ("parquet", "hellaswag.parquet")),
    "piqa": ("ybisk/piqa", None, "validation", ("json", "piqa.jsonl")),
    "arc_easy": ("allenai/ai2_arc", "ARC-Easy", "test", ("parquet", "arc_easy.parquet")),
    "winogrande": ("allenai/winogrande", "winogrande_xl", "validation", ("parquet", "winogrande.parquet")),
}


def load_rows(task, data_dir):
    """The task's rows, from a local file when one exists, else from the Hub."""
    hub, config, split, (fmt, fname) = SOURCES[task]
    local = pathlib.Path(data_dir) / fname
    if local.exists():
        return load_dataset(fmt, data_files=str(local), split="train")
    return load_dataset(hub, config, split=split)


def shape_sample(task, row):
    """(context, [option, ...], gold_index) for one dataset row, in lm-eval's layout."""
    if task == "hellaswag":
        ctx = " ".join(str(row[k]).strip() for k in ("activity_label", "ctx_a", "ctx_b") if row[k])
        return ctx + " ", list(row["endings"]), int(row["label"])
    if task == "piqa":
        return f"{row['goal']} ", [row["sol1"], row["sol2"]], int(row["label"])
    if task == "arc_easy":
        labels = list(row["choices"]["label"])
        return f"Question: {row['question']}\nAnswer:", list(row["choices"]["text"]), labels.index(row["answerKey"])
    if task == "winogrande":
        return row["sentence"].replace("_", ""), [row["option1"], row["option2"]], int(row["label"]) - 1
    raise ValueError(f"unknown task {task}")


@torch.no_grad()
def score(model, tok, ctxs, options, device, batch=16):
    """Sum and length of each option's continuation log-probability.

    Returns (sums, n_tokens), both [samples][options]. The continuation is everything after the shared
    context, so one forward per (sample, option) is still the price of an honest number.
    """
    sums = []
    for start in range(0, len(ctxs), batch):
        chunk = range(start, min(start + batch, len(ctxs)))
        rows, spans = [], []
        for i in chunk:
            ctx_ids = tok(ctxs[i]).input_ids
            opts = [tok(" " + str(o), add_special_tokens=False).input_ids for o in options[i]]
            for opt in opts:
                rows.append(ctx_ids + opt)
                spans.append((len(ctx_ids), len(opt)))
        width = max(len(r) for r in rows)
        ids = torch.full((len(rows), width), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros((len(rows), width), dtype=torch.long)
        for j, r in enumerate(rows):
            ids[j, : len(r)] = torch.tensor(r, dtype=torch.long)
            att[j, : len(r)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        chunk_sums = []
        for j, (ctx_len, opt_len) in enumerate(spans):
            tok_ids = torch.tensor(rows[j][ctx_len:], dtype=torch.long, device=device)
            picked = logp[j, ctx_len - 1 : ctx_len - 1 + opt_len].gather(1, tok_ids[:, None]).sum()
            chunk_sums.append((float(picked), opt_len))
        per = len(options[chunk.start])
        sums.append([chunk_sums[k * per : (k + 1) * per] for k in range(len(chunk))])
    flat = [row for chunk in sums for row in chunk]
    return [[s for s, _ in row] for row in flat], [[n for _, n in row] for row in flat]


def run_task(model, tok, task, rows, device, batch):
    ctxs, options, golds = [], [], []
    for row in rows:
        ctx, opts, gold = shape_sample(task, row)
        ctxs.append(ctx)
        options.append(opts)
        golds.append(gold)
    sums, lens = score(model, tok, ctxs, options, device, batch=batch)
    correct = correct_norm = 0
    for raw, ns, gold in zip(sums, lens, golds, strict=True):
        norm = [s / max(n, 1) for s, n in zip(raw, ns, strict=True)]
        correct += int(max(range(len(raw)), key=raw.__getitem__) == gold)
        correct_norm += int(max(range(len(norm)), key=norm.__getitem__) == gold)
    n = len(rows)
    return {"task": task, "n": n, "acc": correct / n, "acc_norm": correct_norm / n}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Hub id or local path to a HF causal-LM checkpoint")
    ap.add_argument("--tasks", default="hellaswag,piqa,arc_easy,winogrande")
    ap.add_argument("--limit", type=int, default=0, help="rows per task (0 = the full split)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--data-dir", default="_tmp/eval", help="local copies of the eval sets (see SOURCES)")
    ap.add_argument("--json", default="_tmp/thirdparty.json")
    args = ap.parse_args(argv)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(args.device).eval()

    out = []
    for task in args.tasks.split(","):
        data = load_rows(task, args.data_dir)
        rows = data if not args.limit else data.select(range(min(args.limit, len(data))))
        res = run_task(model, tok, task, rows, args.device, args.batch)
        out.append(res)
        print(json.dumps(res), flush=True)

    pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.json).write_text(json.dumps({"model": args.model, "results": out}, indent=1), encoding="utf-8")
    print("wrote " + args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
