"""Every metric that can be measured on a shipped artifact without training it.

Value loss is not a training by-product: it is a forward pass over held-out tokens, so it can be
measured any time from the .npz alone. One row per artifact: size, parameter budget, held-out loss in
nats / ppl / bits per token / bits per byte, top-1 accuracy, position dependence inside the window,
and greedy generation quality.

Run: python -m bench.artifact_metrics model_ref_codes.npz model_ref_codes_q4.npz
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

from bench.coherence import distinct_n, human_sample, max_repeat, words
from bench.generate import sample
from trainer.configs import get
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM, n_params

VALID_TEXT = Path("data/tinystories/TinyStories-valid-clean.txt")
SHARDS = "data/shards_valid"
TOKENIZER = "data/tokenizer/ts8k.model"
BATCH, SEQ = 8, 512


def tokens_per_byte():
    """Measured, not assumed: the shards were cut from this exact text file."""
    manifest = json.loads((Path(SHARDS) / "manifest.json").read_text(encoding="utf-8"))
    ntok = sum(s["tokens"] for s in manifest["shards"]) if "shards" in manifest else manifest["tokens"]
    return ntok / VALID_TEXT.stat().st_size, ntok, VALID_TEXT.stat().st_size


def load(path, dev):
    model = TinyLM(get("reference").model).to(dev)
    load_compressed(path, model)
    model.eval()
    return model


def file_size(path):
    with np.load(path) as z:
        payload = sum(z[k].nbytes for k in z.files)
    return Path(path).stat().st_size, payload


@torch.no_grad()
def held_out(model, batches, dev):
    """Per-batch loss, top-1 accuracy, and the loss of each quarter of the window."""
    per, acc, quarters = [], [], []
    for x, y in batches:
        xb, yb = x.to(dev), y.to(dev)
        out = model(xb)
        logits = out[0] if isinstance(out, tuple) else out
        per.append(float(model.loss(logits, yb)))
        acc.append(float((logits.argmax(-1) == yb).float().mean()))
        t = yb.shape[1] // 4
        quarters.append(
            [float(model.loss(logits[:, i * t : (i + 1) * t], yb[:, i * t : (i + 1) * t])) for i in range(4)]
        )
    return per, statistics.fmean(acc), [statistics.fmean(q[i] for q in quarters) for i in range(4)]


def generated(model, sp, human, dev, new_tokens=140):
    """Greedy continuations of the same human prompts the coherence harness uses."""
    texts = []
    for story in human[1:]:
        prompt = " ".join(story.split()[:6])
        idx = torch.tensor([sp.encode(prompt, out_type=int)], device=dev)
        texts.append(sp.decode(sample(model, idx, new_tokens, True)[0].tolist()))
    return texts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--batches", type=int, default=512)
    ap.add_argument("--stories", type=int, default=8)
    args = ap.parse_args(argv)

    tpb, ntok, nbytes = tokens_per_byte()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches = heldout_batches(SHARDS, args.batches, BATCH, SEQ)
    print(
        f"held-out: {args.batches * BATCH * SEQ:,} tokens = "
        f"{args.batches * BATCH * SEQ / tpb / 1e6:.1f} MB of text, {tpb:.6f} tokens/byte "
        f"({ntok:,} tokens / {nbytes:,} bytes)"
    )

    rows = []
    for path in args.files:
        m = load(path, dev)
        per, acc, quarters = held_out(m, batches, dev)
        nats = statistics.fmean(per)
        se = statistics.stdev(per) / math.sqrt(len(per))
        fbytes, payload = file_size(path)
        rows.append(
            {
                "file": Path(path).name,
                "mib": fbytes / 2**20,
                "payload_mib": payload / 2**20,
                "params": n_params(m),
                "bits_param": fbytes * 8 / n_params(m),
                "nats": nats,
                "se": se,
                "ppl": math.exp(nats),
                "bits_tok": nats / math.log(2),
                "bpb": nats / math.log(2) * tpb,
                "acc": acc,
                "q": quarters,
            }
        )
        print(
            f"  {Path(path).name}: nats {nats:.4f} +-{se:.4f}  top1 {acc:.3%}  "
            f"quarters {['%.3f' % q for q in quarters]}",
            flush=True,
        )

    print()
    print(
        f"{'artifact':<24}{'MiB':>7}{'bit/par':>8}{'nats':>8}{'ppl':>7}{'bit/tok':>9}"
        f"{'BPB':>8}{'top1':>8}{'q1':>7}{'q4':>7}"
    )
    for r in rows:
        print(
            f"{r['file']:<24}{r['mib']:>7.2f}{r['bits_param']:>8.3f}{r['nats']:>8.4f}{r['ppl']:>7.3f}"
            f"{r['bits_tok']:>9.4f}{r['bpb']:>8.4f}{r['acc']:>8.2%}{r['q'][0]:>7.3f}{r['q'][3]:>7.3f}"
        )

    # generation quality is a separate axis: a smaller artifact can lose it while losing little loss
    print()
    sp = spm.SentencePieceProcessor(model_file=TOKENIZER)
    human = human_sample(str(VALID_TEXT), args.stories)
    # same per-story definition the coherence harness records, so the numbers stay comparable to it
    print(f"{'artifact':<24}{'distinct3':>10}{'worst5':>8}{'words':>8}")
    for r, path in zip(rows, args.files, strict=True):
        texts = generated(load(path, dev), sp, human, dev)
        toks = [words(t) for t in texts]
        r["distinct3"] = statistics.fmean(distinct_n(t, 3) for t in toks)
        r["worst5"] = statistics.fmean(max_repeat(t, 5) for t in toks)
        print(f"{r['file']:<24}{r['distinct3']:>10.3f}{r['worst5']:>8.1f}"
              f"{sum(len(t) for t in toks):>8d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
