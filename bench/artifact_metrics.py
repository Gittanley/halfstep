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
import time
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


def speed(model, dev, batch=BATCH, seq=SEQ, iters=5):
    """Prefill throughput: tokens/s for one forward over a full window, median of `iters`.

    Runs on CPU by default: the GPU lane is usually busy training, and a contended timing is not a number.
    """
    x = torch.randint(0, 8192, (batch, seq), device=dev)
    with torch.no_grad():
        for _ in range(2):
            model(x)
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    return batch * seq / statistics.median(times), statistics.median(times) * 1e3


def fp32_mib(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20


def kv_bytes_per_token(cfg, n_kv=None) -> int:
    """fp32 bytes of K and V for one token: 2 tensors x depth x heads x head_dim x 4 B.

    `depth` and not `layers`: a depth-shared block is applied `depth` times and keeps one cache per pass
    (`trainer/model.py::new_cache`), so a 4-block depth-8 model holds twice the cache 4 blocks suggest.
    """
    heads = n_kv or cfg.n_kv or cfg.heads
    return 2 * (cfg.depth or cfg.layers) * heads * (cfg.d // cfg.heads) * 4


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--speed", action="store_true", help="also time a fp32 dequantised forward on CPU")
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
                "kv_tok": kv_bytes_per_token(m.cfg),
                "kv_win": kv_bytes_per_token(m.cfg) * SEQ,
                "kv_gqa2_win": kv_bytes_per_token(m.cfg, 2) * SEQ,
                "kv_ctx4096": kv_bytes_per_token(m.cfg) * 4096,
                "kv_share": kv_bytes_per_token(m.cfg) * SEQ / fbytes,
            }
        )
        if args.speed:
            cpu = TinyLM(get("reference").model)
            load_compressed(path, cpu)
            tok_s, ms = speed(cpu.eval(), torch.device("cpu"))
            rows[-1].update({"tok_s": tok_s, "fwd_ms": ms, "fp32_mib": fp32_mib(cpu)})
            print(f"  {Path(path).name}: cpu fp32 dequant forward {ms:.0f} ms/window = {tok_s:,.0f} tok/s", flush=True)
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

    print()
    print(f"{'artifact':<24}{'KV B/tok':>10}{'KV@512':>10}{'GQA2@512':>10}{'KV@4096':>10}{'KV/file':>9}")
    for r in rows:
        print(
            f"{r['file']:<24}{r['kv_tok']:>10,.0f}{r['kv_win'] / 2**10:>9.0f}K"
            f"{r['kv_gqa2_win'] / 2**10:>9.0f}K{r['kv_ctx4096'] / 2**20:>9.2f}M{r['kv_share']:>9.2f}"
        )

    # generation quality is a separate axis: a smaller artifact can lose it while losing little loss
    if args.stories < 1:  # a statistics.fmean over zero stories is an error, not an empty table
        return 0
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
