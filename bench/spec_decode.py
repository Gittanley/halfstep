"""bench/spec_decode.py -- speculative decoding with a prompt-lookup draft, measured on the real artifact.

The model is launch bound (MATH 1.31c): a forward over one token costs the same as a forward over eight, so
the only way to make generation faster is to produce MORE THAN ONE TOKEN PER FORWARD. Speculative decoding
does exactly that: a cheap draft proposes k tokens, one batched forward verifies all k, and the longest
agreeing prefix is kept (plus one correction token, which is always right).

Draft = prompt lookup (no draft model, no extra parameters): take the last `n` context tokens, find their
most recent earlier occurrence in the same sequence, propose the `k` tokens that followed it. Natural text
and any repetitive output give a high acceptance rate for free; on random tokens it accepts nothing and the
loop degenerates to plain decoding, which is why the tool reports the acceptance rate rather than assuming it.

Run: python -m bench.spec_decode --steps 32 --ngram 3 --draft 6
"""

import argparse
import time

import torch

from trainer.configs import get
from trainer.export import load_compressed
from trainer.model import TinyLM


def lookup_draft(seq, n, k):
    """Tokens that followed the most recent earlier occurrence of the last `n` tokens, or []."""
    if len(seq) < n + 1:
        return []
    tail = seq[-n:]
    for start in range(len(seq) - n - 1, -1, -1):
        if seq[start : start + n] == tail:
            return seq[start + n : start + n + k]
    return []


@torch.no_grad()
def plain(model, ids, steps):
    total = 0.0
    seq = ids[0].tolist()
    cache = model.new_cache(1)
    logits = model.forward_cached_static(ids[:, :1], cache, 0)
    for p in range(1, ids.shape[1]):
        logits = model.forward_cached_static(ids[:, p : p + 1], cache, p)
    pos = ids.shape[1]
    out = []
    t0 = time.perf_counter()
    for _ in range(steps):
        pick = int(logits[0, -1].argmax())
        out.append(pick)
        seq.append(pick)
        logits = model.forward_cached_static(torch.tensor([[pick]]), cache, pos)
        pos += 1
    total = time.perf_counter() - t0
    return out, total, steps


@torch.no_grad()
def speculative(model, ids, steps, n, k):
    """Verify a k-token draft with ONE forward, keep the longest matching prefix plus one token."""
    seq = ids[0].tolist()
    cache = model.new_cache(1)
    logits = model.forward_cached_static(ids[:, :1], cache, 0)
    for p in range(1, ids.shape[1]):
        logits = model.forward_cached_static(ids[:, p : p + 1], cache, p)
    pos = ids.shape[1]
    out = []
    accepted = proposed = 0
    t0 = time.perf_counter()
    while len(out) < steps:
        draft = lookup_draft(seq, n, k)
        room = steps - len(out)
        draft = draft[:room]
        if not draft:
            pick = int(logits[0, -1].argmax())
            out.append(pick)
            seq.append(pick)
            logits = model.forward_cached_static(torch.tensor([[pick]]), cache, pos)
            pos += 1
            continue
        # one forward over prompt-context + draft: logits[i] predicts token i+1 of the draft block
        chunk = torch.tensor([draft])
        vlog = model.forward_cached_chunk(chunk, cache, pos)
        proposed += len(draft)
        # the first draft token comes from the step BEFORE the chunk, so its logit is the cached one
        agree = 0
        while agree < len(draft):
            pred = int((logits[0, -1] if agree == 0 else vlog[0, agree - 1]).argmax())
            if pred != draft[agree]:
                break
            agree += 1
        accepted += agree
        keep = draft[:agree]
        fix = int((logits[0, -1] if agree == 0 else vlog[0, agree - 1]).argmax())
        out.extend(keep)
        out.append(fix)
        seq.extend(keep)
        seq.append(fix)
        pos += agree + 1
        logits = vlog[:, agree : agree + 1] if agree < vlog.shape[1] else vlog[:, -1:]
        # a rejected draft left stale kv in the buffer: the positions it wrote are simply overwritten next
    total = time.perf_counter() - t0
    return out[:steps], total, accepted, proposed


def rate(n_tokens, secs):
    return n_tokens / secs if secs > 0 else float("inf")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--file", default="model_ref_codes.npz")
    ap.add_argument("--rung", default="reference")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--ngram", type=int, default=3)
    ap.add_argument("--draft", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    model = TinyLM(get(args.rung).model)
    load_compressed(args.file, model)
    model.to(dev).eval()

    ids = torch.tensor([[7, 120, 43, 9, 77, 15, 3, 21, 44, 8, 5, 12, 90, 61, 2, 33]], device=dev)
    seq, secs, n = plain(model, ids, args.steps)
    base = rate(len(seq), secs)
    print("plain        %6.2f s  %d tokens  %7.2f tok/s" % (secs, len(seq), base))

    out, secs, acc, prop = speculative(model, ids, args.steps, args.ngram, args.draft)
    spec = rate(len(out), secs)
    acc_rate = acc / prop if prop else 0.0
    same = out == seq
    print(
        "speculative  %6.2f s  %d tokens  %7.2f tok/s  accepted %d/%d (%.0f%%)"
        % (secs, len(out), spec, acc, prop, 100 * acc_rate)
    )
    print("speedup %.2fx   identical to plain: %s" % (spec / base, same))
    if not same:
        print("  plain %r" % (seq[:16],))
        print("  spec  %r" % (out[:16],))
    ok = spec > base and same
    print(
        "VERDICT %s: %.2fx with a prompt-lookup draft at accept rate %.0f%%"
        % ("PASS" if ok else "FAIL", spec / base, 100 * acc_rate)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
