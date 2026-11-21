"""bench/near_dup_rate.py -- how many TinyStories documents are near-duplicates, at what threshold.

CPU only, sampled, no GPU. Exact dedup is already applied to the file measured here, so every number
is the marginal cost/gain of removing near-duplicates on top of it.

Method: 5-word shingles, bottom-8 hashes per doc as an LSH sketch, candidate pairs from shared sketch
hashes, then exact Jaccard on the stored shingle sets. Greedy: a doc is dropped when it matches an
already-kept doc at or above the threshold.

Reading: a high removal rate is not automatically good. TinyStories is formulaic by design, so a loose
threshold deletes legitimate variation, and the held-out split cannot see that loss because it keeps the
original distribution.
"""
import argparse
import statistics

from bench.dedup import iter_docs, shingle_set


def scan(path, threshold, stride, cap, m):
    """Returns (sampled docs, removed docs, removed bytes, total bytes, kept word counts)."""
    sigs = {}
    buckets = {}
    shingles = {}
    removed = set()
    total_bytes = 0
    removed_bytes = 0
    kept_words = []
    sampled = 0

    for doc_id, text in enumerate(iter_docs(path, stride=stride)):
        # iter_docs applies the stride itself, so doc_id is already the sample index
        sampled += 1
        total_bytes += len(text)
        sh = shingle_set(text, k=5, cap=cap)
        sig = tuple(sorted(sh)[:m])
        if not sh or not sig:
            continue
        hit = False
        cands = set()
        for h in sig:
            for other in buckets.get(h, ()):
                cands.add(other)
        for other in cands:
            a = shingles[other]
            union = len(a | sh)
            if union and len(a & sh) / union >= threshold:
                hit = True
                break
        if hit:
            removed.add(doc_id)
            removed_bytes += len(text)
            continue
        shingles[doc_id] = sh
        sigs[doc_id] = sig
        kept_words.append(len(text.split()))
        for h in sig:
            buckets.setdefault(h, []).append(doc_id)

    return sampled, len(removed), removed_bytes, total_bytes, kept_words


def report(path, thresholds, stride, cap, m):
    for threshold in thresholds:
        sampled, removed, removed_bytes, total_bytes, kept_words = scan(path, threshold, stride, cap, m)
        share_docs = removed / sampled if sampled else 0.0
        share_bytes = removed_bytes / total_bytes if total_bytes else 0.0
        median_words = statistics.median(kept_words) if kept_words else 0
        print("threshold %.2f  docs %d  removed %.1f%% of docs  %.1f%% of bytes  median kept doc %d words"
              % (threshold, sampled, 100 * share_docs, 100 * share_bytes, median_words))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/tinystories/TinyStories-train-dedup.txt")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--cap", type=int, default=128)
    ap.add_argument("--m", type=int, default=8)
    a = ap.parse_args(argv)
    report(a.corpus, (0.9, 0.8), a.stride, a.cap, a.m)


if __name__ == "__main__":
    main()
