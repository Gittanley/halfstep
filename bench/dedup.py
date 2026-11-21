"""bench/dedup.py -- exact and near-duplicate detection for a story corpus.

Why this exists: an exact duplicate is a wasted gradient step, and deciding that needs no
model. A near duplicate is a judgement call about how much template repetition the corpus
should keep, and that decision needs a threshold rather than an opinion.

Exact: md5 of the doc, plus a normalised variant (casefold + whitespace collapsed) so that
formatting-only differences are also caught.

Near: bottom-k Jaccard sketch over word k-shingles. Each doc keeps its m smallest 32-bit
shingle hashes; two docs sharing at least one bottom hash become candidates, and candidates
are verified with the exact Jaccard of their full shingle sets. This is O(n) per doc and
needs no index build. The shared-bucket step finds a pair with Jaccard J at roughly
1 - (1 - J)^m, so at m=8 and J=0.8 detection probability is ~0.99999.

Caveat recorded rather than hidden: shingles are capped at `cap` per doc (stories are ~200
words, so ~196 shingles; long docs are truncated). The cap applies to every doc equally, so
it biases the Jaccard estimate the same way for all pairs rather than favouring some.
"""
import hashlib
import re
import zlib

SEP = b"<|endoftext|>"
WORD = re.compile(r"[a-z']+")


def iter_docs(path, chunk_bytes=64 << 20, limit=None, stride=1):
    """Stream documents without loading a 1.9 GB file into RAM. `stride` takes every Nth
    doc, which gives a reproducible sample spread across the whole file rather than a
    head-only sample."""
    buf = b""
    seen = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(SEP)
            buf = parts.pop()
            for p in parts:
                text = p.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                if seen % stride == 0:
                    yield text
                seen += 1
                if limit is not None and seen >= limit:
                    return
        tail = buf.decode("utf-8", errors="ignore").strip()
        if tail and (limit is None or seen < limit):
            yield tail


def norm(text):
    return " ".join(text.casefold().split())


def doc_hash(text, normalised=False):
    blob = (norm(text) if normalised else text).encode("utf-8")
    return hashlib.md5(blob).hexdigest()


def words(text):
    return WORD.findall(text.casefold())


def shingle_set(text, k=5, cap=256):
    w = words(text)
    if len(w) < k:
        return frozenset([zlib.crc32(" ".join(w).encode())]) if w else frozenset()
    return frozenset(zlib.crc32(" ".join(w[i:i + k]).encode())
                      for i in range(min(len(w) - k + 1, cap)))


def bottom_k(text, k=5, m=8, cap=256):
    """The m smallest shingle hashes: a Jaccard sketch, not a shingle set."""
    s = shingle_set(text, k=k, cap=cap)
    return tuple(sorted(s)[:m])


def exact_dedup(path, limit=None):
    """Returns (unique_docs, total_docs, removed_docs, removed_token_fraction)."""
    total = 0
    removed = 0
    seen_bytes = 0
    removed_bytes = 0
    seen = set()
    for text in iter_docs(path, limit=limit):
        total += 1
        h = doc_hash(text)
        if h in seen:
            removed += 1
            removed_bytes += len(text)
        else:
            seen.add(h)
        seen_bytes += len(text)
    return len(seen), total, removed, (removed_bytes / seen_bytes) if seen_bytes else 0.0


def near_dup_scan(path, k=5, m=8, cap=256, threshold=0.8, limit=None, stride=1):
    """Returns candidate pairs, verified pairs at `threshold`, and the number of docs
    involved. Buckets are exact-match on each bottom hash, which is what makes this cheap."""
    buckets = {}
    sigs = {}
    for i, text in enumerate(iter_docs(path, limit=limit, stride=stride)):
        sig = bottom_k(text, k=k, m=m, cap=cap)
        if not sig:
            continue
        sigs[i] = sig
        for h in sig:
            buckets.setdefault(h, []).append(i)
    cand = set()
    for docs in buckets.values():
        if len(docs) < 2:
            continue
        for a in range(len(docs)):
            for b in range(a + 1, len(docs)):
                cand.add((docs[a], docs[b]))
    verified = []
    involved = set()
    cache = {}
    for a, b in cand:
        for d in (a, b):
            if d not in cache:
                cache[d] = shingle_set(iter_doc(path, d), k=k, cap=cap)
        sa, sb = cache[a], cache[b]
        if not sa or not sb:
            continue
        j = len(sa & sb) / len(sa | sb)
        if j >= threshold:
            verified.append((a, b, j))
            involved.update((a, b))
    return {"docs": len(sigs), "candidates": len(cand), "pairs": len(verified),
            "docs_involved": len(involved), "threshold": threshold}


def iter_doc(path, index, stride=1):
    for i, text in enumerate(iter_docs(path, stride=stride)):
        if i == index:
            return text
    return ""


def dist_stats(path, limit=None):
    n_docs = n_tokens = 0
    vocab = set()
    for text in iter_docs(path, limit=limit):
        w = words(text)
        n_docs += 1
        n_tokens += len(w)
        vocab.update(w)
    return {"docs": n_docs, "tokens": n_tokens, "vocab": len(vocab),
            "type_token_ratio": (len(vocab) / n_tokens) if n_tokens else 0.0}


def bucket_report(path, k=5, m=8, cap=256, limit=None, stride=1, sample_buckets=10):
    """How much of the corpus shares its bottom-k sketch with other docs.

    The largest buckets are the informative part: a shingle inside thousands of docs is a
    reused template, not a duplicated story. Reporting them separately prevents the two from
    being conflated in one "duplicate rate" number."""
    buckets = {}
    n = 0
    for i, text in enumerate(iter_docs(path, limit=limit, stride=stride)):
        sig = bottom_k(text, k=k, m=m, cap=cap)
        if not sig:
            continue
        n += 1
        for h in sig:
            buckets.setdefault(h, set()).add(i)
    sizes = sorted((len(v) for v in buckets.values()), reverse=True)
    shared = set()
    for v in buckets.values():
        if len(v) > 1:
            shared.update(v)
    return {"docs": n,
            "buckets": len(buckets),
            "docs_sharing_any_shingle": len(shared),
            "share_fraction": len(shared) / n if n else 0.0,
            "largest_buckets": sizes[:sample_buckets],
            "buckets_gt_64": sum(1 for s in sizes if s > 64)}



def write_deduped(path, out_path, normalised=False):
    """Write the deduplicated corpus, preserving document order of first appearance."""
    seen = set()
    kept = 0
    total = 0
    bin_b = out_b = 0
    with open(out_path, "wb") as g:
        for text in iter_docs(path):
            total += 1
            bin_b += len(text)
            h = doc_hash(text, normalised=normalised)
            if h in seen:
                continue
            seen.add(h)
            kept += 1
            out_b += len(text)
            g.write(text.encode("utf-8"))
            g.write(SEP)
    return {"docs_in": total, "docs_out": kept, "removed": total - kept,
            "bytes_in": bin_b, "bytes_out": out_b,
            "byte_fraction_kept": (out_b / bin_b) if bin_b else 0.0}


def exact_overlap(a_path, b_path):
    """Fraction of b documents that appear verbatim in a. This is LEAKAGE: if valid
    overlaps train, every held-out loss is optimistic and dedup can look harmful when it
    is only removing the leak."""
    a_hashes = {doc_hash(t) for t in iter_docs(a_path)}
    n = hit = 0
    for text in iter_docs(b_path):
        n += 1
        if doc_hash(text) in a_hashes:
            hit += 1
    return {"b_docs": n, "b_in_a": hit, "leak_fraction": (hit / n) if n else 0.0}


def decontaminate(train_path, valid_path, out_path):
    """Write valid minus any document that appears in train. Without this, a model trained
    on the unduplicated corpus sees each leaked story twice and scores BETTER on valid than
    a model trained on the deduplicated corpus - a pure artefact of the leak, which is the
    classic way deduplication gets wrongly blamed for a quality regression."""
    train_hashes = {doc_hash(t) for t in iter_docs(train_path)}
    n = kept = removed = 0
    with open(out_path, "wb") as g:
        for text in iter_docs(valid_path):
            n += 1
            if doc_hash(text) in train_hashes:
                removed += 1
                continue
            kept += 1
            g.write(text.encode("utf-8"))
            g.write(SEP)
    return {"valid_docs": n, "kept": kept, "removed": removed,
            "removed_fraction": (removed / n) if n else 0.0}
