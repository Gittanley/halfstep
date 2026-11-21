
import pytest

from bench.dedup import bottom_k, dist_stats, exact_dedup, near_dup_scan, shingle_set

A = ("One day a little girl named Lily found a needle in her room and she wanted to share "
     "it with her mom so she could sew a button on her shirt.")
B = ("One day a little girl named Lily found a needle in her room and she wanted to share "
     "it with her dad so she could sew a button on her shirt.")
C = ("The big dog ran across the green field and jumped into the cold water of the lake while "
     "the birds sang loudly above the trees.")


def write(tmp_path, docs, name="c.txt"):
    p = tmp_path / name
    p.write_text("<|endoftext|>".join(docs), encoding="utf-8")
    return p


def test_exact_duplicates_are_counted(tmp_path):
    p = write(tmp_path, [A, A, B, C, A])
    unique, total, removed, frac = exact_dedup(p)
    assert (unique, total, removed) == (3, 5, 2)
    assert 0.3 < frac < 0.5


def test_distinct_docs_are_not_deduplicated(tmp_path):
    p = write(tmp_path, [A, B, C])
    assert exact_dedup(p)[2] == 0


def test_bottom_k_sketch_estimates_jaccard(tmp_path):
    sa, sb = shingle_set(A), shingle_set(B)
    exact = len(sa & sb) / len(sa | sb)
    ka, kb = set(bottom_k(A, m=32)), set(bottom_k(B, m=32))
    # One word swapped in a 31-word story costs 5 of 27 shingles, so J ~= 0.69.
    # This is why a 0.8 threshold is aggressive on short docs and 0.5-0.6 is the
    # range that means "template reused", not "duplicate".
    assert 0.6 < exact < 0.75
    assert ka & kb, "shares bottom hashes at high Jaccard"
    est = len(ka & kb) / len(ka | kb)
    assert abs(est - exact) < 0.35


def test_near_dup_scan_separates_the_pair_from_the_outlier(tmp_path):
    p = write(tmp_path, [A, B, C])
    r = near_dup_scan(p, threshold=0.6)
    assert r["pairs"] == 1 and r["docs_involved"] == 2


def test_near_dup_scan_flags_nothing_on_unrelated_docs(tmp_path):
    p = write(tmp_path, [A, C])
    assert near_dup_scan(p, threshold=0.6)["pairs"] == 0


def test_dist_stats_counts_types_and_tokens(tmp_path):
    p = write(tmp_path, [A, C])
    s = dist_stats(p)
    assert s["docs"] == 2
    assert s["vocab"] < s["tokens"]
    assert 0 < s["type_token_ratio"] < 1


def test_write_deduped_keeps_first_appearance_order(tmp_path):
    from bench.dedup import iter_docs, write_deduped
    p = write(tmp_path, [A, A, B, C, B])
    out = tmp_path / "out.txt"
    r = write_deduped(p, out)
    assert r["docs_in"] == 5 and r["docs_out"] == 3 and r["removed"] == 2
    kept = list(iter_docs(out))
    assert kept == [A, B, C]


def test_exact_overlap_detects_validation_leakage(tmp_path):
    from bench.dedup import exact_overlap
    train = write(tmp_path, [A, B], name="train.txt")
    valid = write(tmp_path, [B, C, C], name="valid.txt")
    r = exact_overlap(train, valid)
    assert r["b_docs"] == 3 and r["b_in_a"] == 1
    assert r["leak_fraction"] == pytest.approx(1 / 3)


def test_decontaminate_removes_only_leaked_docs(tmp_path):
    from bench.dedup import decontaminate, iter_docs
    train = write(tmp_path, [A, B], name="tr.txt")
    valid = write(tmp_path, [B, C], name="va.txt")
    out = tmp_path / "vc.txt"
    r = decontaminate(train, valid, out)
    assert r == {"valid_docs": 2, "kept": 1, "removed": 1, "removed_fraction": 0.5}
    assert list(iter_docs(out)) == [C]
