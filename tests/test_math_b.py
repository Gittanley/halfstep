"""Class B claims: each one must reproduce its stated direction on a small input."""

from bench.math_b import m2_batch, m6_layernorm, m7_kv, m9_diversity


def test_the_batch_law_lands_within_one_bucket_of_the_measured_optimum():
    row = m2_batch()
    assert row["within_one_bucket"]
    assert row["predicted_from_early_noise"] in row["buckets"]


def test_the_kv_arithmetic_matches_the_formula():
    row = m7_kv(layers=8, hd=64, bits=16)
    assert row["bytes_per_token"]["2"] == 2 * 8 * 2 * 64 * 16 // 8
    assert row["bytes_per_token"]["8"] == 4 * row["bytes_per_token"]["2"]
    assert row["ratio"] > 1.0


def test_a_per_row_gain_does_not_compound_through_depth():
    row = m6_layernorm()
    assert row["verdict"] == "NO COMPOUNDING"
    assert row["scalar_scale_absorbed_max_diff"] < 1e-4
    assert row["compounding_ratio"] < 3.0


def test_a_corpus_with_one_structure_transfers_and_many_do_not():
    out = m9_diversity(n=120, seed=0, sizes=(1, 32), workers=2)
    assert out[1]["em"] > out[32]["em"] + 0.1
    assert out[1]["distinct"] == 1
