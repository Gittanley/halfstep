import torch

from bench.kv_rank import rank_for, truncate


def test_full_rank_truncation_is_the_identity():
    x = torch.randn(1, 64, 16)
    assert float((truncate(x, 16) - x).norm() / x.norm()) < 1e-5


def test_a_rank_one_matrix_needs_one_direction_and_the_rank_is_monotone():
    u, v = torch.randn(32, 1), torch.randn(1, 16)
    sv = torch.linalg.svdvals(u @ v)
    assert rank_for(sv, 0.99).item() == 1
    # never more directions than there are: a cumulative sum can reach 1.0 before the last one
    assert rank_for(sv, 0.95).item() <= rank_for(sv, 0.999).item() <= 16
