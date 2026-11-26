import torch

from bench.refit_codes import random_flips, ranked_flips, ternary_codes


def test_codes_and_gamma_reconstruct_a_sparse_row():
    # What the artifact stores: gamma already carries the row mean, zeros included, so the same row
    # has one nonzero code in three. Recovering codes from the weight must not move them.
    w = torch.tensor([[-2.0, 0.0, 0.0], [1.5, -1.5, 1.5]])
    code, gamma = ternary_codes(w)
    assert torch.equal(code, torch.tensor([[-1, 0, 0], [1, -1, 1]], dtype=code.dtype))
    assert torch.allclose(gamma * code.float(), w, atol=1e-6)


def test_ranked_flips_orders_the_budget_by_gradient_and_moves_against_it():
    code = torch.zeros(1, 8, dtype=torch.int8)
    g = torch.zeros(1, 8)
    g[0, 3] = 5.0
    g[0, 6] = -7.0
    delta, rank = ranked_flips(g, code)
    assert int((rank < 2).sum()) == 2
    top = (rank < 2).nonzero()[:, 1]
    assert set(top.tolist()) == {3, 6}
    assert delta[0, 3].item() == -1  # move against a positive gradient
    assert delta[0, 6].item() == 1
    assert set((code + delta).clamp_(-1, 1).flatten().tolist()) <= {-1, 0, 1}


def test_a_code_already_at_the_improving_sign_is_not_counted_as_movable():
    code = torch.tensor([[-1, 0, 0, 0]], dtype=torch.int8)
    g = torch.tensor([[9.0, 0.1, 0.0, 0.0]])  # entry 0 already sits at the improving sign -1
    delta, rank = ranked_flips(g, code)
    assert delta[0, 0].item() == 0
    # A zero gradient makes every untouched entry indistinguishable, so the budget may land anywhere
    # else, but it never lands on the entry that cannot move.
    assert rank[0, 0].item() > 0


def test_random_flips_change_exactly_k_codes_per_row():
    code = torch.zeros(3, 10, dtype=torch.int8)
    gen = torch.Generator().manual_seed(0)
    delta, rank = random_flips(code, 2, gen)
    assert int((delta != 0).sum()) == 6  # k distinct entries per row, and no zero sign
    assert set(delta[delta != 0].flatten().tolist()) <= {-1, 1}
    assert int((rank < 2).sum()) == 6
