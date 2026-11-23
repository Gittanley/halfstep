"""Two exact properties of the Fisher bound. The empirical claims (quantisation priced to ~15%, coherent
directions underpriced 17x on a real model) are measurements in bench/hess_bound.py, not testable on a
toy model that has not converged - checked before writing this: an untrained linear toy gives 0.12x and
2.15x, neither reproducing the artifact's regime.
"""

import torch

from bench.hess_bound import fisher_diag, predict


class _One(torch.nn.Module):
    """loss == w, so dloss/dw == 1 exactly and the Fisher diagonal has a closed form."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(3))

    def forward(self, x):
        return x

    def loss(self, out, _target):
        return self.w.sum()


def test_fisher_carries_the_per_token_factor():
    model = _One()
    batches = [(torch.zeros(1), torch.zeros(1))] * 4
    h = fisher_diag(model, batches, "cpu", n_tok=4096)
    assert torch.equal(h["w"], torch.full((3,), 4096.0)), h["w"]


def test_predict_is_half_the_weighted_square():
    h = {"a": torch.tensor([1.0, 2.0, 4.0]), "b": torch.tensor([8.0])}
    deltas = {"a": torch.tensor([1.0, 0.5, 0.25]), "b": torch.tensor([0.5])}
    got = predict(h, deltas)
    want = 0.5 * (1.0 + 2.0 * 0.25 + 4.0 * 0.0625 + 8.0 * 0.25)
    assert abs(got - want) < 1e-12, (got, want)
