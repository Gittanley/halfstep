import torch

from bench.muon2 import COEFS, Muon2, newton_schulz
from bench.ns_batch import batched


def test_excluded_matrix_takes_the_adam_path():
    w = torch.nn.Parameter(torch.randn(16, 8))
    emb = torch.nn.Parameter(torch.randn(32, 8))
    w.grad = torch.randn_like(w)
    emb.grad = torch.randn_like(emb)
    opt = Muon2([w, emb], lr=0.01, exclude=[emb])
    opt.step()
    assert "u" in opt.state[w], "a plain matrix must be orthogonalised"
    assert "u" not in opt.state[emb] and "v" in opt.state[emb], "an excluded tensor must use Adam"


def test_batched_path_matches_the_per_matrix_path():
    torch.manual_seed(0)
    shapes = [(8, 8), (12, 8), (8, 8), (16, 8)]
    mats = [torch.randn(*s) for s in shapes]
    per = [newton_schulz(m, 4, "refit4") for m in mats]
    bat = batched(mats, 4, COEFS["refit4"])
    assert max(float((a - b).abs().max()) for a, b in zip(per, bat, strict=True)) < 1e-5


def test_optimizer_batched_branch_matches_the_plain_branch():
    torch.manual_seed(0)
    shapes = [(12, 8), (8, 8), (16, 8), (8, 8)]
    base = [torch.randn(*s) for s in shapes]
    a = [torch.nn.Parameter(w.clone()) for w in base]
    b = [torch.nn.Parameter(w.clone()) for w in base]
    oa = Muon2(a, lr=0.01, steps=4, coefs="refit4")
    ob = Muon2(b, lr=0.01, steps=4, coefs="refit4", batch_ns=True)
    grads = [torch.randn(*s) for s in shapes]
    for step in range(2):
        for p, g in zip(a, grads, strict=True):
            p.grad = (g + step * 0.1 * torch.randn_like(g)).clone()
        for p, g in zip(b, grads, strict=True):
            p.grad = (g + step * 0.1 * torch.randn_like(g)).clone()
        # identical gradients on both sides
        for p, q in zip(a, b, strict=True):
            q.grad = p.grad.clone()
        oa.step()
        ob.step()
    worst = max(float((p - q).abs().max()) for p, q in zip(a, b, strict=True))
    assert worst < 1e-5, worst
