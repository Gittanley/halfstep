"""The math testbed must compute the model's own function, or every variant it prices is fiction.

Pinned against `trainer.model.TinyLM` on identical weights in float64: if the forward here drifts from
the real one, this test fails before any arithmetic claim is believed.
"""

import numpy as np
import torch

from bench.mathlab import SHAPES, forward, init_params
from trainer.model import ModelCfg, TinyLM


def _load(p, model):
    sd = model.state_dict()
    sd["emb.weight"] = torch.tensor(p["emb"])
    sd["pos.weight"] = torch.tensor(p["pos"])
    sd["lnf.weight"] = torch.tensor(p["lnf"][0])
    sd["lnf.bias"] = torch.tensor(p["lnf"][1])
    for i, blk in enumerate(p["blocks"]):
        sd[f"blocks.{i}.ln1.weight"] = torch.tensor(blk["ln1"][0])
        sd[f"blocks.{i}.ln1.bias"] = torch.tensor(blk["ln1"][1])
        sd[f"blocks.{i}.ln2.weight"] = torch.tensor(blk["ln2"][0])
        sd[f"blocks.{i}.ln2.bias"] = torch.tensor(blk["ln2"][1])
        for name in ("qkv", "proj", "w1", "w2"):
            sd[f"blocks.{i}.{name}.weight"] = torch.tensor(blk[name])
    model.load_state_dict(sd)


def test_testbed_forward_matches_the_real_model_in_float64():
    p = init_params(seed=3)
    cfg = ModelCfg(**SHAPES, tied=True)
    model = TinyLM(cfg).double()
    _load(p, model)
    idx = np.random.default_rng(1).integers(0, SHAPES["vocab"], (2, SHAPES["ctx"]))
    with torch.no_grad():
        want = model(torch.from_numpy(idx)).numpy()
    got, _ = forward(p, idx)
    assert np.abs(got - want).max() < 1e-9, np.abs(got - want).max()


def test_a_constant_softmax_shift_is_exact_until_the_range_runs_out():
    p = init_params(seed=4)
    idx = np.random.default_rng(2).integers(0, SHAPES["vocab"], (1, SHAPES["ctx"]))
    ref, _ = forward(p, idx, softmax="max")
    static, _ = forward(p, idx, softmax="static")
    assert np.abs(static - ref).max() < 1e-12
