"""The zoo MNIST blob must round-trip exactly: a packing bug is silent, because the classifier still answers."""

from __future__ import annotations

import numpy as np
import torch

from zoo.export_mnist import forward, load, pack_codes, quantise, save, unpack_codes
from zoo.mnist import Net


def test_codes_survive_two_bits():
    codes = np.array([[0, 1, -1, 1], [-1, 0, 0, -1], [1, 1, -1, 0]], np.int8)
    back = unpack_codes(pack_codes(codes), codes.shape)
    assert np.array_equal(back, codes), back


def test_a_saved_net_reloads_bit_for_bit(tmp_path):
    torch.manual_seed(3)
    model = Net(ternary=True, dead=0.7)
    with torch.no_grad():  # move the weights off their init so the codes are not all zero
        model.l1.w.normal_(0, 0.05)
        model.l2.w.normal_(0, 0.05)
        model.head.w.normal_(0, 0.05)
        model.l1.b.normal_(0, 0.02)
        model.l2.b.normal_(0, 0.02)
    x = np.random.default_rng(0).integers(0, 256, (5, 784), dtype=np.uint8)
    path = tmp_path / "blob.bin"
    save(model, (x, np.array([0, 1, 2, 3, 4], np.uint8)), path)
    blob = load(path)
    with torch.no_grad():
        ref = model(torch.from_numpy(blob["x"])).numpy()
    got = forward(blob, blob["x"])
    assert np.abs(ref - got).max() < 1e-4, "the packed blob does not reproduce the trained net"
    # The hidden biases are the ones an earlier format lost, which cost 0.34 of a logit and no accuracy.
    w, gamma = quantise(model.l1.w, model.l1.dead)
    assert np.abs(blob["w"][0] - w * gamma[:, None]).max() < 1e-6
