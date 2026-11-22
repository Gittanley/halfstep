"""Multi-token prediction: one extra block, trained on t+2, dropped at export."""
import numpy as np
import torch

from trainer.configs import LADDER, get
from trainer.export import load_compressed, save_compressed
from trainer.model import Block, TinyLM


def test_mtp_adds_exactly_one_block_and_no_artifact_bytes(tmp_path):
    rung = {r.name: r for r in LADDER}["micro"]
    base = TinyLM(rung.model)
    mtp = TinyLM(dataclasses_replace(rung.model, mtp=0.3))
    one = sum(p.numel() for p in Block(rung.model).parameters())
    assert sum(p.numel() for p in mtp.parameters()) - sum(p.numel() for p in base.parameters()) == one
    save_compressed(base, str(tmp_path / "base.npz"))
    save_compressed(mtp, str(tmp_path / "mtp.npz"))
    payload = [sum(z[k].nbytes for k in z.files) for z in
               (np.load(tmp_path / "base.npz"), np.load(tmp_path / "mtp.npz"))]
    assert payload[0] == payload[1]
    back = TinyLM(rung.model)
    load_compressed(str(tmp_path / "mtp.npz"), back)
    assert back.lnf.weight.sum().item() == mtp.lnf.weight.sum().item()


def dataclasses_replace(cfg, **kw):
    import dataclasses

    return dataclasses.replace(cfg, **kw)


def test_mtp_block_gets_gradient_and_does_not_leak_across_forwards():
    cfg = dataclasses_replace(get("tiny").model, mtp=0.3)
    model = TinyLM(cfg)
    idx = torch.randint(0, cfg.vocab, (2, 16))
    loss = model.loss(model(idx), idx)
    assert model.mtp.w1.weight.grad is None  # nothing was backwarded yet
    loss.backward()
    g = model.mtp.w1.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    assert model._mtp_h is None  # the graph is released after the loss
    model.zero_grad()
    model.loss(model(idx), idx).backward()
    assert torch.isfinite(model.mtp.w1.weight.grad).all()
