"""Held-out loss of the reference model per export format, measured the way it must be deployed.

The model was trained with ternary weights and int8 activations in the forward pass (--qat acts), so
the fp32 masters are only meaningful through the quantiser: `apply_qat(model, "token")` reproduces the
training-time model, and evaluating bare masters gives a garbage loss (7.05 vs 1.49) because nothing
quantises them. Every arm below therefore includes the quantiser its format requires.

CPU-only weights are moved to CUDA for speed; no training state is touched.
Run: python -m bench.quant_eval_ref
"""
import numpy as np
import torch
import torch.nn.functional as F

from trainer.configs import get
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed, save_compressed
from trainer.loop import load_ckpt
from trainer.model import TinyLM
from trainer.qat import ActQuant, apply_qat
from trainer.quant import quantize_tensor

DEV = torch.device("cuda")


class Int8Linear(torch.nn.Module):
    """int8 weights dequantised once, with per-tensor or per-row scale, + optional int8 activations."""

    def __init__(self, lin, acts, per_row=False):
        super().__init__()
        w = lin.weight.detach().cpu().float().numpy()
        if per_row:
            scale = np.abs(w).max(axis=1, keepdims=True) / 127.0
            scale = np.maximum(scale, 1e-12)
            q = np.clip(np.round(w / scale), -127, 127)
            got = q.astype(np.float32) * scale
        else:
            q, s = quantize_tensor(w)
            got = q.astype(np.float32) * s
        self.weight = torch.nn.Parameter(torch.from_numpy(got))
        self.bias = lin.bias
        self.act = ActQuant(acts) if acts else None

    def forward(self, x):
        return F.linear(self.act(x) if self.act else x, self.weight, self.bias)


def wrap(model, maker):
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(module, name, maker(child))
    return model


def fresh():
    m = TinyLM(get("reference").model)
    load_ckpt("ck2.pt", m)
    return m



def int_n_rows(w, bits):
    """Symmetric per-row integer quantisation with one scale per row: the form an exporter would store."""
    top = 2 ** (bits - 1) - 1
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / top
    return (w / scale).round().clamp(-top, top) * scale


def shipped(path="model_ref_codes.npz"):
    """The artifact that actually deploys: packed codes, then reloaded into a plain model."""
    model = fresh()
    size = save_compressed(model, path)
    back = load_compressed(path, TinyLM(get("reference").model))
    return size, back


def main():
    batches = heldout_batches("data/shards_valid", 16, 8, 512)
    print("held-out: 16 batches x 8 x 512 = %d tokens" % sum(y.numel() for _, y in batches))
    print("%-34s %8s %9s" % ("arm", "val", "delta"))

    arms = [
        # apply_qat returns the number of replaced layers, so keep the model
        ("as trained: ternary w + int8 acts", lambda m: (apply_qat(m, "token"), m)[1]),
        ("ternary w + fp32 acts", lambda m: (apply_qat(m, None), m)[1]),
        ("int8 w per-tensor + int8 acts", lambda m: wrap(m, lambda lin: Int8Linear(lin, "token"))),
        ("int8 w per-row + int8 acts", lambda m: wrap(m, lambda lin: Int8Linear(lin, "token", True))),
        ("fp16 masters, no quantiser", lambda m: m),
    ]
    base = None
    for label, prepare in arms:
        model = prepare(fresh()).to(DEV)
        loss = eval_loss(model, batches, DEV)
        base = loss if base is None else base
        print("%-34s %8.4f %+9.4f" % (label, loss, loss - base))

    size, back = shipped()
    loss = eval_loss(back.to(DEV), batches, DEV)
    print("%-34s %8.4f %+9.4f   (%.2f MB on disk)"
          % ("shipped codes, reloaded plain", loss, loss - base, size / 2 ** 20))

    # The shipped form already holds the embedding at int8; these ask how much further it can go.
    # Each arm reloads, so the numbers are independent rather than cumulative.
    table_mb = back.emb.weight.numel() / 2 ** 20   # one int8 byte per entry
    pos_mb = back.pos.weight.numel() * 2 / 2 ** 20
    fresh_arms = [
        ("  embedding 4 bits", lambda m: m.emb.weight.copy_(int_n_rows(m.emb.weight, 4)),
         table_mb / 2),
        ("  embedding 3 bits", lambda m: m.emb.weight.copy_(int_n_rows(m.emb.weight, 3)),
         table_mb * 3 / 8),
        ("  embedding 2 bits", lambda m: m.emb.weight.copy_(int_n_rows(m.emb.weight, 2)),
         table_mb * 3 / 4),
        ("  positional int8", lambda m: m.pos.weight.copy_(int_n_rows(m.pos.weight, 8)), pos_mb / 2),
    ]
    for label, prep, saved in fresh_arms:
        reloaded = load_compressed("model_ref_codes.npz", TinyLM(get("reference").model)).to(DEV)
        with torch.no_grad():
            prep(reloaded)
        loss_n = eval_loss(reloaded, batches, DEV)
        print("%-34s %8.4f %+9.4f   (%.2f MB on disk)" % (label, loss_n, loss_n - base,
                                                          (size - saved * 2 ** 20) / 2 ** 20))

if __name__ == "__main__":
    main()
