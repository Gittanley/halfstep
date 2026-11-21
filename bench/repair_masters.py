"""Can the fp32 masters be repaired by a cheap gain, without the ternary quantiser?

Training multiplied every Linear weight by remains-of-ternary_ste, whose per-row gamma damps RMS by
about a third. If that damping is the whole defect, a global scale on the Linear weights restores the
model. If it is not, the masters carry structure only the code+gamma pair reproduces.

Run: python -m bench.repair_masters
"""
import numpy as np
import torch

from trainer.configs import get
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import load_ckpt
from trainer.model import TinyLM
from trainer.q158 import quantize_ternary

DEV = torch.device("cuda")


def fresh():
    m = TinyLM(get("reference").model)
    load_ckpt("ck2.pt", m)
    return m


def linears(model):
    """Only nn.Linear weights. The tied embedding stays fp32 in training, so quantising it breaks the
    model: including it here scored 2.38 where the Linear-only ternary form scores 1.4595."""
    return [m.weight for m in model.modules() if isinstance(m, torch.nn.Linear)]


def main():
    batches = heldout_batches("data/shards_valid", 16, 8, 512)
    model = fresh().to(DEV)

    # What the ternary forward actually multiplies by, per row: mean|w| / |w| in the RMS sense.
    with torch.no_grad():
        ratios = []
        for p in linears(model):
            w = p.detach().cpu().float().numpy()
            gamma = np.abs(w).mean(axis=1, keepdims=True)
            ternary_power = (w.shape[1] * gamma ** 2 * (2 / 3)).sum()   # codes ~ 1/3 each of -1,0,+1
            ratios.append(float(np.sqrt(ternary_power / (w ** 2).sum())))
    print("ternary forward RMS / master RMS, mean over matrices: %.3f" % float(np.mean(ratios)))

    print("%-16s %8s" % ("global scale", "val"))
    best = (9e9, None)
    with torch.no_grad():
        originals = [p.detach().clone() for p in linears(model)]
        for alpha in (0.5, 0.6, 0.65, 0.7, 0.8, 1.0):
            for p, w0 in zip(linears(model), originals, strict=True):
                p.copy_(w0 * alpha)
            loss = eval_loss(model, batches, DEV)
            print("%-16.2f %8.4f" % (alpha, loss))
            best = min(best, (loss, alpha))

        # Per-row repair instead of one scalar: normalise each row, keep the fp32 shape.
        for p, w0 in zip(linears(model), originals, strict=True):
            w = w0.cpu().float().numpy()
            g = np.abs(w).mean(axis=1, keepdims=True)
            p.copy_(torch.from_numpy(w / np.maximum(g, 1e-12)).to(p.device))
        loss_row = eval_loss(model, batches, DEV)

        # And the honest baseline: the ternary codes that are actually trained.
        for p, w0 in zip(linears(model), originals, strict=True):
            q, g = quantize_ternary(w0.cpu().float().numpy())
            p.copy_(torch.from_numpy(q.astype(np.float32) * g[:, None]).to(p.device))
        loss_ter = eval_loss(model, batches, DEV)

    print("best global scale %.2f -> %.4f" % (best[1], best[0]))
    print("per-row normalise      -> %.4f" % loss_row)
    print("ternary codes          -> %.4f" % loss_ter)


if __name__ == "__main__":
    main()
