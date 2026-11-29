"""How much does the bump-mass estimate (`p`) vary, and does one global amplitude `a` put any tensor at risk?

`trainer/gctrl.py::live_mass` reads every wrapped 2-D weight with rows strided (`w[::4]`) and averages
one `p` over all tensors; `GCtrl.amplitude` then sets a SINGLE `a` for the whole model. Two questions
follow, and both are arithmetic on the shipped checkpoint:

1. Is the strided estimate of `p` accurate enough? Measured against the full read on `ck.pt-090000.pt`.
2. With one global `a` chosen from the mean `p`, what is the spread of the per-tensor amplification `G`,
   and does any tensor exceed `G_MAX` (the cliff the controller exists to avoid)?

    python -m bench.mass_spread            # CPU, ~10 s, reads ck.pt-090000.pt
"""

from __future__ import annotations

import sys

import torch

from trainer import gctrl
from trainer.configs import get
from trainer.model import TinyLM
from trainer.qat import apply_qat


def tensor_masses(model, rows=1, s=gctrl.S_DEFAULT, t=gctrl.T):
    """(name, p_tensor) for every wrapped 2-D weight, exactly as `live_mass` computes it."""
    out = []
    for name, m in model.named_modules():
        b = getattr(m, "boundary", None)
        w = getattr(m, "weight", None)
        if b is None or not isinstance(w, torch.nn.Parameter) or w.dim() != 2:
            continue
        out.append((name or "<root>", gctrl.bump_mass(w[::rows], s=b[1] if len(b) > 1 else s, t=t)))
    return out


def load(path="ck.pt-090000.pt"):
    """The checkpoint stores weights and a TrainCfg dict; the model shape is the reference rung's."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    model = TinyLM(get("reference").model)
    model.load_state_dict(sd["model"])
    apply_qat(model, acts="tensor", boundary=(gctrl.A_MAX, gctrl.S_DEFAULT, gctrl.T))
    return model


def check(path="ck.pt-090000.pt", rows=4):
    model = load(path)
    full = tensor_masses(model, rows=1)
    strided = dict(tensor_masses(model, rows=rows))
    p_full = sum(p for _, p in full) / len(full)
    p_strided = sum(p for _, p in full if strided.get(_, p)) / len(full)  # same average, strided inputs
    p_strided = sum(strided.values()) / len(strided)
    print(
        "%d wrapped tensors, p full %.5f, p strided 1/%d %.5f (error %+.5f)"
        % (len(full), p_full, rows, p_strided, p_strided - p_full)
    )

    ctrl = gctrl.GCtrl()
    a = ctrl.amplitude(p_strided)
    gs = [(name, gctrl.g_of(a, p)) for name, p in full]
    gs.sort(key=lambda kv: kv[1])
    lo, hi = gs[0], gs[-1]
    print(
        "global a %.4f at p %.5f -> G %.3f..%.3f across tensors (g_max %.1f)"
        % (a, p_strided, lo[1], hi[1], gctrl.G_MAX)
    )
    print("  min G tensor %s, max G tensor %s" % (lo[0], hi[0]))
    over = [kv for kv in gs if kv[1] > gctrl.G_MAX]
    print("%d of %d tensors exceed G_MAX at that global a" % (len(over), len(gs)))

    # what a per-tensor cap would cost: the single a that keeps every tensor inside the band
    a_cap = min((ctrl.amplitude(p) for _, p in full), default=a)
    print(
        "per-tensor-capped a %.4f (%.1f%% lower) -> G %.3f..%.3f"
        % (
            a_cap,
            100 * (1 - a_cap / a),
            min(gctrl.g_of(a_cap, p) for _, p in full),
            max(gctrl.g_of(a_cap, p) for _, p in full),
        )
    )
    ok = abs(p_strided - p_full) < 5e-4 and not over
    print(
        "VERDICT %s: strided p is %s, %d tensors outside the band"
        % ("PASS" if ok else "FAIL", "exact enough" if abs(p_strided - p_full) < 5e-4 else "biased", len(over))
    )
    return ok


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
