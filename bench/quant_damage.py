"""Price of one quantisation error: forward MSE of the embedding vs the nats it costs.

Recorded post-hoc (docs/MEASURED.md, "Compressing the tables"): the shipped model re-quantised at 8/4/3/2
bits scores exactly the same val at 8 bits, +0.0120 / +0.0759 / +2.9009 nats at 4/3/2. Those were run
through the real file format. This tool measures the *forward* error the same quantiser makes on the same
weights, on the checkpoint the artifact was exported from, so the two can be put side by side:

    scale = max|w_row| / (2^(bits-1) - 1),  q = round(w / scale),  err = w - clip(q) * scale,

and asks whether the nats follow a fixed function of the relative MSE. If they do, one number predicts what
any later width costs without training, which is a price table row rather than a fit.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from trainer.configs import get
from trainer.model import TinyLM

MEASURED_DELTA = {8: -0.0001, 4: 0.0120, 3: 0.0759, 2: 2.9009}


def quantise(w, bits):
    top = 2 ** (bits - 1) - 1
    scale = np.abs(w).max(axis=1, keepdims=True) / top
    scale[scale == 0] = 1.0
    return np.round(w / scale).clip(-top, top) * scale


def stats(w, bits):
    err = w - quantise(w, bits)
    mse = float((err**2).mean())
    sig = float((w**2).mean())
    return mse, mse / sig, 10.0 * math.log10(sig / mse)


def main():
    sd = torch.load("ck.pt-090000.pt", map_location="cpu", weights_only=False)
    model = TinyLM(get("reference").model)
    model.load_state_dict(sd["model"])
    w = model.emb.weight.detach().cpu().numpy().astype(np.float64)
    print("embedding %r, %.2f MiB fp32" % (tuple(w.shape), w.nbytes / 2**20))
    print("| bits | rel MSE | SNR dB | nats (recorded) | nats/relMSE |")
    rows = []
    for bits in (8, 4, 3, 2):
        mse, rel, snr = stats(w, bits)
        d = MEASURED_DELTA[bits]
        rows.append((bits, rel, snr, d))
        print("| %d | %.3e | %.1f | %+.4f | %.1f |" % (bits, rel, snr, d, d / rel))
    # does nats follow SNR in dB (a straight line) or a power of rel MSE?
    s = [(snr, d) for _, _, snr, d in rows]
    for a, b in ((s[0], s[1]), (s[1], s[2]), (s[2], s[3])):
        print("   slope nats/dB between %.1f and %.1f dB: %.4f" % (a[0], b[0], (b[1] - a[1]) / (b[0] - a[0])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
