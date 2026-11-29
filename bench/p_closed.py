"""Closed forms for the bump mass: can p be computed without an exp over every weight?

The controller needs p = E[g] per wrapped tensor and `gctrl.live_mass` pays for a strided exp pass. Two
candidates, both exact integrals of `g` against an assumed row density of r = |w| / gamma:

  uniform on [0, R]:      p = (s*sqrt(pi)/(2R)) (erf((R - t)/s) + erf(t/s))
  half-normal, scale sig: two Gaussians multiply, so p = c e^k sqrt(pi/A)/2 (1 + erf(mu sqrt(A)))

This tool measures both against the model's own `bump_mass` on every wrapped row, at init and on the 90k
checkpoint. It exists to answer one question: is p predictable from cheap row statistics, or does it need
the full weight pass?
"""

from __future__ import annotations

import math

import torch

from trainer import gctrl
from trainer.configs import get
from trainer.model import TinyLM
from trainer.qat import apply_qat


def p_uniform(R, t=gctrl.T, s=gctrl.S_DEFAULT):
    return s * math.sqrt(math.pi) / (2.0 * R) * (math.erf((R - t) / s) + math.erf(t / s))


def p_halfnormal(sigma, t=gctrl.T, s=gctrl.S_DEFAULT):
    """E[exp(-((r-t)/s)^2)] for r half-normal with scale sigma: product of Gaussians, closed form."""
    A = 1.0 / s**2 + 1.0 / (2.0 * sigma**2)
    B = 1.0 / s**2
    mu = t * B / A
    c = math.sqrt(2.0 / math.pi) / sigma
    log_corr = (t * B) ** 2 / A - t**2 * B
    return c * math.exp(log_corr) * math.sqrt(math.pi / A) / 2.0 * (1.0 + math.erf(mu * math.sqrt(A)))


def per_tensor(model):
    out = []
    for name, p in model.named_parameters():
        if p.ndim != 2 or name in ("emb.weight", "pos.weight"):
            continue
        w = p.detach()
        gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        r = (w / gamma).abs()
        R = r.max(dim=1).values
        sig = r.std(dim=1)
        uni = float(torch.tensor([p_uniform(float(x)) for x in R]).mean())
        hn = float(torch.tensor([p_halfnormal(float(x)) for x in sig]).mean())
        out.append((name, gctrl.bump_mass(w), uni, hn))
    return out


def main():
    for label in ("init", "ck90k"):
        model = TinyLM(get("reference").model)
        if label == "ck90k":
            sd = torch.load("ck.pt-090000.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(sd["model"])
        apply_qat(model, "token", boundary=(gctrl.A_MAX, gctrl.S_DEFAULT))
        rows = per_tensor(model)
        n = len(rows)
        meas = sum(r[1] for r in rows) / n
        uni = sum(r[2] for r in rows) / n
        hn = sum(r[3] for r in rows) / n
        eu = sum(abs(r[2] / r[1] - 1) for r in rows) / n
        eh = sum(abs(r[3] / r[1] - 1) for r in rows) / n
        print(
            "%s: p measured %.4f | uniform %.4f (%+.0f%%, |err| %.0f%%) "
            "| half-normal %.4f (%+.1f%%, |err| %.1f%%)"
            % (label, meas, uni, 100 * (uni / meas - 1), 100 * eu, hn, 100 * (hn / meas - 1), 100 * eh)
        )
        worst = max(zip(rows, (abs(r[3] / r[1] - 1) for r in rows), strict=True), key=lambda t: t[1])
        print("   worst half-normal row: %s (%.1f%%)" % (worst[0][0], 100 * worst[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
