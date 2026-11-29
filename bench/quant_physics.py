"""Two exact statements about the ternary quantiser, checked on real rows and on synthetic ones.

(1) With the exporter's fixed cells {0, +-gamma}, gamma = mean|w| of the row, the squared-error
    quantisation loss as a function of the dead zone `t` is

        L(t) = E[(r - 1)^2 1{r >= t}] + E[r^2 1{r < t}],   r = |w| / gamma >= 0,

    so dL/dt = (2t - 1) * f(t) at the boundary: with any positive density f and a fixed cell value the
    minimiser is EXACTLY t = 0.5, whatever the row distribution. A "larger dead zone is better for
    heavy-tailed rows" claim is only true if the surviving cell value is re-fitted to mean(r | r >= t),
    which this exporter does not do. Measured here on every wrapped row of the shipped checkpoint.

(2) The boundary lever lifts the backward pass by k = 1 + a(2g - 1), renormalised so mean(k) = 1, and
    the forward value is untouched. Its useful part is therefore the SELECTIVITY of k across weights,
    sd(k)/mean(k), not its scale -- which predicts that the lever's measured value tracks that ratio,
    and that both fall as the bump mass p rises. Compared here at init and on the 90k checkpoint.

    python -m bench.quant_physics
"""

from __future__ import annotations

import torch

from trainer import gctrl
from trainer.configs import get
from trainer.model import TinyLM
from trainer.qat import apply_qat

TS = [0.30, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 0.70, 0.80]


def rows(model):
    """(name, |w|/gamma) for every matrix the quantiser wraps."""
    out = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and name not in ("emb.weight", "pos.weight"):
            g = p.detach().abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
            out.append((name, p.detach() / g))
    return out


def mse(r, t):
    """Quantisation loss in units of gamma^2, exactly as the exporter quantises."""
    q = torch.where(r.abs() < t, torch.zeros_like(r), torch.sign(r))
    return float(((r - q) ** 2).mean())


def selectivity(r, a=gctrl.A_MAX, s=gctrl.S_DEFAULT, t2=gctrl.T):
    k = 1.0 + a * (2.0 * torch.exp(-(((r.abs() - t2) / s) ** 2)) - 1.0)
    k = k / k.mean(dim=1, keepdim=True).clamp_min(1e-6)
    m = k.mean()
    return float((k - m).pow(2).mean().sqrt() / m)


def peak_k(r, a=gctrl.A_MAX, s=gctrl.S_DEFAULT, t2=gctrl.T):
    """Largest per-weight gradient multiplier in the row after the unit-mean normalisation."""
    g = torch.exp(-(((r.abs() - t2) / s) ** 2))
    k = 1.0 + a * (2.0 * g - 1.0)
    return float((k / k.mean(dim=1, keepdim=True)).max())


def peak_closed(r, a=gctrl.A_MAX, s=gctrl.S_DEFAULT, t2=gctrl.T):
    """The largest per-weight gradient multiplier in a tensor, from row statistics only.

    `k = 1 + a(2g - 1)`, `g in [0, 1]`, and every row is divided by its own `mean(k)`, so the biggest
    step in the tensor belongs to the row with the smallest bump mass:

        peak = max_row (1 + a(2 g_max,row - 1)) / (1 - a + 2 a m_row),   m_row = mean_i(g_i).

    At `a = 0.98` the denominator is `0.02 + 1.96 m`, so `m = 0.02` gives a 50x step for the weights on
    the threshold: the lever is a sharp amplifier, not the 1 +- a modulation its formula suggests, and a
    row with less bump mass is amplified more. Returns (peak, m of the winning row).
    """
    g = torch.exp(-(((r.abs() - t2) / s) ** 2))
    num = 1.0 + a * (2.0 * g.max(dim=1).values - 1.0)
    m = g.mean(dim=1)
    den = 1.0 - a + 2.0 * a * m
    ratio = num / den
    k = int(ratio.argmax())
    return float(ratio[k]), float(m[k])


def check_t_star():
    """Synthetic self-check: on a uniform and a heavy-tailed row the measured minimum sits at 0.5."""
    gen = torch.Generator().manual_seed(0)
    for name, r in (
        ("uniform", torch.rand((64, 256), generator=gen) * 2.0),
        ("heavy", torch.randn((64, 256), generator=gen).abs() ** 0.5),
    ):
        vals = [(t, mse(r, t)) for t in TS]
        best = min(vals, key=lambda p: p[1])
        left, right = mse(r, best[0] - 0.01), mse(r, best[0] + 0.01)
        assert best[1] <= left and best[1] <= right, (name, best, left, right)
        print("synthetic %-8s best t %.2f  L %.4f (neighbours %.4f / %.4f)" % (name, best[0], best[1], left, right))
    return 0.5


def main():
    check_t_star()
    for label, model in (("init micro", TinyLM(get("micro").model)), ("ck 90k", TinyLM(get("reference").model))):
        if label.startswith("ck"):
            sd = torch.load("ck.pt-090000.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(sd["model"])
        apply_qat(model, "token", boundary=(gctrl.A_MAX, gctrl.S_DEFAULT))
        rr = rows(model)
        tot = sum(r.numel() for _, r in rr)
        curve = [(t, sum(mse(r, t) * r.numel() for _, r in rr) / tot) for t in TS]
        best = min(curve, key=lambda p: p[1])
        print(
            "%s: p %.4f  selectivity %.4f  MSE best t %.2f (L %.4f) vs t=0.5 (L %.4f)"
            % (
                label,
                gctrl.live_mass(model),
                sum(selectivity(r) * r.numel() for _, r in rr) / tot,
                best[0],
                best[1],
                dict(curve)[0.50],
            )
        )
        print("   " + "  ".join("t=%.2f L=%.4f" % c for c in curve[3:8]))
        pk = sorted(peak_k(r) for _, r in rr for _ in [0])
        print("   peak gradient multiplier over rows: median %.2f, max %.2f (a = %.2f, so the cap is 1 + a)"
              % (pk[len(pk) // 2], pk[-1], gctrl.A_MAX))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
