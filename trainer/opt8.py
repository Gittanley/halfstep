"""trainer/opt8.py -- Adam with both moments stored in 8 bits per element.

The reference run's optimizer state is 2 GB of the 4 GB card at 29.6M params. A scale per group is
the wrong encoder for either moment: gradients span decades, so a group absmax in a linear domain
zeroes every small entry. Measured on a 4096-param quadratic whose curvature spans 14 decades, as
final excess loss against fp32 Adam (lower is better):

    uint8 of sqrt(v)              49-way divergence (the original dead end)
    7-bit log2 magnitude for m     1.171
    fp8 e4m3 for m, log2 for v     0.999   <- adopted

e4m3 keeps 3 mantissa bits, so 6% relative error regardless of how small m is, which is what m needs;
v needs 8 bits over its whole log range because it has no sign to spend a bit on.
"""

import torch

F8 = torch.float8_e4m3fn
F8_MAX = 448.0


def _flat(t, group):
    n = t.numel()
    pad = (-n) % group
    if pad:
        t = torch.cat([t.reshape(-1), t.new_zeros(pad)])
    return t.reshape(-1, group), n


def enc_f8(t, group):
    """One fp8 code plus one fp32 scale per group. For m, whose small entries must survive."""
    a, n = _flat(t, group)
    s = a.abs().amax(dim=1, keepdim=True).clamp_min(1e-30) / F8_MAX
    return (a / s).to(F8), s.squeeze(1), n


def dec_f8(code, s, n, group):
    return (code.to(torch.float32).reshape(-1, group) * s[:, None]).reshape(-1)[:n]


def enc_log(t, group):
    """One uint8 over the group's log2 range plus two fp32 per group. For sqrt(v), which is positive.

    The sqrt domain is not cosmetic: the update consumes sqrt(v), and real gradients contain exact zeros
    (embedding rows absent from the batch), which spread a group's log2 range over 30 decades and leave
    ~12% error per code. Halving the range first measured rel L2 0.612 -> 0.018 against AdamW on the real
    model's gradients (bench/opt8_fidelity.py).
    """
    a, n = _flat(t.clamp_min(0.0), group)
    lg = torch.log2(a.clamp_min(1e-30))
    lo = lg.amin(dim=1, keepdim=True)
    span = (lg.amax(dim=1, keepdim=True) - lo).clamp_min(1e-6)
    code = torch.round((lg - lo) / span * 255.0).clamp(0, 255).to(torch.uint8)
    return code, lo.squeeze(1), span.squeeze(1), n


def dec_log(code, lo, span, n, group):
    lg = lo[:, None] + span[:, None] * code.reshape(-1, group).to(torch.float32) / 255.0
    return torch.pow(2.0, lg).reshape(-1)[:n]


class Adam8(torch.optim.Optimizer):
    """AdamW whose moments are 8-bit codes; the parameters themselves stay fp32."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, group=64):
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        self.group = group

    def _state(self, p):
        st = self.state[p]
        if not st:
            n, ng = p.numel(), -(-p.numel() // self.group)
            code8 = torch.zeros(n, dtype=torch.uint8, device=p.device)
            sc = torch.zeros(ng, device=p.device)
            st.update(
                t=0,
                m=(torch.zeros(n, dtype=F8, device=p.device), sc.clone(), n),
                v=(code8, torch.full_like(sc, -30.0), sc.clone(), n),
            )
        return st

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        g = self.group
        for pg in self.param_groups:
            b1, b2 = pg["betas"]
            for p in pg["params"]:
                if p.grad is None:
                    continue
                st = self._state(p)
                st["t"] += 1
                t = st["t"]
                n = p.numel()
                m = dec_f8(*st["m"][:2], n, g).reshape(p.shape)
                v = dec_log(*st["v"][:3], n, g).reshape(p.shape).square()
                gr = p.grad
                m.mul_(b1).add_(gr, alpha=1 - b1)
                v.mul_(b2).addcmul_(gr, gr, value=1 - b2)
                if pg["weight_decay"]:
                    p.mul_(1 - pg["lr"] * pg["weight_decay"])
                denom = (v / (1 - b2**t)).sqrt().add_(pg["eps"])
                p.addcdiv_(m, denom, value=-pg["lr"] / (1 - b1**t))
                st["m"] = enc_f8(m.reshape(-1), g)
                st["v"] = enc_log(v.clamp_min(0.0).sqrt().reshape(-1), g)
        return loss

    def state_bytes(self):
        """Bytes of optimizer state actually held, against fp32 Adam's 8 per parameter."""
        return sum(
            e[0].numel() + (len(e) - 2) * 4 * e[-1] // self.group
            for st in self.state.values()
            for e in (st["m"], st["v"])
        )
