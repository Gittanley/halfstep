"""AdamW with a swappable update rule, so a searched rule can be trained with rather than scored offline.

The normaliser is the only part that changes: every rule keeps AdamW's bias-corrected moments, decoupled
weight decay and lr schedule, so an arm differs in exactly one line of arithmetic. Rules are named
`rule_<name>` and reached through `TrainCfg.opt`, which is how the existing screening harness runs them.

The four candidates were read off the PySR fit of a real dump (docs/MEASURED.md, 2026-11-23): the search
recovered `m/sqrt(v)` plus a small gradient term, so the questions are whether that term helps, whether
clipping the normalised update helps, whether a fractional power on the trust ratio helps, and whether a
straight mixture with the gradient sign helps.
"""

import torch

from trainer import rulestep


def _make_grad(c, b):  # the PySR form: gradient inside both the numerator and the denominator
    def _grad(g, mh, vh, _t=0):
        return (mh + c * g) / torch.sqrt(vh + (g / b) ** 2 + 1e-12)

    return _grad


def _make_aug(c):  # the closed-form APPROXIMATION of the grad rule: the g^2 term in the
    # denominator only rescales by sqrt(1 + (g/(b sqrt(v)))^2), which is 1.012 at the median
    # g/sqrt(v) of a real dump, so dropping it should keep most of the gain.
    def _aug(g, mh, vh, _t=0):
        return (mh + c * g) / (torch.sqrt(vh) + 1e-8)

    return _aug


def _make_aug_sched(c, exp, total):
    """A6: the gradient term decays with the measured flip law `(1 - tau)**0.671` (T18.2).

    Flip mass is front-loaded: 63% of a run's code changes happen in the first seventh, so a constant
    gradient term fights the model hardest exactly when the schedule is still exploring.
    """

    def _sched(g, mh, vh, t=0):
        c_t = c * max(0.0, 1.0 - t / max(1, total)) ** exp
        return (mh + c_t * g) / (torch.sqrt(vh) + 1e-8)

    return _sched


def _make_aug_p(c, power):
    """A7: does the second moment belong under a square root? `p=2` reproduces `aug` exactly."""

    def _aug_p(g, mh, vh, _t=0):
        return (mh + c * g) / (vh ** (1.0 / power) + 1e-8)

    return _aug_p


def _clip(_g, mh, vh, _t=0):
    return torch.clamp(mh / (torch.sqrt(vh) + 1e-8), -1.0, 1.0)


def _tag(_g, mh, vh, _t=0):  # fractional power on the trust ratio keeps its sign, compresses its spread
    u = mh / (torch.sqrt(vh) + 1e-8)
    return u.sign() * u.abs() ** 0.75


def _mix(g, mh, vh, _t=0):
    return 0.5 * mh / (torch.sqrt(vh) + 1e-8) + 0.5 * torch.sign(g)


def _adam(_g, mh, vh, _t=0):
    return mh / (torch.sqrt(vh) + 1e-8)


RULES = {
    "adam": _adam,
    "grad": _make_grad(0.1119, 4.2017),
    "aug": _make_aug(0.1119),
    "clip": _clip,
    "tag": _tag,
    "mix": _mix,
}
# parameterised rules are built per optimiser, so they are valid names but not entries in RULES
VALID = set(RULES) | {"aug_sched"} | {"aug_p%d" % p for p in (2, 3, 4, 5, 6, 8)}


class RuleAdamW(torch.optim.Optimizer):
    """AdamW with `rules[rule]` in place of `m / (sqrt(v) + eps)`."""

    def __init__(
        self, params, rule="adam", lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1, c=None, b=None, total=None
    ):
        if rule not in VALID:
            raise ValueError("unknown rule %r; choose from %s" % (rule, ", ".join(sorted(VALID))))
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        # the two fitted constants of the PySR rule are tunable; every other rule ignores them
        if rule == "grad":
            self.rule = _make_grad(0.1119 if c is None else c, 4.2017 if b is None else b)
        elif rule == "aug":
            self.rule = _make_aug(0.1119 if c is None else c)
        elif rule == "aug_sched":
            if total is None:
                raise ValueError("rule 'aug_sched' needs total=<steps> for its decay")
            self.rule = _make_aug_sched(0.1119 if c is None else c, 0.671, total)
        elif rule.startswith("aug_p"):
            self.rule = _make_aug_p(0.1119 if c is None else c, float(rule.removeprefix("aug_p")))
        else:
            self.rule = RULES[rule]
        # the fused single-launch path; a rule it does not implement keeps the torch path
        self.mode = rulestep.MODES.get(rule)
        self.c = 0.1119 if c is None else c
        self.b = 4.2017 if b is None else b

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if not state or "m" not in state:
                    # a checkpoint written by a different optimizer rule has exp_avg keys here, and
                    # resuming with --opt rule_grad must start its moments rather than crash
                    state["step"] = state.get("step", 0)
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]
                if self.mode is not None and p.is_cuda and p.dtype is torch.float32 and p.is_contiguous():
                    rulestep.step(
                        p,
                        g,
                        m,
                        v,
                        self.mode,
                        b1,
                        b2,
                        1 - b1**t,
                        1 - b2**t,
                        group["lr"],
                        group["weight_decay"],
                        self.c,
                        self.b,
                    )
                    continue
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                mh = m / (1 - b1**t)
                vh = v / (1 - b2**t)
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(self.rule(g, mh, vh, t).float(), alpha=-group["lr"])
        return loss
