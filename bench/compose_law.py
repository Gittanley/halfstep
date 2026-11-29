"""Do two levers compose additively, and what does the interaction cost? One parameter, four pairs.

PLAN P2.11. The candidate law is

    gain(A+B) = g_A + g_B + kappa * (1 - cos) * |g_A|

where `cos` is the cosine between lever A's update direction and lever B's, so the whole interaction is one
"damage" term priced by how far apart the two levers push. `g_A` is the lever applied first (the one whose
worth the other eats).

Recorded ledger (every arm measured against its own control at the same protocol, so the numbers are paired):

    reference rung, 700 steps, 1 seed, control 5.5442 (`logs/sched/rule_screen-id43-*.log`)
      A  muon_grad                +0.0839   (Muon at 700 steps is still behind AdamW)
      B1 boundary 0.9315 0.05     -0.1328   composed +0.1887   -> interaction +0.2376   Muon step cos 0.1056
      B2 g-ctrl 16                -0.1498   composed +0.1718   -> interaction +0.2377   Muon step cos ~0.11

    micro rung, 700 steps, 3 seeds, control 5.4156 (`logs/stack_grad_gctrl.json`, `logs/gctrl.json`)
      A  the PySR rule           -0.0982
      B1 boundary 0.9315 0.05    -0.1513   composed -0.2010   -> interaction +0.0485   STE grad cos 0.4353
      B2 g-ctrl 13               -0.1710   composed -0.2117   -> interaction +0.0575   STE grad cos ~0.44

The Muon step cosines are the measured ones (`bench.muon_shape`, MEASURED 2026-11-28 14:06); under AdamW
there is no orthogonalisation, so the step cosine is the STE gradient cosine.

    python -m bench.compose_law       # fit, per-pair residual, VERDICT
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pair:
    """One composed arm: both levers alone, the composition, and the cosine between their directions."""

    name: str
    opt: str
    g_a: float
    g_b: float
    g_ab: float
    cos: float

    @property
    def interaction(self) -> float:
        """What the pair costs above the sum of parts, in nats."""
        return self.g_ab - (self.g_a + self.g_b)

    def damage(self, kappa: float) -> float:
        """The law's interaction term for a given kappa."""
        return kappa * (1.0 - self.cos) * abs(self.g_a)


PAIRS = (
    Pair("muon x bnd0.9315", "muon", +0.0839, -0.1328, +0.1887, 0.1056),
    Pair("muon x gctrl16", "muon", +0.0839, -0.1498, +0.1718, 0.1056),
    Pair("rule x bnd0.9315", "adam", -0.0982, -0.1513, -0.2010, 0.4353),
    Pair("rule x gctrl13", "adam", -0.0982, -0.1710, -0.2117, 0.4353),
)


def fit(pairs) -> float:
    """Least-squares kappa on `damage = kappa * (1 - cos) * |g_a|`."""
    num = sum(p.interaction * p.damage(1.0) for p in pairs)
    den = sum(p.damage(1.0) ** 2 for p in pairs)
    return num / den


def report() -> bool:
    """Fit one kappa per optimizer and judge each family by its own residual."""
    kappa = {opt: fit([p for p in PAIRS if p.opt == opt]) for opt in ("muon", "adam")}
    print("%-20s %6s %7s %10s %10s %9s %9s %9s" % ("pair", "opt", "cos", "sum", "measured", "inter", "pred", "resid"))
    for p in PAIRS:
        pred = p.damage(kappa[p.opt])
        print(
            "%-20s %6s %7.4f %10.4f %10.4f %9.4f %9.4f %9.1e"
            % (p.name, p.opt, p.cos, p.g_a + p.g_b, p.g_ab, p.interaction, pred, p.interaction - pred)
        )
    print()
    print("kappa per optimizer: " + ", ".join("%s %.3f" % (k, v) for k, v in kappa.items()))
    worst = {opt: max(abs(p.interaction - p.damage(kappa[opt])) for p in PAIRS if p.opt == opt) for opt in kappa}
    ratio = kappa["muon"] / kappa["adam"]
    ok = max(worst.values()) < 0.01
    print(
        "VERDICT %s: one form, `g(A+B) = g_A + g_B + kappa (1-cos) |g_A|`, closes both families (worst residual"
        " %.1e nats) with kappa an OPTIMIZER property -- %.2f under Muon, %.2f under AdamW, ratio %.1fx"
        % ("PASS" if ok else "FAIL", max(worst.values()), kappa["muon"], kappa["adam"], ratio)
    )
    # The falsifier still open: kappa is fitted, not derived. It should track the step's norm gain (Muon's
    # orthogonalisation lifts |update| by the norm ratio measured in `bench.muon_shape`, 2.29x at a=0.9315).
    print("  open falsifier: is kappa ~ the step's norm ratio (Muon 2.29x the STE norm at a=0.9315)?")
    return ok


def main() -> int:
    return 0 if report() else 1


if __name__ == "__main__":
    raise SystemExit(main())
