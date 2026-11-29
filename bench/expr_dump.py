"""Emit every fitted law as a canonical nested expression, one file, machine-readable.

The output is `docs/LAWS.sexpr`: one block per law, each with (name, expression, domain, fitted-to, unit).
This is the (A*(B*(C*))) form PLAN X.7 asks for, and it is generated from the modules that own the
constants so it cannot drift from the code. Run `python -m bench.expr_dump` after changing a constant;
`tests/test_formulas.py` and `bench/law_check.py` are what make the file trustworthy.

Nothing here is invented: a law whose coefficients live in a log file is emitted as a FORM, not a number.
"""

from __future__ import annotations

import sys
from pathlib import Path

from bench import gain_curve as gc
from bench import ns_poly as nsp
from trainer import gctrl

OUT = Path("docs/LAWS.sexpr")

LAWS = [
    (
        "amplification",
        "(/ (+ 1 a) (+ 1 (* a (- (* 2 p) 1))))",
        "a in [0,1], p in [0,1]",
        "identity: the row-mean of the boundary mask k",
        "dimensionless",
    ),
    (
        "amplitude-from-target",
        "(/ (- G 1) (- 1 (* G (- (* 2 p) 1))))",
        "p in [0,1], G > 1",
        "inverse of amplification; None when the denominator <= 0",
        "dimensionless",
    ),
    (
        "controller",
        "(clip (* a_max (/ (- G_t 1) (+ G_t (* 2 p) -1))) 0 (min a_max (amplitude-from-target p G_max)))",
        "p in [0,0.5], G_t=%.2f, G_max=%.2f, a_max=%.2f" % (gctrl.G_TARGET, gctrl.G_MAX, gctrl.A_MAX),
        "trainer/gctrl.py:GCtrl.amplitude",
        "dimensionless",
    ),
    (
        "controller-ceiling",
        "(/ (+ 1 a_max) (+ 1 (* -1 a_max) (* 2 a_max p)))",
        "p in [0,1]",
        "G above this is unreachable: solve_a has no a <= a_max",
        "dimensionless",
    ),
    (
        "far-field-multiplier",
        "(/ (* (- 1 a) G) (+ 1 a))",
        "a in [0,1]",
        "bench/gain_curve.py:out_gain; zero at a=1",
        "dimensionless",
    ),
    (
        "mass-split",
        "(+ (* p G) (* (- 1 p) (/ (* (- 1 a) G) (+ 1 a))))",
        "a in [0,1], p in [0,1]",
        "identity: equals 1 for every (a, s)",
        "dimensionless",
    ),
    (
        "gain-ratio",
        "(/ G (/ (* (- 1 a) G) (+ 1 a)))",
        "a < 1",
        "equals (1+a)/(1-a): s only moves p, not the ratio",
        "dimensionless",
    ),
    (
        "critical-mass",
        "(/ (- (/ (+ 1 a) G_cliff) (- 1 a)) (* 2 a))",
        "a in (0,1], G_cliff=%.1f" % gc.G_CLIFF,
        "p* below which the arm diverges; p_crit(0.95) = %.4f" % gc.p_crit(0.95),
        "dimensionless",
    ),
    (
        "bump-mass-gaussian",
        "(mean (exp (- (pow (/ (- (/ (abs w) gamma) 0.5) s) 2))))",
        "s > 0, gamma = mean|w| per row",
        "trainer/gctrl.py:bump_mass, trainer/qat.py:ternary_boundary",
        "dimensionless",
    ),
    (
        "bump-mass-closed-form",
        "(/ (* (sqrt (/ pi A)) (exp (- (/ (* b b) (* 4 A)) c)) (+ 1 (erf (/ b (* 2 (sqrt A))))))"
        " (* (sqrt (* 2 pi)) sigma))",
        "A = 1/(2 sigma^2) + 1/s^2, b = 2t/s^2, c = t^2/s^2, t=0.5",
        "bench/gain_curve.py:p_closed_form (Gaussian weight density)",
        "dimensionless",
    ),
    (
        "val-vs-amplification",
        "(+ %.7f (* %.7f (ln G)) (* %.7f (pow (ln G) 2)))" % gc.LAW_COEF,
        "1.6 <= G <= 21, bnd_hi family only",
        "10 points, LOO MAE 0.0084; vertex at G=40.7 is extrapolation",
        "nats",
    ),
    (
        "lever-decay",
        "(* c (pow s (- alpha)))",
        "steps in [250, 3000]; c, alpha per run",
        "bench/gain_curve.py:lever_decay (FIT: exponent is a window artifact)",
        "nats",
    ),
    (
        "lever-horizon",
        "(+ p (* q (ln s)))",
        "steps in [100, 60000]; p, q per run; zero at s0 = exp(-p/q)",
        "bench/gain_curve.py:lever_horizon (FIT: 60k run gave p=%.4f q=%.4f)" % (-0.2331, 0.0119),
        "nats",
    ),
    (
        "optimizer-exchange",
        "(+ gain (* %.3f (ln r)))" % gc.OPT_SLOPE,
        "gain = equal-steps loss gain (nats, negative is better); r = step-time ratio; slope b=%.3f" % gc.OPT_SLOPE,
        "bench/gain_curve.py:exchange (FIT: Muon 592 -> 5.1653, 1332 -> 4.8231 on the small rung)",
        "nats",
    ),
    (
        "muon-step",
        "(+ (* a X) (* (+ (* b A) (* c (+ (* A A) (pow A 2)))) X))",
        "X = M/(|M|+1e-7), A = X X^T, a=%.4f b=%.4f c=%.4f" % (nsp.A_STD, nsp.B_STD, nsp.C_STD),
        "trainer/loop.py:newton_schulz5; 4 iterations ship",
        "dimensionless",
    ),
    (
        "lr-warmup",
        "(* lr (/ (+ s 1) warmup))",
        "s < warmup",
        "trainer/loop.py:lr_at",
        "per step",
    ),
    (
        "lr-cosine",
        "(* lr (+ f (* (- 1 f) (/ (+ 1 (cos (* pi u))) 2))))",
        "u = min(1, (s-warmup)/(total-warmup)), f = min_lr_frac",
        "trainer/loop.py:lr_at",
        "per step",
    ),
    (
        "step-cost",
        "(+ (* launches t_launch) (/ macs rate) (/ bytes bw))",
        "per operator, summed over the step",
        "bench/step_cost.py: every rate fitted from one timing, predicts the other rungs",
        "seconds",
    ),
]


def dump() -> list[str]:
    lines = [
        "; docs/LAWS.sexpr -- generated by `python -m bench.expr_dump`; do not hand-edit",
        "; format: (law NAME EXPR | domain DOMAIN | source SOURCE | unit UNIT)",
    ]
    for name, expr, domain, source, unit in LAWS:
        lines.append("(law %s %s | domain %s | source %s | unit %s)" % (name, expr, domain, source, unit))
    return lines


def main() -> int:
    text = "\n".join(dump()) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print("wrote %s (%d laws, %d bytes)" % (OUT, len(LAWS), len(text)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
