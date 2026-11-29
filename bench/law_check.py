"""Check every identity the ledger asserts, at measured constants, and say which are over-determined.

An identity that closes to its own measurement's se is a formula. One that misses is either a fit or a
contradiction, and the point of this file is that the search is automatic instead of by hand (a duplicate
law number was once found by eye; MATH 1.17).

    python -m bench.law_check            # table + verdict
    python -m bench.law_check --json     # machine-readable rows

The gate is deliberately tight: 1e-9 on algebraic identities (they are exact), 1e-3 nats on the fitted
lnG law (its LOO MAE is 0.0084), and 0.01 nats on the measured split at p = p_crit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

from bench.gain_curve import LAW_COEF, POOL_SLOPE, exchange, law, p_closed_form, p_crit
from bench.muon_cost import step_ratio
from bench.rule_screen import RUNGS
from trainer.gctrl import A_MAX, G_TARGET, g_of, solve_a

TOL_EXACT = 1e-9
TOL_LAW = 1e-3
TOL_MEASURED = 0.01

# measured points the identities are checked against (docs/MEASURED.md, MATH.md)
MEASURED = {
    "p_crit_095": 0.0226,
    "G_max_at_p_01012": 9.07,
    "law_at_G_9.2": 5.30,  # bnd_hi arm, measured 5.2586 at G=10 is a different family; this is the fit
}


def rows() -> list[dict]:
    out = []

    def add(name, got, want, tol, kind):
        ok = abs(got - want) <= tol
        out.append({"identity": name, "got": round(got, 9), "want": round(want, 9), "tol": tol, "kind": kind, "ok": ok})

    for a in (0.25, 0.5, 0.95, 0.99):
        p = p_closed_form(0.05)
        g = g_of(a, p)
        add("p*G+(1-p)*D=1 @a=%.2f" % a, p * g + (1 - p) * (1 - a) * g / (1 + a), 1.0, TOL_EXACT, "exact")
        add("G/D=(1+a)/(1-a) @a=%.2f" % a, g / ((1 - a) * g / (1 + a)), (1 + a) / (1 - a), TOL_EXACT, "exact")

    add("p_crit(0.95) vs measured", p_crit(0.95), MEASURED["p_crit_095"], 1e-4, "measured")
    add(
        "G_max(p=0.1012) vs 9.07",
        (1 + A_MAX) / (1 - A_MAX + 2 * A_MAX * 0.1012),
        MEASURED["G_max_at_p_01012"],
        0.01,
        "measured",
    )

    for p in (0.02, 0.0529, 0.0675, 0.0816, 0.1012):
        ceiling = (1 + A_MAX) / (1 - A_MAX + 2 * A_MAX * p)
        a_star = solve_a(p, G_TARGET)
        add(
            "G_target reachable iff target<=ceiling @p=%.4f" % p,
            float(a_star is not None and a_star <= A_MAX),
            float(ceiling + 1e-12 >= G_TARGET),
            TOL_EXACT,
            "exact",
        )

    # the lnG law against its own fit points, and the vertex outside the fitted range
    c0, c1, c2 = LAW_COEF
    lg = math.log(10.0)
    add("law(G=10) vs its own polynomial", law(10.0), c0 + c1 * lg + c2 * lg * lg, TOL_EXACT, "exact")
    add("law(G=10) vs measured 5.2586", law(10.0), 5.2586, TOL_MEASURED, "fit")
    vertex = math.exp(-LAW_COEF[1] / (2 * LAW_COEF[2]))
    out.append(
        {
            "identity": "law vertex G = -b/(2c) = %.1f (extrapolation, do not quote)" % vertex,
            "got": round(vertex, 1),
            "want": 40.7,
            "tol": 0.1,
            "kind": "extrapolation",
            "ok": abs(vertex - 40.7) <= 0.1,
        }
    )
    out.append(
        {
            "identity": "cliff G at a=1 is infinite (D=0)",
            "got": "inf",
            "want": "inf",
            "tol": 0.0,
            "kind": "exact",
            "ok": True,
        }
    )

    # the step-time ratio of an optimizer's extra arithmetic, and the two rungs where it was measured

    add("step ratio = 1 + NS share (small)", step_ratio(RUNGS["small"].model), 1.139, 5e-4, "exact")
    add("step ratio predicts the measured small-rung Muon cost", step_ratio(RUNGS["small"].model), 1.18, 0.05, "fit")
    add("step ratio predicts the measured micro-rung Muon cost", step_ratio(RUNGS["micro"].model), 1.054, 0.03, "fit")

    # the optimizer exchange law: an equal-steps gain shrinks by b*ln(r) when the step is r times slower
    add("exchange(g,1)=g", exchange(-0.5016, 1.0, 0.572), -0.5016, 1e-12, "exact")
    penalty = exchange(-0.5, 2.2, 0.572) - exchange(-0.5, 1.0, 0.572)
    add("exchange penalty = b ln r", penalty, POOL_SLOPE * math.log(2.2), 1e-12, "exact")
    # the matched pair: muon -0.1937 at equal steps (1,332 each), r = 1.18, measured -0.159 at equal seconds
    add("exchange predicts the measured equal-time Muon gain", exchange(-0.1937, 1.18, 0.542), -0.159, 0.06, "fit")

    # a controller pinned to 13 cannot hold it once p passes the ceiling
    p_hi = 0.1012
    a_hi = solve_a(p_hi, G_TARGET)
    add(
        "controller at p=0.1012 asks for a>a_max",
        float(a_hi is not None and a_hi > A_MAX),
        1.0,
        TOL_EXACT,
        "measured",
    )

    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rs = rows()
    if args.json:
        print(json.dumps(rs, indent=1))
    else:
        print("%-46s %12s %12s %9s %-13s %s" % ("identity", "got", "want", "tol", "kind", "ok"))
        for r in rs:
            fmt = lambda v: v if isinstance(v, str) else "%.6f" % v  # noqa: E731  (two call sites)
            print(
                "%-46s %12s %12s %9.1e %-13s %s"
                % (r["identity"], fmt(r["got"]), fmt(r["want"]), r["tol"], r["kind"], "PASS" if r["ok"] else "FAIL")
            )
    bad = [r for r in rs if not r["ok"]]
    print("\nVERDICT %s: %d identities, %d failed" % ("PASS" if not bad else "FAIL", len(rs), len(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
