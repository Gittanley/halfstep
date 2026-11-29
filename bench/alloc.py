"""bench/alloc.py -- price every lever in NATS PER GPU-HOUR, so recipes are chosen by economics.

The levers were each measured in isolation, at unequal cost. Law 1.29 turns an equal-steps gain into an
equal-wall-clock gain (`g + b*ln r`, b = 0.542 for Muon); dividing by the hours the arm actually takes gives
one number per lever that is comparable to another lever AND to "just train longer", which is priced by the
token law 1.40 (`nats = 0.6134 + 2.4417*D^-0.1514`, one epoch at the reference rung = 12.0 h).

Two cautions are part of the model, not footnotes:
- levers do not add (law 1.39): `gain(A+B) = g_A + g_B + kappa*(1-cos)*|g_A|` with kappa 3.167 for Muon,
  so a recipe is priced by composing in the measured cosine, never by summing the isolated gains;
- a lever's gain decays with the horizon (+0.24 to +0.33 nats per 1k steps, MEASURED 23:4x), so the table
  carries the horizon it was measured at and the allocator says so in the same line.

    python -m bench.alloc           # the table, then the next hour, then a 12 h recipe
"""

import argparse
import math

# law 1.29 slope (Muon's own 0.542; MATH 1.32 says a lever's b is a property of the ARM, not a constant)
B_STEP = 0.542
# law 1.39 composition damage
KAPPA_MUON = 3.167
KAPPA_ADAM = 0.956
# law 1.40 token curve, reference rung
TOK = (0.6134, 2.4417, 0.1514)  # c, a, b  (D in millions)
EPOCH_HOURS = 12.0
EPOCH_TOKENS_M = 387.3

# RETENTION: the only multi-lever measurement there is -- the micro/700 stack kept 78.6% of the sum of its
# parts (grad + bnd0.9315 and grad + gctrl13, MEASURED 19:5x). One number, one rung, two levers: extending it
# to three is an extrapolation and priced as such below.
RETENTION = 0.786

# name: (gain, cost multiplier r, hours one seed, group, provenance). Levers in the same group are the SAME
# axis (a mask on Muon already contains Muon), so the greedy takes at most one per group.
LEVERS = {
    # hours are the arm's OWN wall clock on this card, not a common placeholder: the same gain reached in a
    # 700-step arm (0.13 h) is worth 4x the gain reached in a 1332-step arm (0.23 h).
    "muon": (-0.3796, 1.348, 0.23, "optimiser", "id 25, 1332 steps, 2 seeds (hours from 459 ms * r 1.348)"),
    "step_mask_muon": (-0.3211, 1.02, 0.126, "optimiser", "id 75, 700 steps in 451.8 s"),
    "gctrl16": (-0.1498, 1.0, 0.129, "amplitude", "init-700 sweep, 4 arms (700 steps ~465 s)"),
    "bnd0.9315": (-0.1328, 1.05, 0.129, "amplitude", "id 77 class, 700 steps ~465 s"),
    "muon_ns4": (-0.0096, 0.95, 0.123, "ns", "id 61, refit-4 Newton-Schulz, 700 steps"),
}


def equal_time(gain_step, r, b=B_STEP):
    """Law 1.29: an equal-steps gain at `r` times the step cost, quoted at equal wall clock."""
    return gain_step + b * math.log(r)


def nats_per_hour(gain_step, r, hours, b=B_STEP):
    return equal_time(gain_step, r, b) / hours


def tokens_per_hour_at(size_m=EPOCH_TOKENS_M, hours=EPOCH_HOURS):
    """Marginal nats per GPU-hour of simply training longer, from law 1.40 at this token budget."""
    _c, a, b = TOK
    slope = -a * b * size_m ** (-b - 1.0)  # d nats / d (million tokens)
    return slope * (size_m / hours)


def compose(gains, retention=RETENTION):
    """Largest lever at full worth, every further lever at the measured retention of the sum of parts.

    Law 1.39's kappa form is a PAIR law (`g_A + g_B + kappa(1-cos)|g_A|`) and it does not chain: applied to
    four levers it invents a 179% penalty where the measured three-lever stack lost 21%. So the allocator
    uses the measured retention and keeps the pairwise cosines for diagnostics only.
    """
    if not gains:
        return 0.0
    ordered = sorted(gains)  # most negative (best) first
    return ordered[0] + retention * sum(ordered[1:])


def table():
    rows = []
    for name, (g, r, h, group, prov) in LEVERS.items():
        rows.append((name, g, r, h, equal_time(g, r), nats_per_hour(g, r, h), group, prov))
    rows.sort(key=lambda x: x[5])  # most negative nats/hour first
    return rows


def next_hour():
    rows = table()
    print("| lever | gain (eq steps) | r | hours | gain (eq wall) | nats/GPU-h | measured in |")
    print("|---|---:|---:|---:|---:|---:|---|")
    for name, g, r, h, ge, per_h, _group, prov in rows:
        print("| %s | %.4f | %.3f | %.2f | %.4f | %.4f | %s |" % (name, g, r, h, ge, per_h, prov))
    tok = tokens_per_hour_at()
    print(
        "| more tokens (387M, 12.0 h/epoch) | ---- | 1.000 | 12.00 | %.4f/epoch | %.4f | law 1.40 |"
        % (tokens_per_hour_at() * EPOCH_HOURS, tok)
    )
    best = rows[0]
    print(
        "\nbest nats per GPU-hour: %s at %.4f; more tokens at %.4f -- the lever is %.0fx better"
        % (best[0], best[5], tok, best[5] / tok)
    )
    return rows


def recipe(budget_h=12.0):
    """Greedy over nats/GPU-hour: one lever per group, priced with the measured retention."""
    rows = sorted(table(), key=lambda x: x[5])
    chosen, spent, gains, seen = [], 0.0, [], set()
    for name, _g, _r, h, g_eq, _per_h, group, _prov in rows:
        if group in seen or spent + h > budget_h:
            continue
        gains.append(g_eq)
        chosen.append(name)
        seen.add(group)
        spent += h
    total = compose(gains)
    print("")
    print("greedy recipe (%.2f h of %.1f): %s" % (spent, budget_h, " + ".join(chosen) or "none"))
    print(
        "  isolated sum %+.4f, composed %+.4f (retention %.3f after the first lever)" % (sum(gains), total, RETENTION)
    )
    print("  these are 700-1332 step gains at the REFERENCE rung: they say where the next hours go, not the")
    print("  final nats. A lever's gain decays with the horizon (+0.24 to +0.33 nats per 1k steps) and a gap")
    print("  does not extrapolate across rungs (law 1.37), so no end-state number is predicted here.")
    return chosen, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget-hours", type=float, default=12.0)
    args = ap.parse_args(argv)
    next_hour()
    recipe(args.budget_hours)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
