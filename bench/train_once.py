"""bench/train_once.py -- what loss will the hero run reach, and what recipe gets there in one launch?

The hero constraint (user, 2026-11-28) pins three things: exactly 29,639,680 parameters, ONE launch, and
every training token seen once by the neurons. That makes the step count a constant, not a knob:

    steps = floor(387,251,010 shard tokens / 4096 tokens per step) = 94,544

so the free choices are the recipe and the token budget itself. Two things this module settles BEFORE the
launch:

1. `level(tokens)` -- the endpoint from the recorded token law at this rung (`bench.tokens_law`, 7 points,
   LOO error printed) -- the only part that is a law over the whole horizon.
2. `token_equivalent(gain)` -- a lever's nats expressed in the currency of the constraint: how much of the
   epoch the lever replaces. A -0.38-nat arm that equals 1.7 epochs of training is a recipe decision; one
   that equals 1.02 epochs is noise.

Gains are quoted at the horizon they were measured at, because this rung's optimizer edge is horizon
dependent (Muon is +0.0839 WORSE than AdamW at 700 steps and -0.3796 better at 1,332). NO extrapolation of
that trend is done here: it has two points and a sign flip. The queued micro 60k pair resolves it.

    python -m bench.train_once            # the table, the token equivalents, the inversion
    python -m bench.train_once --check    # backtest the token law against the recorded endpoints
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from bench import tokens_law
from bench.gain_curve import OPT_SLOPE as B_POOL

PARAMS = 29_639_680
EPOCH_TOKENS_M = 387.251010
TOK_PER_STEP = 4096
STEPS = int(EPOCH_TOKENS_M * 1e6 // TOK_PER_STEP)
STEP_MS = 459.0  # logs/train_resume.log: 4,545 steps in 2,085.9 s
SEED_SD = 0.0107  # bench/noise_floor.py: seed-to-seed sd of a final val
HERO = (387.251, 1.4888)  # the shipped hero run: 94,545 steps at 4096 tok/step, held-out loss at step 94,000


@dataclass(frozen=True)
class Arm:
    """One measured arm at the reference rung, at the horizon it was measured at."""

    name: str
    gain: float
    steps: int
    cost_r: float  # step-time ratio vs the plain AdamW step (law 1.30 / bench/lever_time.py)
    opt: str = "adamw"


# Measured numbers, docs/MEASURED.md; se / seed floor 0.0107 on every one of them.
ARMS_700 = (
    Arm("plain", 0.0, 700, 1.000),
    Arm("muon", +0.0839, 700, 1.310, "muon"),  # id43 control: muon_grad 5.6281 vs adam 5.5442
    Arm("muon+bnd0.9315", +0.1048, 700, 1.398, "muon"),
    Arm("muon+gctrl16", +0.0879, 700, 1.427, "muon"),
    Arm("gctrl16", -0.1498, 700, 1.079),
    Arm("gctrl13", -0.1328, 700, 1.072),
    Arm("bnd0.9315", -0.1328, 700, 1.050),
    Arm("bnd0.95", -0.1323, 700, 1.050),
)
ARMS_1332 = (
    Arm("plain", 0.0, 1332, 1.000),
    Arm("muon", -0.3796, 1332, 1.348, "muon"),  # logs/sched/method_screen-id25, 2 seeds, se 0.0263
)
ARMS_BEST = (
    # the 2026-11-28 evening batch: same init state, same 700-step horizon, so these are comparable to
    # ARMS_700 and NOT to ARMS_1332. `cost_r` is measured seconds per step over the 459 ms AdamW step.
    Arm("adamw+bnd0.9315", -0.1328, 700, 1.050),
    Arm("adamw+gctrl16", -0.1498, 700, 1.079),
    Arm("muon+stepmask0.9315", -0.3211, 700, 1.405, "muon"),  # id 75, the best init-state arm recorded
    Arm("muon_ns4+stepmask0.9315", -0.3307, 700, 1.334, "muon"),  # ns4 measured -0.0096 and 0.949x time
)
BY_NAME = {a.name: a for a in ARMS_700 + ARMS_1332 + ARMS_BEST}


def fit_level() -> tuple[float, float]:
    """The token law's parameters at this rung, and its worst LOO/extrapolation error in nats."""
    rows = tokens_law.SERIES["local b8 no levers"]
    p = tokens_law.fit(rows)
    err = max(
        [abs(pr - y) for _d, y, pr in tokens_law.loo(rows)]
        + [abs(predict_tokens(p, tokens_law.ANNEALED[0]) - tokens_law.ANNEALED[1])]
    )
    return p, err


def predict_tokens(p, tokens_m: float) -> float:
    return float(tokens_law.predict(p, tokens_m))


def anneal_gain() -> float:
    """Nats the end-of-schedule LR tail delivers that the mid-run token law cannot see.

    Measured as the gap between the annealed endpoint and the law at the SAME token count (368M), so it
    is a schedule property, not a free parameter: applied at 387M it reproduces the hero artifact's
    measured 1.4888 to 0.0001 nat (see `--check`).
    """
    p, _err = fit_level()
    d, y = tokens_law.ANNEALED
    return y - predict_tokens(p, d)


def level(tokens_m: float = EPOCH_TOKENS_M, annealed: bool = True) -> float:
    """Loss of the plain recipe at this token count; `annealed` adds the measured LR-tail gain."""
    p, _err = fit_level()
    return predict_tokens(p, tokens_m) + (anneal_gain() if annealed else 0.0)


def token_equivalent(gain: float) -> float:
    """Tokens (millions) that the plain recipe needs to match a run with this gain at one epoch.

    Ratio < 1 means the lever replaces part of the epoch; > 1 means a longer run of the plain recipe
    would do the same job. This is the horizon-free reading of a lever, because it inverts the LEVEL law.
    """
    p, _err = fit_level()
    b, a, _c = p
    # c + a*D^-b = level(epoch) + gain, with level(epoch) = c + a*D0^-b, so D^-b = D0^-b + gain/a.
    inv = EPOCH_TOKENS_M**-b + gain / a
    if inv <= 0.0:
        return 0.0  # below the law's asymptote: no token count of the plain recipe reaches that gain
    return float(inv ** (-1.0 / b))


def invert(target: float) -> dict:
    """Tokens and epochs of the plain recipe needed to reach `target` nats."""
    p, _err = fit_level()
    b, a, c = p
    inv = (target - c) / a  # c + a*D^-b = target
    if inv <= 0.0:
        return {"target": target, "tokens_m": 0.0, "epochs": 0.0, "reachable": False}
    tokens_m = float(inv ** (-1.0 / b))
    return {"target": target, "tokens_m": tokens_m, "epochs": tokens_m / EPOCH_TOKENS_M, "reachable": True}


def cost_hours(arm: Arm) -> float:
    return STEPS * STEP_MS * arm.cost_r / 3.6e6


def check() -> int:
    """Backtest the token law against every recorded reference-rung endpoint."""
    rows = tokens_law.SERIES["local b8 no levers"]
    p, worst_err = fit_level()
    print("token law at this rung:  nats = %.4f + %.4f * D^-%.4f  (D in millions)" % (p[2], p[1], p[0]))
    print("| point | measured | predicted | err |")
    print("|---|---:|---:|---:|")
    for d, y, pr in tokens_law.loo(rows):
        print("| %.1fM | %.4f | %.4f | %+.4f |" % (d, y, pr, pr - y))
    d, y = tokens_law.ANNEALED
    pr = predict_tokens(p, d)
    print("| %.1fM annealed (the shipped artifact) | %.4f | %.4f | %+.4f |" % (d, y, pr, pr - y))
    print("worst mid-run LOO/extrapolation error %.4f nats vs seed floor %.4f" % (worst_err, SEED_SD))
    ag = anneal_gain()
    hero = predict_tokens(p, EPOCH_TOKENS_M) + ag
    print(
        "anneal gain %.4f nats (measured at %.0fM), applied to %.0fM: %.4f vs the hero run's %.4f"
        % (ag, d, EPOCH_TOKENS_M, hero, HERO[1])
    )
    print("  -> out-of-sample across %.0fM -> %.0fM tokens: err %+.4f nats" % (d, HERO[0], hero - HERO[1]))
    hero_ok = abs(hero - HERO[1]) < 2 * SEED_SD

    e = level()
    print("\none epoch of the plain recipe: %.4f nats at %.1fM tokens" % (e, EPOCH_TOKENS_M))
    ok = 0.005 < worst_err < 0.2 and hero_ok
    print(
        "VERDICT %s: mid-run level to %.4f nats, annealed hero endpoint to %+.4f nats (under 2 seed sd), "
        "so a hero endpoint is known before the launch" % ("PASS" if ok else "FAIL", worst_err, hero - HERO[1])
    )
    return 0 if ok else 1


def recommend() -> int:
    """The hero recipe this evidence supports, with the horizon risk stated instead of rounded off."""
    e = level()
    print(
        "pinned by the hero constraint: %d params, %.1fM tokens, %d steps, one launch, one epoch"
        % (PARAMS, EPOCH_TOKENS_M, STEPS)
    )
    print()
    print("arms measured on the same init state at 700 steps (so they are comparable to each other):")
    print("| arm | gain | sec/step | equal-wall-clock gain | endpoint | worth |")
    print("|---|---:|---:|---:|---:|---:|")
    for a in sorted(ARMS_BEST, key=lambda a: a.gain):
        # law 1.29: an equal-steps gain is worth `g + b*ln(r)` once the step cost is paid
        wall = a.gain + B_POOL * math.log(a.cost_r)
        te = token_equivalent(a.gain)
        print(
            "| %s | %+.4f | %.3f | %+.4f | %.4f | %.2f epochs |"
            % (a.name, a.gain, a.cost_r, wall, e + a.gain, te / EPOCH_TOKENS_M)
        )
    best = min(ARMS_BEST, key=lambda a: a.gain + B_POOL * math.log(a.cost_r))
    wall_gain = best.gain + B_POOL * math.log(best.cost_r)
    print()
    print(
        "best at equal wall clock: %s (%.4f nats at 700 steps, %+.4f once its step cost is paid)"
        % (best.name, best.gain, wall_gain)
    )
    print("endpoint if the gain transferred unchanged: %.4f nats (plain %.4f)" % (e + best.gain, e))
    print()
    print("HONEST LIMITS, in order of how much they could move the number:")
    print("  1. horizon: this rung's optimizer edge is TRANSIENT -- Muon is -0.1107 at 700 steps from the warm")
    print("     state, level at 2,000, and +0.0223 BEHIND at 3,000 (MEASURED 23:4x). A 700-step gain on a")
    print("     94.5k-step horizon is therefore a promise, not a measurement: the micro 60k pair (ids 51/52)")
    print("     is the only recorded anchor at a comparable fraction of its own schedule.")
    print("  2. composition: the 2x2 in MATH row 1.43 says the lever must ride on the side of the optimiser's")
    print("     own normalisation. It says nothing about the SIZE of the gain when the two orders are combined")
    print("     with an NS-coefficient change (id 84) -- that arm is the check.")
    print("  3. parameters: subln (+20,480 params) or any width change breaks the pinned 29,639,680, so an")
    print("     architectural lever may only ship paired with a shrinking one (GQA n_kv=2: -3.1M params).")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        return check()
    if "--recommend" in argv:
        return recommend()
    p, err = fit_level()
    print(
        "hero budget: %d params, %.3fM tokens, %d steps at %d tok/step (one epoch, one launch)"
        % (PARAMS, EPOCH_TOKENS_M, STEPS, TOK_PER_STEP)
    )
    print(
        "plain endpoint %.4f +- %.4f nats  (token law + measured anneal gain +- worst mid-run LOO error)"
        % (level(), err)
    )
    for name, arms in (("at 700 steps", ARMS_700), ("at 1332 steps", ARMS_1332)):
        print("\n%s -- equal steps, so tokens are the pinned budget:" % name)
        print("| arm | gain | endpoint | tokens the gain is worth | epoch hours |")
        print("|---|---:|---:|---:|---:|")
        for a in sorted(arms, key=lambda a: a.gain):
            te = token_equivalent(a.gain)
            print(
                "| %s | %+.4f | %.4f | %.1fM (%.2f epochs) | %.1f |"
                % (a.name, a.gain, level() + a.gain, te, te / EPOCH_TOKENS_M, cost_hours(a))
            )
    print("\ntoken equivalents (how much of the pinned epoch a lever replaces):")
    for gain, label in (
        (-0.3796, "muon at 1332 steps"),
        (-0.1498, "gctrl16 at 700"),
        (-0.1328, "bnd0.9315 at 700"),
        (-0.1000, "the gradient rule at 700"),
    ):
        te = token_equivalent(gain)
        print("  %-24s %+.4f nats = %.1fM tokens = %.2f epochs" % (label, gain, te, te / EPOCH_TOKENS_M))
    print("\nwhat the token law cannot say, and the one measurement that settles it:")
    print("  Muon is +0.0839 WORSE than AdamW at 700 steps and -0.3796 BETTER at 1,332. Two points with a")
    print("  sign flip: no extrapolation to 94,544 steps is attempted. Queued pair (micro 60k AdamW id 51")
    print("  done at 3.1494, Muon id 52) is the cheapest horizon anchor above 1,332 steps.")
    for target in (1.45, 1.42, 1.40):
        inv = invert(target)
        print(
            "target %.2f nats on the plain recipe: %.1fM tokens = %.2f epochs of the pinned shards"
            % (target, inv["tokens_m"], inv["epochs"])
        )
    out = {
        "params": PARAMS,
        "steps": STEPS,
        "epoch_tokens_m": EPOCH_TOKENS_M,
        "law": {"a": p[1], "b": p[0], "c": p[2]},
        "level_one_epoch": level(),
        "law_err": err,
        "arms_700": {a.name: a.gain for a in ARMS_700},
        "arms_1332": {a.name: a.gain for a in ARMS_1332},
        "token_equivalent_m": {a.name: token_equivalent(a.gain) for a in ARMS_700},
    }
    Path("logs/train_once.json").parent.mkdir(parents=True, exist_ok=True)
    Path("logs/train_once.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
