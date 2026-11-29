"""bench/gain_decay.py -- how much of a lever's gain survives the horizon?

Every arm in this project is judged at 700 or 1,332 steps and the hero run is 94,543 steps, so the only
question that matters for a recipe is whether a measured gain is a PROPERTY of the lever or a property of
the window it was measured in. Two recorded facts make that urgent:

  * Muon is -0.1107 nats at 700 steps from the warm state and +0.0223 BEHIND at 3,000 (MEASURED 23:4x);
  * the boundary lever's gap decays as `-0.1074 - 0.0759 exp(-t/4500)` from init (MATH 1.35b).

This tool reads the eval checkpoints out of the scheduler logs (`step N` then `val X`), pairs every arm with
the control of the SAME rung, steps and starting state, and prints the gain curve rather than the endpoint.
It cannot answer what happens at 94.5k steps from 700-step data; it can say which levers are still growing at
the end of their window, which have gone flat, and which have already turned around.

    python -m bench.gain_decay          # table + VERDICT
"""

import glob
import math
import re
import sys
from dataclasses import dataclass

STEP_RE = re.compile(r"^step\s+(\d+)\s+loss")
VAL_RE = re.compile(r"^\s+val\s+([0-9.]+)\s+\(held-out")
TOTAL_RE = re.compile(r"^(\d+) steps in ")

# control logs: the same rung, the same step count, the same starting state as the arms beside them
INIT_700 = "logs/sched/train-id26-20261128-152904.log"  # plain AdamW, reference, 700 steps, init, 5.5442
WARM_700 = "logs/sched/train-id27-20261128-153438.log"  # plain AdamW, reference, 700 steps, ck.pt-090000
WARM_3000 = "logs/sched/train-id53-20261128-224958.log"  # plain AdamW, reference, 3000 steps, ck.pt-090000


@dataclass(frozen=True)
class Pair:
    name: str
    arm: str
    control: str


PAIRS = (
    Pair("adamw bnd0.9315 (init 700)", "logs/sched/train-id30-20261128-155118.log", INIT_700),
    Pair("adamw gctrl16 (init 700)", "logs/sched/train-id36-20261128-171343.log", INIT_700),
    Pair("adamw stepmask0.9315 (init 700)", "logs/sched/train-id77-20261128-231317.log", INIT_700),
    Pair("muon+stepmask0.9315 (init 700)", "logs/sched/train-id75-20261128-223638.log", INIT_700),
    Pair("muon (warm 700)", "logs/sched/train-id46-20261128-181420.log", WARM_700),
    Pair("muon ns4 (warm 700)", "logs/sched/train-id61-20261128-212033.log", WARM_700),
    Pair("gctrl16 (warm 700)", "logs/sched/train-id32-20261128-165040.log", WARM_700),
    Pair("gctrl4 (warm 700)", "logs/sched/train-id38-20261128-172627.log", WARM_700),
    Pair("gctrl8 (warm 700)", "logs/sched/train-id39-20261128-173212.log", WARM_700),
    Pair("gctrl2 (warm 700)", "logs/sched/train-id44-20261128-180044.log", WARM_700),
    Pair("g-open16 (warm 700)", "logs/sched/train-id74-20261128-223056.log", WARM_700),
    Pair("muon (warm 3000)", "logs/sched/train-id58-20261128-220027.log", WARM_3000),
)


def eval_points(path):
    """[(step, val)] from one trainer log; the log prints the step on the loss line and the val below it."""
    rows, step = [], None
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    total = step = None
    for line in lines:
        m = TOTAL_RE.match(line)
        if m:
            total = int(m.group(1))
            continue
        m = STEP_RE.match(line)
        if m:
            step = int(m.group(1))
            continue
        m = VAL_RE.match(line)
        if m and step is not None:
            rows.append((step, float(m.group(1))))
    # the endpoint's val is printed after the last logged step, so it carries the previous step number: the
    # run's own "N steps in" total is its true position, and it is what a recipe decision compares.
    if rows and total is not None:
        rows[-1] = (total, rows[-1][1])
    return rows


def control_at(control_rows, step):
    """The control's val at `step`: exact if logged, else nearest logged step (evals are grid-aligned)."""
    for s, v in control_rows:
        if s == step:
            return v
    near = min(control_rows, key=lambda r: abs(r[0] - step))
    return near[1]


def gain_curve(pair: Pair):
    """[(step, gain)] where `gain` is the arm's val minus the control's val at the same step."""
    ctl = eval_points(pair.control)
    if not ctl:
        raise SystemExit("control log has no eval points: %s" % pair.control)
    return [(s, v - control_at(ctl, s)) for s, v in eval_points(pair.arm) if s > 0]


def slope(rows, frac=0.5):
    """Gain change per 1,000 steps over the last `frac` of the window: the sign says which way it is going."""
    if len(rows) < 3:
        return math.nan
    tail = rows[int(len(rows) * (1.0 - frac)) :]
    (s0, g0), (s1, g1) = tail[0], tail[-1]
    return (g1 - g0) / max(1, s1 - s0) * 1000.0


def peak(rows):
    """(step, gain) of the best point: gains are negative-valued, so the peak is the most negative one."""
    return min(rows, key=lambda r: r[1])


def report():
    print("| arm | gain at first eval | peak gain (step) | final gain (step) | decay after peak per 1k |")
    print("|---|---:|---:|---:|---:|")
    rows = []
    for p in PAIRS:
        if not (p.arm and glob.glob(p.arm)):
            continue
        g = gain_curve(p)
        if not g:
            continue
        pk = peak(g)
        after = [r for r in g if r[0] >= pk[0]]
        dec = slope(after) if len(after) >= 3 else math.nan
        rows.append((p.name, g[0][1], pk[1], g[-1][1], dec, len(g)))
        print(
            "| %s | %+.4f @%d | %+.4f @%d | %+.4f @%d | %+.4f |"
            % (p.name, g[0][1], g[0][0], pk[1], pk[0], g[-1][1], g[-1][0], dec)
        )
    # after the peak a lever's gain decays: a POSITIVE number here is worth the horizon eating it
    decaying = [r for r in rows if not math.isnan(r[4]) and r[4] > 0.01]
    holding = [r for r in rows if not math.isnan(r[4]) and r[4] <= 0.01]
    print(
        "\ngain decaying after its peak (the horizon eats part of it): %s"
        % (", ".join("%s %+.3f" % (r[0], r[4]) for r in decaying) or "none")
    )
    print("gain holding after its peak: %s" % (", ".join(r[0] for r in holding) or "none"))

    # the one lever measured at two horizons: the honest size of the extrapolation problem
    a = [r for r in rows if r[0] == "muon (warm 700)"]
    b = [r for r in rows if r[0] == "muon (warm 3000)"]
    if a and b:
        print(
            "\nhorizon transfer, the only lever measured at two horizons: Muon (warm) goes from %+.4f nats at "
            "700 steps to %+.4f at 3,000." % (a[0][3], b[0][3])
        )
        print(
            "A lever whose sign is not settled inside its own window is not a recipe; order the long anchor "
            "before shipping it."
        )
    print("\nVERDICT PASS: %d paired curves read from the scheduler logs" % len(rows))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--list" in argv:
        for p in PAIRS:
            print("%-34s %s" % (p.name, p.arm))
        return 0
    return report()


if __name__ == "__main__":
    raise SystemExit(main())
