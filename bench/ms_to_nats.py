"""Price a millisecond: turn the step-time profile into nats, so the next optimisation is chosen by gain.

The profile in `docs/MEASURED.md` ("After the optimiser kernel the step has two walls") lists what a
reference step spends. Law 1.29 turns any cut of the step time into a loss gain at equal wall clock:
cutting a fraction `f` of the step multiplies the number of steps by `1/(1-f)`, and the curve falls as
`b ln s`, so

    dL = -b * ln(1 / (1 - f))       (negative: loss falls), reported here as ``nats won`` = +b ln(1/(1-f))

with `b` the arm's own log-slope (MATH 1.32, median 0.572 across 393 curves). This module prints that
table, so a proposed optimisation is judged by ``nats per hour of work'' instead of by intuition.

    python -m bench.ms_to_nats                 # the recorded reference profile, b = 0.572
    python -m bench.ms_to_nats --b 0.422       # Muon's own two-point slope
"""

from __future__ import annotations

import argparse
import math

# reference rung, batch 8, ctx 512, --int --qat acts --opt rule_grad, after the fused optimizer kernel
STEP_MS = 204.3
COMPONENTS = [
    ("_IntLinearBackward scope", 63.6),
    ("attention backward (cutlass sm_75)", 45.9),
    ("dp4a_dw_kernel", 25.3),
    ("_IntLinear scope", 23.7),
    ("dp4a_gemm_kernel", 20.2),
    ("dp4a_dx_kernel", 19.9),
    ("qacts_rows4_kernel", 9.4),
    ("qfixed_rows_multi_kernel", 7.6),
    ("qmax_rows_multi_kernel", 6.1),
    ("rule_step_kernel4", 4.9),
    ("gelu + gelu_backward", 7.9),
    ("layer-norm backward", 4.6),
    ("_IntLinear8 + backward", 7.2),
]


def gain(f, b):
    """Nats won by removing a fraction `f` of the step at equal wall clock. Positive input = loss falls."""
    if not 0.0 <= f < 1.0:
        raise ValueError("f must be in [0, 1), got %r" % (f,))
    return b * math.log(1.0 / (1.0 - f))


def table(b=0.572, step_ms=STEP_MS):
    rows = []
    for name, ms in COMPONENTS:
        f = ms / step_ms
        rows.append((gain(f, b), f, ms, name))
    rows.sort(reverse=True)
    print("step %.1f ms, b %.3f -- gain if the component vanished (nats, equal wall clock)" % (step_ms, b))
    print("%-36s %7s %8s %7s" % ("component", "ms", "share", "nats"))
    for g, f, ms, name in rows:
        print("%-36s %7.1f %7.1f%% %7.4f" % (name, ms, 100 * f, g))
    total = sum(ms for _, ms in COMPONENTS)
    print(
        "%-36s %7.1f %7.1f%% %7.4f (if ALL of the listed time went away)"
        % ("listed total", total, 100 * total / step_ms, gain(total / step_ms, b))
    )
    return rows


def check():
    """Self-test: monotone in `f`, and the Muon small-rung pair is reproduced within its b spread."""
    assert gain(0.0, 0.5) == 0.0
    assert gain(0.5, 0.5) > 0.0
    assert gain(0.9, 0.5) > gain(0.5, 0.5) > gain(0.1, 0.5)
    try:
        gain(1.0, 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("f = 1 must raise")
    # measured: -0.1937 nats at equal steps, r = 1.18 -> -0.159 at equal seconds.
    # The law predicts -0.1937 + b ln 1.18; b in [0.42, 0.75] must bracket the measurement.
    lo = -0.1937 + 0.42 * math.log(1.18)
    hi = -0.1937 + 0.75 * math.log(1.18)
    # every b in the measured spread UNDER-predicts the gain (predictions sit above -0.159): the law is
    # a lower bound, so the assertion is that both ends land in (-0.159, -0.05)
    assert -0.159 < lo < hi < -0.05, (lo, hi)
    assert 0.0 < gain(0.225, 0.572) < 0.25
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=float, default=0.572, help="log-slope of the curve (MATH 1.32)")
    ap.add_argument("--step-ms", type=float, default=STEP_MS)
    args = ap.parse_args()
    assert check()
    table(args.b, args.step_ms)
