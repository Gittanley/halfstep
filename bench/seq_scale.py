"""Does the time law's T^2 term hold? Test the attention term by changing only the sequence length.

MATH 1.31 says one step costs `3*params*B*T + 4*B*T^2*d` MACs at a fixed rate R. Both recorded rungs sit
at T=512, so that fits R and the T-linear term together and leaves the attention term untested: at T=512
it is only 1-2% of the MACs. A sweep over T moves it by 4x per doubling, so the T^2 coefficient is either
visible or the law is wrong about where the time goes.

    python -m bench.seq_scale --logs "logs/sched/train-id4*.log"   # compare recorded runs

Each log must be a `trainer.train --rung reference ... --seq N` run; the step count and the wall time are
read from the `N steps in X s` line the trainer prints.
"""

from __future__ import annotations

import argparse
import glob
import re

from bench.step_cost import R_TWO, REFERENCE, T0_MS, _model

# reference rung, deterministic, measured in MEASURED_MS: 470 ms/step at 8x512. A fixed per-step cost
# (AdamW plus launch latency) is visible once T is short, so the law is two terms: t = MACs/R + t0.
R_REF = R_TWO


def params_of(r=REFERENCE) -> int:
    return sum(p.numel() for p in _model(r).parameters())


def predict_ms(seq: int, batch: int = 8, rate: float = R_REF, r=REFERENCE, t0: float = T0_MS) -> float:
    """MACs at this shape divided by the measured rate, plus the fixed per-step cost, in ms."""
    macs = 3.0 * params_of(r) * batch * seq + 4.0 * batch * seq * seq * r.model.d
    return macs / rate * 1e3 + t0


_STEP_LINE = re.compile(r"(\d+) steps in ([0-9.]+) s -> (\d+) tok/s")


def read_log(path: str, batch: int = 8):
    """(seq, batch, steps, seconds) from a trainer log, or None when the timing line is absent.

    The log does not echo its own command line, so the sequence length is recovered from the throughput
    the trainer prints: `tok/s * seconds / (batch * steps) == seq`.
    """
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _STEP_LINE.search(line)
            if m:
                steps, secs, toks = int(m.group(1)), float(m.group(2)), int(m.group(3))
                return round(toks * secs / (batch * steps)), batch, steps, secs
    return None


def check(paths, tol=0.25):
    rows = []
    for p in paths:
        got = read_log(p)
        if got is None:
            continue
        seq, batch, steps, secs = got
        ms = secs / steps * 1e3
        pred = predict_ms(seq, batch)
        rows.append((seq, ms, pred, pred / ms - 1.0))
    rows.sort()
    print("%6s %10s %10s %9s" % ("seq", "meas ms", "pred ms", "err"))
    for seq, ms, pred, err in rows:
        print("%6d %10.1f %10.1f %+8.1f%%" % (seq, ms, pred, 100 * err))
    if not rows:
        print("no parsible logs")
        return False
    worst = max(abs(e) for _, _, _, e in rows)
    print(
        "VERDICT %s: worst |err| %.1f%% over %d lengths" % ("PASS" if worst <= tol else "FAIL", 100 * worst, len(rows))
    )
    return worst <= tol


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", default=[], help="trainer logs; globs allowed")
    ap.add_argument("--tol", type=float, default=0.25)
    a = ap.parse_args()
    files = [f for pat in a.logs for f in glob.glob(pat)]
    if not files:
        print("predicted ms/step at rate %.3f T-MAC/s:" % (R_REF / 1e12))
        for seq in (128, 256, 384, 512):
            print("  seq %4d  %8.1f ms" % (seq, predict_ms(seq)))
        raise SystemExit(0)
    raise SystemExit(0 if check(files, a.tol) else 1)
