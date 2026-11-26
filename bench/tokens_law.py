"""bench/tokens_law.py -- how much does one more doubling of training tokens buy?

Two recorded series, both measured on this card with the 512-batch validation protocol:

A. local reference rung, batch 8, no levers, `_tmp/midpoint.py` sweep of one run's checkpoints
   (mid-run validation): 20.5M 2.1652, 41M 1.9884, 82M 1.8678, 102M 1.8332, 123M 1.8031,
   184M 1.7200, 205M 1.6958, and the end-of-schedule point 368M 1.4914.
B. Kaggle v24, global batch 16, full lever stack: 98M 2.1353, 197M 2.0164, 393M 1.8728.

The form is the usual saturating one, nats(D) = c + a * D^-b, fitted by scanning b with a linear
least-squares solve for (a, c) at each b (no scipy needed). Leave-one-out on series A says whether
the law is a law, and the extrapolation to the 368M point says whether it survives the LR anneal.

    python -m bench.tokens_law
"""

import json
import math
from pathlib import Path

import numpy as np

SERIES = {
    "local b8 no levers": [
        (20.5, 2.1652),
        (41.0, 1.9884),
        (82.0, 1.8678),
        (102.0, 1.8332),
        (123.0, 1.8031),
        (184.0, 1.7200),
        (205.0, 1.6958),
    ],
    "kaggle v24 global 16": [(98.0, 2.1353), (197.0, 2.0164), (393.0, 1.8728)],
}
ANNEALED = (368.0, 1.4914)  # same run as series A, but end-of-schedule: a different measurement


def _design(d, b):
    return np.stack([np.power(d, -b), np.ones_like(d)], axis=1)


def fit(rows):
    """Return (b, a, c) minimising squared error over a grid of b, refined by bisection."""
    d = np.array([r[0] for r in rows], dtype=np.float64)
    y = np.array([r[1] for r in rows], dtype=np.float64)

    def sse(b):
        (a, c), *_ = np.linalg.lstsq(_design(d, b), y, rcond=None)
        return float(((d**-b) * a + c - y) @ ((d**-b) * a + c - y))

    lo, hi = 1e-3, 3.0
    for _ in range(200):  # golden-section on b
        m1 = lo + 0.382 * (hi - lo)
        m2 = lo + 0.618 * (hi - lo)
        if sse(m1) < sse(m2):
            hi = m2
        else:
            lo = m1
    b = 0.5 * (lo + hi)
    (a, c), *_ = np.linalg.lstsq(_design(d, b), y, rcond=None)
    return b, float(a), float(c)


def predict(p, d):
    b, a, c = p
    return c + a * d**-b


def loo(rows):
    """Leave-one-out error of the fitted law, in nats."""
    out = []
    for i in range(len(rows)):
        rest = rows[:i] + rows[i + 1 :]
        out.append((rows[i][0], rows[i][1], float(predict(fit(rest), rows[i][0]))))
    return out


def per_doubling(p, d):
    """Nats bought by one more doubling of tokens at the given token count (negative = improvement)."""
    b, a, _ = p
    return -a * b * math.log(2.0) * d**-b


def main(_argv=None):
    out = {}
    for name, rows in SERIES.items():
        p = fit(rows)
        res = [float(predict(p, d) - y) for d, y in rows]
        print(f"{name}:  nats = {p[2]:.4f} + {p[1]:.4f} * D^-{p[0]:.4f}   (D in millions)")
        print(f"  in-sample max |resid| {max(abs(r) for r in res):.4f}")
        for d, y, pr in loo(rows):
            print(f"  LOO {d:6.1f}M  measured {y:.4f}  predicted {pr:.4f}  err {pr - y:+.4f}")
        for d in (100.0, 200.0, 400.0, 1000.0, 3000.0):
            print(f"  at {d:7.1f}M  value of another doubling {per_doubling(p, d):+.4f} nats")
        out[name] = {"b": p[0], "a": p[1], "c": p[2], "resid": res, "loo": [(d, y, pr) for d, y, pr in loo(rows)]}

    p = fit(SERIES["local b8 no levers"])
    d, y = ANNEALED
    pr = float(predict(p, d))
    print(
        f"\nlocal law extrapolated to the annealed point: {d:.0f}M measured {y:.4f}, predicted {pr:.4f}"
        f"  err {pr - y:+.4f}"
    )
    out["annealed"] = {"tokens": d, "measured": y, "predicted": pr}

    Path("logs/tokens_law.json").parent.mkdir(parents=True, exist_ok=True)
    Path("logs/tokens_law.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
