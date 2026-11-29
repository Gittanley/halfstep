"""The step as one formula: `t = MACs / R`, with R a measured rate band rather than a constant.

PLAN X.7 item 4. MACs come from the shapes (6 per parameter per token, plus the attention score and
value products, which are not in the parameter count), times the rung's own batch and sequence. Times are
the recorded deterministic reference steps. One parameter, two rungs, and the residual is reported as a
band: a step price from this law is good to the spread, and that is the honest claim.

    python -m bench.step_cost          # per-rung rate, spread, VERDICT
"""

from __future__ import annotations

from trainer.configs import MICRO, REFERENCE, SMALL, TINY, Rung

RUNGS = {"tiny": TINY, "micro": MICRO, "small": SMALL, "reference": REFERENCE}

# Measured reference steps, deterministic: (rung, ms/step, where). Only the two compute-bound rungs are in
# the domain. `tiny` (31 ms for 4.5 G-MAC = 0.15 T-MAC/s) and `micro --no-deterministic` (16 ms) are
# launch- and host-bound paths; a MAC-rate law does not describe them and must not pretend to.
MEASURED_MS = {
    "small": (371.0, "tools/sched.py:STEP_MS (batch 12 x 512, wt2)"),
    "reference": (470.0, "docs/MEASURED.md 2026-11-19: fwd+bwd 430 ms + AdamW 16 ms + <1 ms"),
}


# The one-parameter law is short one term: optimizer work and launch latency do not scale with the MAC
# count, so at short context a MAC-only price is 23% low. Fit on the reference rung at seq 128/256/384/512
# (`bench.seq_scale.py`): t = MACs/0.849 T-MAC/s + 32.4 ms, worst error 4.2%, and a fit on the three short
# lengths predicts the 512 point to -5.4%.
R_TWO = 0.849e12
T0_MS = 32.4


def step_ms(r: Rung, rate: float = R_TWO, t0: float = T0_MS) -> float:
    """Two-term price of one step: compute time plus the fixed per-step cost, in ms."""
    return step_macs(r) / rate * 1e3 + t0


def step_macs(r: Rung) -> float:
    """Forward + backward MACs for one step, from the shapes rather than a rate table.

    3 MAC per parameter per token is the dense-training rule (6 FLOPs: 2 forward + 4 backward). Attention adds
    4 * B * T^2 * d for the scores and the value product: both are outside the parameter count, and both
    matter at the small rung's context of 512.
    """
    params = sum(p.numel() for p in _model(r).parameters())
    b, t = r.train.batch_size, r.train.seq_len
    return 3.0 * params * b * t + 4.0 * b * t * t * r.model.d


def _model(r: Rung):
    from trainer.model import TinyLM  # noqa: PLC0415 - torch is a heavy import for a formula module

    return TinyLM(r.model)


def check(low=0.70, high=0.86):
    """Verify the one-parameter law and print the band its prices carry.

    Efficiency rises with GEMM size (the reference rung's matmuls are larger on the same kernels), so a
    single rate prices an architecture change at the mean, not at either end.
    """
    print("%-10s %10s %10s %12s %8s" % ("rung", "G-MAC", "meas ms", "T-MAC/s", "attn"))
    rates = {}
    for name, (ms, _src) in MEASURED_MS.items():
        r = RUNGS[name]
        macs = step_macs(r)
        rates[name] = macs / (ms / 1e3)
        attn = 4.0 * r.train.batch_size * r.train.seq_len**2 * r.model.d
        print("%-10s %10.1f %10.1f %12.3f %7.1f%%" % (name, macs / 1e9, ms, rates[name] / 1e12, 100 * attn / macs))
    mean = sum(rates.values()) / len(rates)
    spread = max(rates.values()) / min(rates.values()) - 1.0
    in_band = all(low <= v / 1e12 <= high for v in rates.values())
    print(
        "\nmean rate %.3f T-MAC/s, spread %.1f%% between rungs, so a step price carries +/-%.0f%%"
        % (mean / 1e12, 100 * spread, 100 * spread / 2)
    )
    print(
        "VERDICT %s: %d compute-bound rungs, rate band %.2f-%.2f T-MAC/s"
        % ("PASS" if in_band else "FAIL", len(MEASURED_MS), low, high)
    )
    return in_band, mean, spread


if __name__ == "__main__":
    import sys

    ok, *_ = check()
    sys.exit(0 if ok else 1)
