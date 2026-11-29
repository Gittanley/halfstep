"""The step price is one term: `t = MACs / R`, and its MAC count must not silently double-count."""

from __future__ import annotations

from bench.step_cost import RUNGS, check, step_macs


def test_macs_are_three_per_parameter_per_token():
    """6 FLOPs is 3 MACs. Counting 6 here inflates the rate to 2.96 TFLOP/s, above the card's 1.88."""
    r = RUNGS["reference"]
    params = sum(p.numel() for p in __import__("trainer.model", fromlist=["TinyLM"]).TinyLM(r.model).parameters())
    dense = 3.0 * params * r.train.batch_size * r.train.seq_len
    assert abs(step_macs(r) - dense) / dense < 0.02  # attention is ~1% at this shape


def test_the_rate_band_holds_on_the_measured_rungs():
    ok, rate, spread = check()
    assert ok, "rate left the 0.70-0.86 T-MAC/s band"
    assert spread < 0.15, spread
