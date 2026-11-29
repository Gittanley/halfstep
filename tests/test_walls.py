"""The throughput table must stay anchored to measured walls, and must not be read across rungs."""

from __future__ import annotations

import bench.walls as walls


def test_the_hero_run_throughput_is_reproduced_from_its_own_log():
    # logs/train_resume.log: 4,545 steps in 2,085.9 s at batch 8 x ctx 512 -> 8,925 tok/s.
    assert abs(walls.tok_per_s("reference") - 8925.0) < 50.0
    assert walls.tok_per_step("reference") == 4096
    assert walls.RUNGS["reference"]["params"] == 29_639_680


def test_tok_per_s_does_not_order_the_rungs_but_the_mac_rate_does():
    # micro reads 4.4x the tok/s of the reference rung while doing less work per second: quoting tok/s
    # across rungs is the mistake this module exists to prevent.
    assert walls.tok_per_s("micro") > 3.0 * walls.tok_per_s("reference")
    assert walls.tmac_s("micro") < walls.tmac_s("reference")
    assert walls.tmac_s("reference") < 0.94  # the card's fp32 SIMT ceiling, never exceeded by a measured wall


def test_the_cli_verdict_passes():
    assert walls.main() == 0
