"""The ladder verdict must be able to fail: growth below the noise floor is not a trend."""

from __future__ import annotations

from bench.damage_ladder import report


def _rows(rel):
    return [{"step": i * 5000, "rel": r, "snr": 17.0, "scale": 0.05, "zero": 0.0} for i, r in enumerate(rel)]


def test_reports_pass_only_above_the_noise_floor(capsys):
    assert report(_rows([0.01, 0.011, 0.012, 0.02, 0.031, 0.045])) == 0
    assert report(_rows([0.02, 0.02, 0.0201, 0.0202, 0.0203, 0.0204])) == 1
    assert "noise floor" in capsys.readouterr().out


def test_non_monotone_ladder_fails_even_when_it_ends_high(capsys):
    assert report(_rows([0.01, 0.03, 0.02, 0.02, 0.05, 0.06])) == 1
    assert "VERDICT FAIL" in capsys.readouterr().out
