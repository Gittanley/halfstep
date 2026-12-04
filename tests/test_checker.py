"""The formula bench must notice drift, and its two cheapest identities must hold exactly.

`bench/checker.py` recomputes FORMAT rows from `ck.pt-090000.pt` (20 s), which is too slow for the fast
suite, so these tests pin the two things that could silently break it: the arithmetic identities, and the
self-check that proves a wrong formula actually fails.
"""

from __future__ import annotations

from bench import checker, gain_curve


def test_the_controller_round_trip_is_exact():
    for p in (0.0043, 0.08, 0.25, 0.5):
        da, dceil, above = checker.f18_f19_f20_controller(p)
        assert da < 1e-12, p
        assert dceil < 1e-12, p
        assert above


def test_the_gain_identities_hold():
    for a in (0.0, 0.5, 0.9315):
        dunit, dratio = checker.f21_f22_identities(a, gain_curve.bump_fraction(0.05))
        assert dunit < 1e-9, a
        assert dratio < 1e-9, a


def test_the_self_check_has_teeth(monkeypatch):
    """A formula scaled by 1.001 must exceed its tolerance, or the bench cannot catch drift at all."""
    clean = checker.f28_newton_schulz()
    assert clean < 1e-6
    monkeypatch.setattr(checker, "_BROKEN", True)
    assert checker.f28_newton_schulz() > 1e-6


def test_a_crashing_row_fails_instead_of_vanishing(monkeypatch):
    monkeypatch.setattr(checker, "_wrapped_matrix", lambda: (_ for _ in ()).throw(ValueError("no checkpoint")))
    rows = checker.rows()
    assert len(rows) == 1
    assert rows[0][1] == float("inf")
