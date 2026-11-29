"""The composition law: one form, one constant per optimizer."""

from __future__ import annotations

import bench.compose_law as law


def test_the_damage_term_uses_the_measured_cosine_not_a_fitted_one():
    # Both families carry a MEASURED cosine (bench.muon_shape for Muon's orthogonalised step, the STE gradient
    # cosine under AdamW), so the single free constant is kappa and the form itself is being tested.
    for p in law.PAIRS:
        assert 0.0 < p.cos < 1.0
    kappa = {opt: law.fit([p for p in law.PAIRS if p.opt == opt]) for opt in ("muon", "adam")}
    assert 3.0 < kappa["muon"] < 3.4
    assert 0.8 < kappa["adam"] < 1.1


def test_the_orthogonalising_optimizer_pays_three_times_the_interaction():
    kappa_muon = law.fit([p for p in law.PAIRS if p.opt == "muon"])
    kappa_adam = law.fit([p for p in law.PAIRS if p.opt == "adam"])
    assert kappa_muon / kappa_adam > 2.5
    # And the same form closes both families to well under the 0.0107-nat seed floor.
    for opt, kappa in (("muon", kappa_muon), ("adam", kappa_adam)):
        worst = max(abs(p.interaction - p.damage(kappa)) for p in law.PAIRS if p.opt == opt)
        assert worst < 0.01


def test_the_cli_verdict_passes():
    assert law.main() == 0
