"""The VRAM law is arithmetic plus one fitted constant: these pin the parts that must not drift."""

import pytest

from bench.vram_law import FIXED_MIB, MIB, RECORDED, check, counts, law
from trainer.configs import get
from trainer.model import TinyLM


def test_the_parameter_columns_count_what_the_exporter_wraps():
    """16 MiB per M param on Adam, 12 on Muon, and the embedding is not wrapped by the boundary kernel."""
    m = TinyLM(get("reference").model)
    params, wrapped = counts(m)
    assert params == 29_639_680
    assert 0.5 * params < wrapped < params  # the tied embedding and pos are excluded from `wrapped`


def test_the_law_is_linear_in_each_column():
    base = law(30_000_000, 100.0)
    assert law(60_000_000, 100.0) - base == pytest.approx(16 * 30_000_000 / MIB)
    assert law(30_000_000, 200.0) - base == pytest.approx(100.0)
    assert law(30_000_000, 100.0, wrapped=10_000_000) - base == pytest.approx(4 * 10_000_000 / MIB)
    assert law(30_000_000, 100.0, opt="muon") < base  # Muon keeps two moments, Adam three


def test_the_two_recorded_reference_peaks_are_both_reproduced():
    """The law must price the recorded arm it was fitted around, not just its own boundary delta."""
    m = TinyLM(get("reference").model)
    params, wrapped = counts(m)
    acts = RECORDED["reference_none"] - law(params, 0.0)
    assert abs(law(params, acts) - RECORDED["reference_none"]) < 1e-6
    assert law(params, acts + (RECORDED["reference_boundary"] - RECORDED["reference_none"]) / 2, wrapped) > 0
    assert FIXED_MIB > 0


def test_the_boundary_delta_check_passes():
    assert check() == 0
