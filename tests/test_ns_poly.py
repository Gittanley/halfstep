import numpy as np

from bench import ns_poly


def test_band_of_the_identity_map_is_the_distance_from_one():
    assert ns_poly.band(1.0, 0.0, 0.0, 3) == (float(np.max(np.abs(ns_poly.GRID - 1))), float(ns_poly.GRID.min()), 1.0)


def test_four_refit_steps_beat_five_stock_steps():
    stock5 = ns_poly.band(ns_poly.A_STD, ns_poly.B_STD, ns_poly.C_STD, 5)[0]
    refit4 = ns_poly.band(3.1874, -4.4350, 2.1379, 4)[0]
    assert refit4 < stock5 / 2.0, (refit4, stock5)


def test_the_coefficients_muon2_ships_are_the_fitted_ones():
    from bench.muon2 import COEFS

    assert COEFS["refit4"] == (3.1874, -4.4350, 2.1379)
    assert ns_poly.band(*COEFS["refit5"], 5)[0] < 0.05
    assert ns_poly.band(*COEFS["stock"], 5)[0] > 0.3
