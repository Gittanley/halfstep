"""Tests for the ternary code entropy: the packing floor is one measured number, not a search."""
import pytest

from bench.pack_price import code_entropy


def test_it_reproduces_the_measured_entropy_bound():
    # 34.2% zeros measured on the shipped block weights -> the measured bound 1.5847 bits / 0.1981 B per param
    assert abs(code_entropy(0.342) - 1.5847) < 5e-4
    assert abs(code_entropy(0.342) / 8 - 0.1981) < 5e-4


def test_a_pure_two_bit_code_is_what_it_is_compared_against():
    assert code_entropy(0.342) / 8 < 0.25  # the gain a real codec could ever claim on block weights
    assert code_entropy(0.5) == 1.5  # no zeros: three symbols, log2 3 = 1.585 would be a fair coin of +-1


def test_it_is_flat_in_the_zero_fraction_so_sparsity_is_not_a_size_lever():
    assert abs(code_entropy(0.10) - code_entropy(0.50)) < 0.15
    assert code_entropy(0.10) < code_entropy(0.342)


def test_it_rejects_an_impossible_fraction():
    for p in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            code_entropy(p)
