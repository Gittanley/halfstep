import numpy as np
import pytest

from trainer.head_factor import (
    Pages,
    flat_params,
    full_logprobs,
    level_logits,
    macs,
    params,
    savings,
)

CFG = Pages(vocab=8192, d_model=512, n_pages=64, per_page_offsets=True)


def test_pages_partition_every_token_exactly_once():
    for t in (0, 1, 127, 128, 8191):
        p, o = CFG.page_of(t), CFG.offset_of(t)
        assert 0 <= p < CFG.n_pages and 0 <= o < CFG.off_size
        assert p * CFG.off_size + o == t
    assert CFG.off_size * CFG.n_pages == CFG.vocab


def test_vocab_must_divide_evenly():
    with pytest.raises(ValueError):
        Pages(vocab=8192, d_model=512, n_pages=100)   # 8192 % 100 = 92


def test_per_page_nll_saving_is_43x():
    """The headline number. Training NLL needs only the true page offset."""
    assert flat_params(8192, 512) == 4_194_304
    assert macs(CFG, "nll") == 64 * 512 + 128 * 512          # 98,304
    assert savings(CFG, "nll") == pytest.approx(42.67, abs=0.01)


def test_per_page_offsets_save_nothing_for_a_full_distribution():
    """An arithmetic coder needs every page offset, so the per-page variant saves
    nothing - and in fact costs the page table on top of the flat head."""
    assert macs(CFG, "full") == flat_params(8192, 512) + 64 * 512
    assert savings(CFG, "full") < 1.0


def test_shared_offsets_make_a_full_distribution_43x_cheaper():
    shared = Pages(vocab=8192, d_model=512, n_pages=64, per_page_offsets=False)
    assert macs(shared, "full") == 64 * 512 + 128 * 512       # 98,304
    assert savings(shared, "full") == pytest.approx(42.67, abs=0.01)
    # and it costs capacity: 98k parameters instead of 4.19M
    assert params(shared)["total"] == 98_304
    # the per-page variant is the flat head plus a page table, never less
    assert params(CFG)["total"] == flat_params(8192, 512) + 64 * 512


def test_level_logits_shapes():
    h = np.random.RandomState(0).randn(512).astype(np.float32)
    pt = np.random.RandomState(1).randn(64, 512).astype(np.float32)
    ot = np.random.RandomState(2).randn(128, 512).astype(np.float32)
    p, o = level_logits(h, pt, ot)
    assert p.shape == (64,) and o.shape == (128,)


def test_full_distribution_is_normalised_in_both_variants():
    h = np.random.RandomState(0).randn(512).astype(np.float32)
    pt = np.random.RandomState(1).randn(64, 512).astype(np.float32)
    rng = np.random.RandomState(2)
    for per_page in (True, False):
        ot = rng.randn(64, 128, 512).astype(np.float32) if per_page else rng.randn(128, 512).astype(np.float32)
        pg = Pages(vocab=8192, d_model=512, n_pages=64, per_page_offsets=per_page)
        lp = full_logprobs(h, pt, ot, pg)
        assert lp.shape == (8192,)
        assert np.exp(lp).sum() == pytest.approx(1.0, abs=1e-4)


def test_shared_offsets_cost_capacity_and_that_is_measurable():
    """Pages differ only in their prior when the offset table is shared, so the
    distribution has page-constant offset structure. Demonstrated, not asserted."""
    h = np.random.RandomState(0).randn(512).astype(np.float32)
    pt = np.random.RandomState(1).randn(64, 512).astype(np.float32)
    ot = np.random.RandomState(2).randn(128, 512).astype(np.float32)
    shared = Pages(vocab=8192, d_model=512, n_pages=64, per_page_offsets=False)
    grid = full_logprobs(h, pt, ot, shared).reshape(64, 128)
    # every row is the same offset distribution shifted by the row prior
    deltas = grid - grid[0][None, :]
    # residual is float32 cancellation noise on log-space sums, not structure
    assert np.abs(deltas - deltas[:, :1]).max() < 1e-4
