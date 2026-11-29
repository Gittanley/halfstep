"""The slope identity must reproduce a power law and must break on a curve that is not one."""

import numpy as np

from bench.curve_law import bins, fit_power
from bench.slope_law import local_slopes


def identity_err(y, fit_frac=0.6):
    """Median relative error of the in-window slope against c*(L - A); the max is dominated by the last
    window, where the slope is tiny, so it cannot separate an exact law from a broken one."""
    nb = int(y.size * fit_frac)
    a, _, c = fit_power(*bins(y[:nb]))
    errs = [abs(c * (lc - a) - m) / max(abs(m), 1e-9) for _, lc, m in local_slopes(y)]
    return float(np.median(errs))


def test_identity_tracks_a_power_law_and_refuses_a_knee():
    s = np.arange(1, 20001, dtype=float)
    clean = identity_err(2.0 + 3.0 * s ** (-0.19))
    knee = identity_err(9.0 - 1.2 * np.log(s) + 0.8 * np.exp(-s / 300.0))
    assert clean < 0.02, clean  # the fitted asymptote is not the true one, so not exact
    assert knee > 2.0 * clean, (knee, clean)  # a curve with a knee is described much worse
