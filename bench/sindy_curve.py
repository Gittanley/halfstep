"""Can the loss curve be IDENTIFIED as an ODE, or must it be fitted?

MATH 1.37 says `L(s) = A + B s^-c`, equivalent to `dL/d ln s = -c (L - A)`, affine in `L`. That is a claim
about dynamics, so `pysindy` can identify it instead of `curve_law.fit_power` fitting it. This tool checks
whether identification actually works at the noise level the runs have, using a synthetic curve whose law is
known -- the only way to tell a fit from a coincidence.

    python -m bench.sindy_curve
"""

import glob
import json

import numpy as np
import pysindy as ps

from bench.curve_law import bins, fit_power


def curves(min_pts=2000):
    out = []
    for f in sorted(glob.glob("logs/*.json")):
        with open(f, encoding="utf-8") as fh:
            d = json.loads(fh.read())
        runs = d.get("runs") if isinstance(d, dict) else None
        if not isinstance(runs, dict):
            continue
        for rule, rs in runs.items():
            for r in rs:
                c = np.asarray(r.get("curve") or [], dtype=float)
                if c.size >= min_pts:
                    out.append((f, rule, c))
    return out


def level_fit_error(c, frac=0.25):
    """`curve_law`'s estimator on a curve, for comparison: exponent and tail prediction error."""
    n_fit = max(30, int(c.size * frac))
    s, ls = bins(c[:n_fit])
    a, b, cc = fit_power(s, ls)
    truth = float(c[-1])
    pred = a + b * float(c.size) ** (-cc)
    return cc, abs(pred - truth) / max(abs(float(c[0]) - truth), 1e-6)


def noise_of(c):
    """Residual sd of the best power law in level space ~ the eval noise per recorded point."""
    s, ls = bins(c, 400)
    a, b, cc = fit_power(s, ls)
    return float(np.std(ls - (a + b * s ** (-cc))))


def series(c, points=200, skip=0.02):
    """Log-spaced samples, each the mean of a window as wide as the local spacing (kills eval noise)."""
    n = c.size
    i0 = max(1, int(skip * n))
    idx = np.unique(np.round(np.exp(np.linspace(np.log(i0), np.log(n), points))).astype(int))
    v = np.empty(idx.size)
    for k, i in enumerate(idx):
        left = i - idx[k - 1] if k else idx[1] - idx[0]
        w = max(1, int(left // 2))
        v[k] = c[max(0, i - w) : min(n, i + w + 1)].mean()
    ln = np.log(idx + 1.0)  # steps are 1-based
    return np.exp(ln), v, np.gradient(v, ln)


def identify(v, dx, degree=2):
    """pysindy STLSQ on {1, L, L^2}; returns (coefs, r2_full, r2_affine)."""
    lib = ps.PolynomialLibrary(degree=degree, include_bias=True, include_interaction=True)
    model = ps.SINDy(optimizer=ps.STLSQ(threshold=0.0), feature_library=lib)
    model.fit(v.reshape(-1, 1), t=np.arange(v.size), x_dot=dx.reshape(-1, 1))
    coefs = model.coefficients().ravel()
    X = np.stack([np.ones_like(v)] + [v**k for k in range(1, coefs.size)], axis=1)  # by hand, see note
    pred = X @ coefs
    r2 = 1.0 - float(((dx - pred) ** 2).sum()) / max(float(((dx - dx.mean()) ** 2).sum()), 1e-30)
    lin = np.linalg.lstsq(X[:, :2], dx, rcond=None)[0]
    p1 = X[:, :2] @ lin
    r2_lin = 1.0 - float(((dx - p1) ** 2).sum()) / max(float(((dx - dx.mean()) ** 2).sum()), 1e-30)
    return coefs, r2, r2_lin


def attempt(c):
    _, v, dx = series(c)
    coefs, r2, r2_lin = identify(v, dx)
    c_s = -coefs[1] if abs(coefs[1]) > 1e-12 else float("nan")
    a_s = -coefs[0] / coefs[1] if abs(coefs[1]) > 1e-12 else float("nan")
    return c_s, a_s, r2, r2_lin


def main():
    rows = curves()
    noise = float(np.median([noise_of(c) for _, _, c in rows]))
    print("curves: %d; eval noise (power-law residual sd): %.4f nats" % (len(rows), noise))

    rng = np.random.default_rng(0)
    s = np.arange(1, 30001.0)
    truth = (2.0, 2.0, 0.190)  # A, B, c
    for label, z in (
        ("synthetic, no noise", truth[0] + truth[1] * s ** (-truth[2])),
        ("synthetic + %.3f noise" % noise, truth[0] + truth[1] * s ** (-truth[2]) + rng.normal(0, noise, s.size)),
    ):
        c_s, a_s, r2, r2_lin = attempt(z)
        c_l, err = level_fit_error(z)
        print(
            "  %-26s true c %.3f A %.2f | ODE c %.3f A %.2f (R2 affine %.3f) | level c %.3f, tail err %.4f"
            % (label, truth[2], truth[0], c_s, a_s, r2_lin, c_l, err)
        )

    cs, rs, amps = [], [], []
    for _, _, c in rows:
        c_s, a_s, r2, _ = attempt(c)
        if np.isfinite(c_s):
            cs.append(c_s)
            rs.append(r2)
            amps.append(a_s)
    cs, rs = np.asarray(cs), np.asarray(rs)
    print(
        "  recorded curves:            ODE c median %.2f (IQR %.2f..%.2f), R2 median %.3f"
        % (np.median(cs), *np.percentile(cs, [25, 75]), np.median(rs))
    )
    print(
        "\nVERDICT: %s"
        % (
            "identification works"
            if abs(cs[0] - truth[2]) / truth[2] < 0.1
            else "identification fails at this noise level -- fit the level curve (curve_law), do not differentiate it"
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
