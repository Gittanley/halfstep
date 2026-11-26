"""bench/mre_law.py -- a closed form for the quantiser's relative error, instead of a fitted curve.

The deployed grid (`trainer/qat.py::quantize_ste`) halves its width to `k` row standard deviations with
`k = min(4, 1 + 0.4*log2 L)` and spaces `L` levels evenly inside `[-k*sigma, +k*sigma]`. With `s = 2*k*sigma/L`
the error of a value that lands inside the grid is uniform on `[-s/2, s/2]`, so its mean absolute value is
`s/4` and its contribution to the mean relative error is

    in_range(L) = (s/4) * P(|x| <= k*sigma) / E|w|  =  (k / (2L)) * P(|x| <= k*sigma) * sqrt(pi/2)

(the last factor because `E|w| = sigma*sqrt(2/pi)` for a Gaussian). Values outside the grid are clipped to
the edge level, which sits half a step inside the grid edge, and contribute

    clip(L) = E[ (|x| - k*sigma + s/2) ; |x| > k*sigma ] / E|w|.

Both terms are exact integrals of the Gaussian; `mre_theory` evaluates the total by quadrature, `mre_closed`
uses the closed form above.

The earlier symbolic fit (`docs/MEASURED.md`, MRE ~ 94/sqrt(L) - 8.8, 12.9% relative error) was fitting the
wrong family: the truth is **1/L** in the in-range term, and the ladder only looks like a square root because
the three smallest levels are dominated by clipping.

    python -m bench.mre_law
"""

import math

import numpy as np

E_ABS_NORMAL = math.sqrt(2.0 / math.pi)  # 0.7978845608

# Measured ladder on real tensors (docs/MEASURED.md, `trainer/qat.py` grid): levels -> mean relative error.
MEASURED = {2: 0.604, 3: 0.444, 4: 0.393, 8: 0.207, 16: 0.112, 64: 0.034, 255: 0.010}

LEVELS_K = (2, 3, 4, 8, 16, 64, 255, 1024)


def k_of(levels):
    """Half-width of the grid in row standard deviations, exactly as `quantize_ste` chooses it."""
    return min(4.0, 1.0 + 0.4 * math.log2(levels))


def _quad(n=2_000_001, span=12.0):
    x = np.linspace(-span, span, n)
    phi = np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    return x, phi, float(x[1] - x[0])


def mre_theory(levels, k=None):
    """Exact (quadrature) relative error: in-range rounding plus clipping onto the edge LEVELS."""
    k = k_of(levels) if k is None else k
    x, phi, dx = _quad()
    step = 2.0 * k / levels
    idx = np.clip(np.floor((x + k) / step), 0, levels - 1)
    q = -k + (idx + 0.5) * step  # nearest level, which for outside values is the edge level
    inside = np.abs(x) <= k
    w = phi * dx
    err_in = float((w[inside] * np.abs(x[inside] - q[inside])).sum() / E_ABS_NORMAL)
    err_out = float((w[~inside] * np.abs(x[~inside] - q[~inside])).sum() / E_ABS_NORMAL)
    return {"total": err_in + err_out, "in_range": err_in, "clip": err_out, "p_in": float(w[inside].sum())}


def mre_closed(levels, k=None):
    """The same number from the closed form: (k/(2L)) * P_in * sqrt(pi/2) + clip."""
    k = k_of(levels) if k is None else k
    p_in = math.erf(k / math.sqrt(2.0))
    in_range = 0.5 * k / levels * p_in * math.sqrt(math.pi / 2.0)
    x, phi, dx = _quad()
    step = 2.0 * k / levels
    out = np.abs(x) > k
    clip = ((phi[out] * (np.abs(x[out]) - k + 0.5 * step)).sum() * dx) / E_ABS_NORMAL
    return {"total": in_range + clip, "in_range": in_range, "clip": clip, "p_in": p_in}


def k_star(levels, ks=None):
    """The width that minimises the relative error at this level count (grid search, step 0.05)."""
    ks = np.arange(0.5, 6.0001, 0.05) if ks is None else np.asarray(ks, dtype=float)
    vals = np.array([mre_theory(levels, k=float(k))["total"] for k in ks])
    i = int(vals.argmin())
    return float(ks[i]), float(vals[i])


def main(_argv=None):
    print(" L      k   closed  in-range    clip   theory  measured   rel.err")
    for levels, meas in MEASURED.items():
        c = mre_closed(levels)
        th = mre_theory(levels)["total"]
        print(
            "%3d %6.2f %8.4f %9.4f %7.4f %8.4f %9.4f %+8.1f%%"
            % (levels, k_of(levels), c["total"], c["in_range"], c["clip"], th, meas, 100.0 * (c["total"] - meas) / meas)
        )
    print("")
    print("At four levels and above the in-range rounding term IS the error; the clip term is what makes")
    print("the ladder look like a square root at the small end.")
    print("")
    print(" L  k_deployed   k*    MRE(k*)  MRE(deployed)  excess")
    for levels in LEVELS_K:
        kk, best = k_star(levels)
        here = mre_theory(levels, k=k_of(levels))["total"]
        print(
            "%4d %10.2f %5.2f %9.4f %13.4f %+7.1f%%"
            % (levels, k_of(levels), kk, best, here, 100.0 * (here / best - 1.0))
        )
    print("")
    print("The deployed width is optimal up to eight levels and up to 19% too wide at 255.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
