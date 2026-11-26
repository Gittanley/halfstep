"""Cutting corners that cost nothing: price every algebraic simplification of the ternary hot path.

User goal (m18512): "in order to improve and cut corners (like, we can remove somewhere on square root
without losing anything), we need to examine and measure everything we can."

Each case is a pair (reference, candidate) evaluated on the real coordinates in `data/ste_dump.npz`
(`w`, `g`, `m`, `v`, `tensor`, 921,600 coords from a shipped-config AdamW run). A case is EXACT when the
two agree to <= 2 ulp in float64, FREE when they agree after float32 rounding of an exact identity, and
PRICED when they differ: then the table reports how much of the value that difference is worth.

    python -m bench.exact_simplify
"""

import numpy as np

DUMP = "data/ste_dump.npz"
B1, B2 = 0.9, 0.95
C, B = 0.1119, 4.2017
A, S, T = 0.5, 0.05, 0.5
ROWS = 512


def load():
    d = np.load(DUMP)
    w, g, m, v = (d[k].astype(np.float64) for k in ("w", "g", "m", "v"))
    n = (len(w) // ROWS) * ROWS
    return [x[:n].reshape(-1, ROWS) for x in (w, g, m, v)]


def bump(w, s=S, t=T):
    gamma = np.abs(w).mean(axis=1, keepdims=True).clip(1e-12)
    r = np.abs(w) / gamma
    return np.exp(-(((r - t) / s) ** 2))


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-30)))


def ulp64(a, b):
    """Max difference in float64 ulps."""
    return float(np.max(np.abs(a - b) / np.maximum(np.spacing(np.abs(b)), 1e-300)))


def case_normaliser(w):
    """`mean(k)` for a row is `1 + a*(2*mean(g_bump) - 1)`: the k tensor is never needed for the norm."""
    gb = bump(w)
    k = 1.0 + A * (2.0 * gb - 1.0)
    ref = k.mean(axis=1, keepdims=True)
    cand = 1.0 + A * (2.0 * gb.mean(axis=1, keepdims=True) - 1.0)
    return "E1 normaliser from mean(g), not from k", rel(cand, ref), ulp64(cand, ref)


def case_bias(g, m, v, step=100):
    """`mh = m/(1-b1^t)`, `vh = v/(1-b2^t)` factor into one scalar per step.

    (mh + c*g)/sqrt(vh + (g/b)^2) = sqrt(1-b2^t)/(1-b1^t) * (m + c*(1-b1^t)*g)/sqrt(v + (1-b2^t)*(g/b)^2)
    so the kernel can drop both bias-correction divisions and fold the scalar into the step size.
    """
    c1 = 1.0 - B1**step
    c2 = 1.0 - B2**step
    mh, vh = m / c1, v / c2
    ref = (mh + C * g) / np.sqrt(vh + (g / B) ** 2)
    cand = np.sqrt(c2) / c1 * (m + C * c1 * g) / np.sqrt(v + c2 * (g / B) ** 2)
    return "E2 bias corrections fold into the step size", rel(cand, ref), ulp64(cand, ref)


def case_gamma_reuse(w):
    """`r = |w|/gamma` and `r = |w/gamma|` are the same tensor: one division, not two."""
    gamma = np.abs(w).mean(axis=1, keepdims=True).clip(1e-12)
    ref = np.abs(w) / gamma
    cand = np.abs(w / gamma)
    return "E3 reuse the gamma division for the bump radius", rel(cand, ref), ulp64(cand, ref)


def case_drop_q(g, m, v, step=100):
    """The corner under the square root: drop `(g/b)^2` from `v + (g/b)^2`.

    Returns the fraction of coordinates whose update moves < 1e-7 (free), and the fraction that moves
    more than 1% (a real error). A simplification is only free where the first number is ~1.
    """
    c1, c2 = 1.0 - B1**step, 1.0 - B2**step
    ref = (m / c1 + C * g) / np.sqrt(v / c2 + (g / B) ** 2)
    cand = (m / c1 + C * g) / np.sqrt(np.maximum(v / c2, 1e-30))
    d = np.abs(cand - ref) / np.maximum(np.abs(ref), 1e-30)
    return "E4 drop (g/b)^2 under the sqrt", float((d < 1e-7).mean()), float((d > 1e-2).mean())


def case_linear_sqrt(g, m, v, step=100):
    """sqrt(v + q) = sqrt(v) * sqrt(1 + q/v) ~ sqrt(v) * (1 + q/(2v)): first-order in q/v."""
    c1, c2 = 1.0 - B1**step, 1.0 - B2**step
    q = c2 * (g / B) ** 2
    ref = (m / c1 + C * g) / np.sqrt(v / c2 + (g / B) ** 2)
    sv = np.sqrt(v / c2)
    cand = (m / c1 + C * g) / (sv * (1.0 + 0.5 * q / np.maximum(v / c2, 1e-30)))
    return "E5 first-order sqrt expansion", rel(cand, ref), ulp64(cand, ref)


def case_tri(w, s=S, t=T):
    """exp(-u^2) vs the expansion-free triangular bump (1-u)+: cheaper, and NOT the same function."""
    gamma = np.abs(w).mean(axis=1, keepdims=True).clip(1e-12)
    u = np.abs((np.abs(w) / gamma - t) / s)
    gauss = np.exp(-(u**2))
    tri = np.clip(1.0 - u, 0.0, None)
    return (
        "E6 triangular bump instead of gauss",
        float(np.max(np.abs(tri - gauss))),
        float((np.abs(tri - gauss) > 1e-2).mean()),
    )


def main():
    w, g, m, v = load()
    rows = [
        case_normaliser(w),
        case_bias(g, m, v),
        case_gamma_reuse(w),
    ]
    print("%-46s %12s %10s" % ("case", "max rel", "max ulp"))
    for name, r, u in rows:
        verdict = "EXACT" if u <= 2 else ("FREE" if r < 1e-10 else "PRICED")
        print("%-46s %12.3e %10.3f  %s" % (name, r, u, verdict))
    name, free, bad = case_drop_q(g, m, v)
    print("%-46s free %.4f of coords, >1%% error %.4f  PRICED" % (name, free, bad))
    name, r, u = case_linear_sqrt(g, m, v)
    print("%-46s %12.3e %10.3f  PRICED" % (name, r, u))
    e6 = case_tri(w)
    print("%-46s max abs diff %.4f, >1%% of coords %.4f  PRICED" % (e6[0], e6[1], e6[2]))


if __name__ == "__main__":
    main()
