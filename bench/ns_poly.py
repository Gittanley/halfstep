"""The Newton-Schulz coefficients are a tuned object, not a constant: 3 fused steps can be made to beat 5 stock ones.

`trainer/csrc`-free maths: on a matrix with singular values s, one Muon iteration acts on each s as

    f(s) = a*s + b*s^3 + c*s^5        (because aa = x x^T has eigenvalues s^2)

so the quality of an orthonormalisation is a property of the POLYNOMIAL, measurable on a scalar grid with
no GPU and no training run. The shipped coefficients (3.4445, -4.7750, 2.0315) are tuned for five steps;
a different coefficient set can do the same job in three, which is 40% of the Muon overhead back.

    python -m bench.ns_poly          # refit for 1..5 steps and print the band each reaches
"""

import numpy as np
from scipy.optimize import minimize

A_STD, B_STD, C_STD = 3.4445, -4.7750, 2.0315
GRID = np.linspace(0.01, 1.0, 400)


def band(a, b, c, steps, grid=GRID):
    """Max distance from 1 over the grid after `steps` applications; the iteration is evaluated exactly."""
    s = grid.copy()
    for _ in range(steps):
        s = a * s + b * s**3 + c * s**5
    return float(np.max(np.abs(s - 1.0))), float(s.min()), float(s.max())


def band_multi(coef, steps, grid=GRID):
    """Same iteration with any odd-length coefficient vector: `coef[i]` multiplies `s**(2i+1)`.

    A length-`d` vector needs `d-1` squarings and `d-1` odd-power products, so `d` matmuls per step.
    That is what makes the frontier comparable: 4 steps of the quintic family and 3 steps of the
    degree-7 family both cost 12 matmuls.
    """
    s = grid.copy()
    for _ in range(steps):
        acc = np.zeros_like(s)
        p = s.copy()
        for c in coef:
            acc += c * p
            p = p * s * s
        s = acc
    return float(np.max(np.abs(s - 1.0))), float(s.min()), float(s.max())


def refit_multi(steps, deg, seed=0, restarts=8):
    """Minimax refit of a length-`deg` coefficient vector for a fixed step count."""
    rng = np.random.default_rng(seed)
    base = np.zeros(deg)
    base[: min(3, deg)] = (A_STD, B_STD, C_STD)[: min(3, deg)]
    best = None
    for _ in range(restarts):
        x0 = base * (1.0 + 0.25 * rng.standard_normal(deg)) if deg >= 3 else rng.normal(0, 1, deg)
        x0[0] = abs(x0[0]) + 0.5
        r = minimize(
            lambda v: band_multi(v, steps)[0],
            x0,
            method="Nelder-Mead",
            options={"maxiter": 6000, "xatol": 1e-10, "fatol": 1e-12},
        )
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun)


def objective(coef, steps, grid=GRID):
    return band(coef[0], coef[1], coef[2], steps, grid)[0]


def refit(steps, seed=0, restarts=12):
    """Derivative-free minimax (Nelder-Mead on the max error); the surface has flat valleys."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        x0 = np.array([A_STD, B_STD, C_STD]) * (1.0 + 0.25 * rng.standard_normal(3))
        x0[0] = abs(x0[0]) + 0.5
        r = minimize(
            lambda v: objective(v, steps),
            x0,
            method="Nelder-Mead",
            options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-12},
        )
        if best is None or r.fun < best.fun:
            best = r
    return best.x, float(best.fun)


def frontier(max_matmuls=24):
    """Best band per matmul budget: does a longer polynomial beat more steps of the quintic?"""
    out = {}
    for deg in (2, 3, 4):
        for steps in range(1, max_matmuls // deg + 1):
            coef, err = refit_multi(steps, deg)
            out.setdefault(deg * steps, []).append((deg, steps, err, tuple(np.round(coef, 4))))
    return out


def main():
    print("%-6s %-10s %-34s %-10s %s" % ("steps", "coefs", "(a, b, c)", "band", "s range"))
    for steps in (1, 2, 3, 4, 5):
        std = band(A_STD, B_STD, C_STD, steps)
        print(
            "%-6d %-10s (%.4f, %.4f, %.4f)  band %.4f  [%.3f, %.3f]"
            % (steps, "stock", A_STD, B_STD, C_STD, std[0], std[1], std[2])
        )
        coef, err = refit(steps)
        print("%-6s %-10s (%.4f, %.4f, %.4f)  band %.4f" % ("", "refit", coef[0], coef[1], coef[2], err))


if __name__ == "__main__":
    main()
