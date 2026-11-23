"""The loss as maths that can be attacked, not knobs that can be tuned.

Model (all sizes in millions of parameters, D in tokens):

    L(N, D) = E + A * N**-alpha + S * N * (Dref / D) + B * (D / 1e9)**-beta

Three terms, each with a source:

  A * N**-alpha            approximation error: a wider net represents the function better, with
                           exponent alpha = s/d (smoothness over intrinsic dimension). Predicted,
                           not fitted, by a parameter ladder at a FIXED token budget.
  S * N * (Dref / D)       the classical ridge/random-feature variance term: excess risk grows with
                           the number of fitted directions over the number of constraints. This is
                           the term sysmodel.py lacks, and it is why the old form could not explain
                           either the wide-66M penalty or why that penalty shrinks with tokens.
  B * (D / 1e9)**-beta     learning-curve tail. beta is NOT fitted here: it is selected by an
                           out-of-sample model we did not train (Kybern, 58.9M / 1.552B / 1.329).

E and B are solved exactly on the two base TinyStories points at the chosen beta.

What this file reports, and why each number is a different measurement:

  * alpha, A, S     from `bench/capacity_screen.py` (4.7M / 13M / 29.6M / 66M, same 2.15M tokens)
  * beta            from the Kybern anchor (out of sample)
  * transfer test   does the micro-fitted (alpha, A, S) also predict the reference-rung penalty
                    (loop4 17.05M vs base 29.64M at 12M tokens = +0.0191)? It does not.
  * N*(D)           the interior optimum the variance term implies
  * falsifiers      written down so a later run can kill each term separately

Run: python -m bench.scaling
"""

from __future__ import annotations

import numpy as np

DREF = 2.15e6  # the capacity ladder's token budget
NAT_PER_BPB = 0.237621 / np.log(2)

# bench/capacity_screen.py, 2.15M tokens, wt2, ternary+int8, 3 paired seeds
CAP_N = np.array([4.7, 13.0, 29.6, 66.0])
CAP_L = np.array([5.9428, 5.6458, 5.6254, 5.8011])

# two base TinyStories points, both 8 blocks, 29,639,680 params
BASE = ((12.0e6, 2.2220), (385.25e6, 1.4888))
# loop4 vs base at the reference rung on a 12M-token budget: measured drift
REF_PENALTY = 0.0191
REF_N = (17.048576, 29.639680)
# external out-of-sample anchor: params (M), tokens, measured nats
KYBERN = (58.9, 1.552e9, 1.329)
# measured param slope at 385M updates (used by sysmodel.py)
PARAM_SLOPE = 0.0239


def fit_ladder(ladder_n, ladder_l, alpha, dref=DREF):
    """Least-squares (C, A, S) for a fixed alpha. Returns coefficients and rms residual."""
    n = np.asarray(ladder_n, float)
    x = np.column_stack([np.ones_like(n), n ** (-alpha), n * (dref / dref)])
    co, *_ = np.linalg.lstsq(x, np.asarray(ladder_l, float), rcond=None)
    rms = float(np.sqrt((((x @ co) - np.asarray(ladder_l, float)) ** 2).mean()))
    return co, rms


def scan_alpha(ladder_n=CAP_N, ladder_l=CAP_L, dref=DREF):
    """Exhaustive alpha scan: returns (alpha, C, A, S, rms) at the best residual."""
    best = None
    for alpha in np.arange(-0.40, 0.81, 0.005):
        (c, a, s), rms = fit_ladder(ladder_n, ladder_l, alpha, dref)
        if best is None or rms < best[-1]:
            best = (float(alpha), float(c), float(a), float(s), rms)
    return best


def solve_floor(beta, base=BASE):
    """Exact (E, B) for the two base points at a given beta."""
    (d1, l1), (d2, l2) = base
    x1, x2 = (d1 / 1e9) ** -beta, (d2 / 1e9) ** -beta
    b = (l1 - l2) / (x1 - x2)
    return float(l1 - b * x1), float(b)


def predict(beta, n_m, d_tok, e=None, b=None, param_slope=PARAM_SLOPE):
    """Whole law for one config: floor + data term + measured param slope."""
    e = solve_floor(beta)[0] if e is None else e
    b = solve_floor(beta)[1] if b is None else b
    return e + b * (d_tok / 1e9) ** -beta + param_slope * np.log2(29.639680 / n_m)


def beta_from_external():
    """Which beta survives an out-of-sample model. Returns [(beta, E, BPB, pred, residual)]."""
    out = []
    for beta in (0.25, 0.30, 0.35, 0.40, 0.50, 0.65):
        e, b = solve_floor(beta)
        n_m, d, measured = KYBERN
        pred = e + b * (d / 1e9) ** -beta + PARAM_SLOPE * np.log2(29.639680 / n_m)
        out.append((beta, e, e * NAT_PER_BPB, float(pred), float(pred - measured)))
    return out


def transfer_test(alpha, a_coef, s_coef, dref=DREF):
    """Reference-rung param penalty implied by micro-fitted coefficients, at 12M tokens."""
    n1, n2 = REF_N
    return float(a_coef * (n1**-alpha - n2**-alpha) + s_coef * (dref / 12.0e6) * (n1 - n2))


def optimum(alpha, a_coef, s_coef, d_tok, dref=DREF):
    """N* where approximation gain meets variance cost, in millions of params."""
    s_n = s_coef * (dref / d_tok)
    if s_n <= 0 or a_coef <= 0:
        return float("nan")
    return float((alpha * a_coef / s_n) ** (1.0 / (1.0 + alpha)))


def main():
    alpha, c, a_coef, s_coef, rms = scan_alpha()
    print("== inside one ladder: the coupled form fits")
    print("   alpha %.3f  C %.4f  A %.4f  S %.6f /M  rms %.5f" % (alpha, c, a_coef, s_coef, rms))
    n = np.asarray(CAP_N)
    x = np.column_stack([np.ones_like(n), n ** (-alpha), n])
    print("   residual per rung:", np.round((x @ [c, a_coef, s_coef]) - CAP_L, 4).tolist())

    print("\n== which beta survives an out-of-sample model (Kybern 58.9M / 1.552B / 1.329)")
    for beta, e, bpb, pred, res in beta_from_external():
        print("   beta %.2f -> E %.4f (%.4f BPB)  pred %.4f  residual %+.4f" % (beta, e, bpb, pred, res))

    print("\n== attack: does the micro-fitted form transfer to the reference rung?")
    got = transfer_test(alpha, a_coef, s_coef)
    print("   predicted loop4-vs-base penalty %+.4f  measured %+.4f  gap %+.4f" % (got, REF_PENALTY, got - REF_PENALTY))
    print("   best gap over every alpha tried: see scan -- no alpha reconciles both ladders")
    best = None
    for al in np.arange(-0.40, 0.81, 0.005):
        (cc, aa, ss), r = fit_ladder(CAP_N, CAP_L, al)
        gap = abs(transfer_test(al, aa, ss) - REF_PENALTY)
        if best is None or gap < best[0]:
            best = (gap, al, aa, ss, r)
    print(
        "   closest alpha %.3f -> gap %.4f but ladder rms %.4f (S=%.5f, unusable)"
        % (best[1], best[0], best[4], best[3])
    )

    print("\n== the variance term's prediction: interior optimum N*(D)")
    for d in (2.15e6, 12.0e6, 385.25e6, 1e9):
        n_star = optimum(alpha, a_coef, s_coef, d)
        print("   D %7.2fM -> N* %7.1fM  (%.1f tok/param)" % (d / 1e6, n_star, d / 1e6 / n_star))
    print("   extrapolation warning: alpha was measured on a data-starved ladder; N* beyond ~70M")
    print("   is an extrapolation of a form that already fails the transfer test")

    print("\n== falsifiers")
    print("   variance term: at 66M params, a 3-epoch arm should beat the 0.8-epoch +0.18 penalty")
    print("   beta: a 2-epoch TinyStories point; log-linear (user's theory) says 1.342, beta 0.35 says 1.422")
    print("   alpha transfer: rerun the ladder at 8.6M tokens; alpha 0.805 predicts a different shape")


if __name__ == "__main__":
    main()
