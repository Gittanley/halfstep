"""Do the 4-iteration refit coefficients orthonormalise REAL gradients better, or only inside their grid?

`bench/ns_poly.py` refits the quintic on the scalar grid `s in [0.01, 1]` (Muon's normalised input always
has `s_max <= 1`). The refit-4 triple (3.187437, -4.434959, 2.13789) reaches a band of 0.1206 against the
shipped stock-5's 0.3182 - more accurate for 12 matmuls instead of 15, and NS is 34.8% of the reference
step (MEASURED 18:15), so it would be worth about `0.572*ln(1.348/1.28) = 0.03` nats of step time alone.

Two things can go wrong with that argument, and only measurement settles either. A minimax fit is good only
inside its interval, and real gradients are far more ill-conditioned than the grid assumes: this tool
measures both maps on the actual first-step gradients of the actual rungs, splitting the error by whether
the input direction was inside the fitted grid.

    python -m bench.ns_real                 # CPU, ~40 s, no GPU
    python -m bench.ns_real --rungs micro small reference
"""

from __future__ import annotations

import argparse

import torch

from bench.spectrum_edge import _grads
from trainer.loop import NS_REFIT4, NS_STOCK, newton_schulz5

GRID_LO = 0.01  # the interval `bench/ns_poly.py` refits on


def errors(grad, sv_in, steps, coefs):
    """(in-grid mean |s-1|, below-grid mean |s-1|, below-grid energy share) for one matrix.

    The quintic map is a polynomial in `x x^T`, so it moves singular values and leaves the singular VECTORS
    alone: input and output spectra align index by index. A direction whose input sigma is 1e-4 can reach at
    most `3.44**steps * 1e-4` (0.048 after five steps), so below-grid directions are unrecoverable by ANY
    coefficients - they are reported separately instead of polluting the comparison.
    """
    inside = sv_in >= GRID_LO
    out = torch.linalg.svdvals(newton_schulz5(grad, steps, coefs))
    err = (out - 1.0).abs()
    below_share = float("nan")
    if not bool(inside.all()):
        below_share = float((out[~inside] ** 2).sum() / (out**2).sum())
    return (
        float(err[inside].mean()),
        float(err[~inside].mean()) if not bool(inside.all()) else float("nan"),
        below_share,
    )


def measure(rung_name):
    """One row per Muon matrix: (name, cond, frac below grid, stock5 errors, refit4 errors)."""
    _rung, model = _grads(rung_name)
    rows = []
    for name, p in model.named_parameters():
        if p.dim() != 2 or p.grad is None or name in ("emb.weight", "pos.weight"):
            continue
        x = p.grad.detach().float()
        sv = torch.linalg.svdvals(x / (x.norm() + 1e-7))  # Muon's normalisation, s_max <= 1
        rows.append(
            (
                name,
                float(sv[0] / sv[-1]),
                float((sv < GRID_LO).float().mean()),
                errors(p.grad, sv, 5, NS_STOCK),
                errors(p.grad, sv, 4, NS_REFIT4),
            )
        )
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rungs", nargs="+", default=["micro", "small", "reference"])
    args = ap.parse_args(argv)
    verdict = []
    for rung in args.rungs:
        rows = measure(rung)
        s_in = sum(r[3][0] for r in rows) / len(rows)
        r_in = sum(r[4][0] for r in rows) / len(rows)
        s_out = sum(r[3][1] for r in rows) / len(rows)
        r_out = sum(r[4][1] for r in rows) / len(rows)
        below = sum(r[2] for r in rows) / len(rows)
        energy = sum(r[3][2] for r in rows) / len(rows)
        print(
            "%-9s %2d matrices  worst cond %9.3g  mean frac below grid %.3f  below-grid energy %.3f"
            % (rung, len(rows), max(r[1] for r in rows), below, energy)
        )
        print(
            "          in-grid mean |s-1|: stock5 %.4f  refit4 %.4f  (%+.1f%% for refit4)"
            % (s_in, r_in, 100.0 * (r_in / s_in - 1.0))
        )
        print("          below-grid mean |s-1|: stock5 %.4f  refit4 %.4f" % (s_out, r_out))
        verdict.append(r_in < s_in)
    ok = all(verdict)
    print(
        "VERDICT %s: inside the fitted grid the 4-step refit %s (it does not save nothing - it must still "
        "be validated by an arm)"
        % ("PASS" if ok else "FAIL", "wins at every rung" if ok else "does not win at every rung")
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
