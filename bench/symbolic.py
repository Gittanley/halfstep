"""Symbolic regression against a MEASURED target, not an invented formula.

`optimize_bitnet.py` in `mutate/` fits PySR to `y = w/sqrt(s^2+0.5w^2) + 0.15*tanh(2w/s)`, a function its own
author wrote. The frontier then says only "the search works". This script keeps the search and replaces the
target with damage measured on the shipped model:

    target(row) = the ternary scale gamma that minimises  dL ~= 0.5 * sum_i H_ii (gamma*q_i - w_i)^2

with H_ii the diagonal Fisher of that row's weight, accumulated on one slice of held-out data and scored on
another. The thing being searched is therefore a *number we measured per row*, and the verdict at the end is
nats on the 512-batch protocol, not RMSE against a formula.

Three stages, run in this order:

    python -u -m bench.symbolic build    # Fisher + per-row optimal gamma (GPU, ~1 min)
    python -u -m bench.symbolic fit      # PySR on the table, held-out rows (CPU, minutes)
    python -u -m bench.symbolic price    # deploy the found form, score nats (GPU)

The whole point is the gate in `price`: a fitted form that does not beat the shipped absmean scale by
0.0010 nats paired is a null, whatever its RMSE was on the table.
"""

import argparse

import numpy as np

from bench.hess_bound import fisher_diag
from trainer import configs
from trainer.eval import heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM

CKPT = "ck2.pt"
SHIP = "model_ref_codes.npz"
TABLE = "_tmp/gamma_table.npz"
OUT = "_tmp/model_gamma.npz"
GRID = np.linspace(0.5, 2.5, 21)  # multiplier on the row's absmean scale
FEATS = ("absmean", "absmax", "std", "zero_frac")
GATE = 0.0010  # nats, paired at the 512-batch protocol


def _rows(w, h):
    """Per-row statistics of a weight tensor and of its Fisher diagonal."""
    nz = w != 0
    f = np.stack(
        [
            np.abs(w).mean(axis=1),
            np.abs(w).max(axis=1),
            w.std(axis=1),
            (~nz).mean(axis=1),
        ],
        axis=1,
    ).astype(np.float64)
    return f, h.astype(np.float64)


def build(batches=32, seed=12345):
    """Measure the gamma that minimises the quadratic damage on every row of every block tensor."""
    import torch  # noqa: PLC0415

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TinyLM(configs.get("reference").model).to(dev).eval()
    model.load_state_dict(torch.load(CKPT, weights_only=True, map_location=dev)["model"])
    n_tok = 8 * 512
    h = fisher_diag(model, heldout_batches("data/shards_valid", batches, 8, 512, seed=seed), dev, n_tok)
    names = [
        n
        for n, p in model.named_parameters()
        if n in h and p.dim() == 2 and (n.startswith("blocks.") or n == "emb.weight")
    ]
    xs, ys, ds, owner, rown = [], [], [], [], []
    for name in names:
        w = model.get_parameter(name).detach().float().cpu().numpy()
        f, hr = _rows(w, h[name].detach().float().cpu().numpy())
        am = np.maximum(f[:, 0:1], 1e-12)
        best = np.full(w.shape[0], np.inf)
        bmul = np.ones(w.shape[0])
        for mul in GRID:
            g = am * mul
            q = np.clip(np.rint(w / g), -1, 1)
            dmg = 0.5 * (hr * (g * q - w) ** 2).sum(axis=1)
            better = dmg < best
            best[better] = dmg[better]
            bmul[better] = mul
        at1 = 0.5 * (hr * (am * np.clip(np.rint(w / am), -1, 1) - w) ** 2).sum(axis=1)
        xs.append(f)
        ys.append(bmul)
        ds.append(at1 - best)  # damage the absmean scale leaves on the table
        owner += [name] * w.shape[0]
        rown += list(range(w.shape[0]))
        print(
            "%-22s rows %6d  best-mul median %.2f  damage left %.3e"
            % (name, w.shape[0], np.median(bmul), ds[-1].mean())
        )
    np.savez_compressed(
        TABLE,
        X=np.concatenate(xs),
        y=np.concatenate(ys),
        gain=np.concatenate(ds),
        owner=np.array(owner),
        rown=np.array(rown),
    )
    print(
        "\ntable %s: %d rows, damage left by absmean %.4e total"
        % (TABLE, len(np.concatenate(ys)), np.concatenate(ds).sum())
    )


def fit(niterations=40, parsimony=0.002, seed=0):
    """PySR on 80% of the rows, reported on the other 20%: a row split, so no row is scored on itself."""
    import sympy  # noqa: PLC0415
    from pysr import PySRRegressor  # noqa: PLC0415

    z = np.load(TABLE)
    x, y = z["X"], z["y"]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    cut = int(0.8 * len(x))
    tr, va = idx[:cut], idx[cut:]
    print("fit rows %d, held-out rows %d" % (len(tr), len(va)))
    model = PySRRegressor(
        niterations=niterations,
        populations=12,
        population_size=40,
        procs=6,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["square", "abs", "sqrt"],
        complexity_of_operators={"+": 1, "-": 1, "*": 1, "square": 1, "abs": 1, "sqrt": 2, "/": 3},
        maxsize=18,
        parsimony=parsimony,
        turbo=True,
        progress=False,
        temp_equation_file=True,
        random_state=seed,
        deterministic=True,
        parallelism="serial",  # deterministic searches require it
        verbosity=0,
    )
    model.fit(x[tr], y[tr], variable_names=list(FEATS))
    eqs = model.equations_
    print("\n   cost     held-out RMSE   held-out R2   equation")
    keep = None
    for _, row in eqs.iterrows():
        f = sympy.lambdify([sympy.Symbol(v) for v in FEATS], sympy.sympify(str(row["sympy_format"])), "numpy")
        with np.errstate(all="ignore"):
            pv = np.asarray(f(*[x[va][:, i] for i in range(len(FEATS))]), dtype=float)
        err = np.sqrt(np.nanmean((pv - y[va]) ** 2))
        r2 = 1.0 - np.nanmean((pv - y[va]) ** 2) / np.var(y[va])
        print("  %5d  %12.6f  %12.5f   %s" % (row["complexity"], err, r2, row["equation"]))
        if np.isfinite(err) and (keep is None or err < keep[1]):
            keep = (str(row["sympy_format"]), err, r2, str(row["equation"]), int(row["complexity"]))
    with open("_tmp/gamma_eq.txt", "w", encoding="utf-8") as fh:
        fh.write(keep[0] + "\n")
    print("\nbest held-out: RMSE %.6f  R2 %.5f  cost %d\n  %s" % (keep[1], keep[2], keep[4], keep[3]))
    print("saved _tmp/gamma_eq.txt")


def _load_eq():
    import sympy  # noqa: PLC0415

    with open("_tmp/gamma_eq.txt", encoding="utf-8") as fh:
        expr = sympy.sympify(fh.read().strip())
    return sympy.lambdify([sympy.Symbol(v) for v in FEATS], expr, "numpy")


def price(batches=128, device=None, const=None):
    """Deploy the fitted scale form on the block tensors and score it against the shipped file, paired.

    `const` prices the R2-best constant multiplier instead of the searched expression, because a form whose
    held-out R2 is low may still leave the question "is the measured optimum itself wrong?" open.
    """
    import torch  # noqa: PLC0415

    from trainer.q158 import pack_codes, unpack_ternary  # noqa: PLC0415

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fn = None if const is not None else _load_eq()
    with np.load(SHIP) as z:
        art = {k: z[k] for k in z.files}
    for name in art["meta_ternary"].tolist():
        w = unpack_ternary(art[name], art[name + "|gamma"], art[name].shape[1] * 4).astype(np.float64)
        f, _ = _rows(w.astype(np.float32), np.zeros_like(w))
        if fn is None:
            mul = np.full(len(f), float(const))
        else:
            with np.errstate(all="ignore"):
                mul = np.asarray(fn(*[f[:, i] for i in range(len(FEATS))]), dtype=np.float64).reshape(-1)
        mul = np.clip(np.nan_to_num(mul, nan=1.0, posinf=2.5, neginf=0.5), 0.5, 2.5)
        gamma = np.maximum(f[:, 0] * mul, 1e-12)
        q = np.clip(np.rint(w / gamma[:, None]), -1, 1).astype(np.int8)
        art[name] = pack_codes(q)
        art[name + "|gamma"] = gamma.astype(np.float32)
    np.savez_compressed(OUT, **art)
    print("wrote %s (%.2f MiB)" % (OUT, sum(v.nbytes for v in art.values()) / 2**20))

    model = TinyLM(configs.get("reference").model).to(dev).eval()
    batches_it = list(heldout_batches("data/shards_valid", batches, 8, 512, seed=999))
    out = {}
    for tag, path in (("ship", SHIP), ("fit", OUT)):
        load_compressed(path, model)
        with torch.no_grad():
            out[tag] = np.array([float(model.loss(model(x.to(dev)), y.to(dev))) for x, y in batches_it])
    d = out["fit"] - out["ship"]
    se = d.std(ddof=1) / np.sqrt(len(d))
    print(
        "\nship %.4f | fitted scale form %.4f | paired %+.4f +- %.4f (se) over %d batches"
        % (out["ship"].mean(), out["fit"].mean(), d.mean(), se, len(d))
    )
    print("GATE %s: paired <= -%.4f" % ("PASS" if d.mean() <= -GATE else "FAIL", GATE))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["build", "fit", "price"])
    ap.add_argument("--batches", type=int, default=128)
    ap.add_argument("--build-batches", type=int, default=32)
    ap.add_argument("--niterations", type=int, default=40)
    ap.add_argument("--const", type=float, default=None, help="price a constant multiplier instead of the fitted form")
    args = ap.parse_args(argv)
    if args.stage == "build":
        build(args.build_batches)
    elif args.stage == "fit":
        fit(args.niterations)
    else:
        price(args.batches, const=args.const)


if __name__ == "__main__":
    main()
