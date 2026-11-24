"""Compare symbolic-regression engines on the measured update dump (data/ste_dump.npz).

All engines see the same train/test split of rows a real ternary run produced; the target is
dw / lr. Engines: pyoperon (GP, C++), gplearn (GP, python), pykan (KAN + auto_symbolic),
pysindy (sparse library regression), and a jax gradient refit of the PySR-discovered form.
feyn/QLattice has no distribution for this platform; AI-Feynman needs a FORTRAN toolchain.

    python -m bench.ste_engines            # all engines, table to stdout
    python -m bench.ste_engines --rows 20000
"""

import argparse
import json
import pathlib
import time
import traceback

import gplearn.genetic
import jax
import jax.numpy as jnp
import kan
import numpy as np
import pyoperon.sklearn
import pysindy
import torch
from gplearn.functions import make_function

OUT = pathlib.Path("logs/ste_engines.json")
KNOWN = (0.9027, 0.1119, 4.2017)  # PySR: dw/lr = -a*(m + b*g)/sqrt(v + (g/c)^2)


def load(rows):
    d = np.load("data/ste_dump.npz")
    X = np.stack([d["g"], d["w"], d["m"], d["v"], d["code"].astype(float)], axis=1).astype(np.float64)
    y = d["dw"] / d["lr"]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))[: 2 * rows]
    return X[idx[:rows]], y[idx[:rows]], X[idx[rows:]], y[idx[rows:]]


def score(name, pred, y, dt, expr, table):
    pred = np.asarray(pred, dtype=np.float64).ravel()
    ss = float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))
    table.append({"engine": name, "r2": round(ss, 6), "sec": round(dt, 1), "expr": expr})
    print(f"  {name:10s} R2 {ss:.4f}  {dt:6.1f}s  {expr[:70]}")


def run_operon(Xtr, ytr, Xte, yte, table):
    ym, ys = ytr.mean(), ytr.std()
    ytr, yte = (ytr - ym) / ys, (yte - ym) / ys
    reg = pyoperon.sklearn.SymbolicRegressor(
        allowed_symbols="add,sub,mul,div,constant,variable",
        population_size=500,
        generations=200,
        n_threads=2,
        random_state=0,
    )
    t = time.perf_counter()
    reg.fit(Xtr[:, :3], ytr)  # g, w, m, v only; code is a label, not arithmetic
    dt = time.perf_counter() - t
    score("operon", reg.predict(Xte[:, :3]) * ys + ym, yte, dt, reg.get_model_string(reg.model_, 2), table)


def run_gplearn(Xtr, ytr, Xte, yte, table):
    ym, ys = ytr.mean(), ytr.std()
    ytr, yte = (ytr - ym) / ys, (yte - ym) / ys
    n = min(10000, len(ytr))

    def _sqrt(x):
        return np.sign(x) * np.sqrt(np.abs(x))

    sqrtf = make_function(function=_sqrt, name="sqrt", arity=1)
    reg = gplearn.genetic.SymbolicRegressor(
        population_size=1000,
        generations=20,
        function_set=("add", "sub", "mul", "div", sqrtf),
        parsimony_coefficient=0.01,
        random_state=0,
        n_jobs=1,
    )
    t = time.perf_counter()
    reg.fit(Xtr[:n, :3], ytr[:n])
    dt = time.perf_counter() - t
    score("gplearn", reg.predict(Xte[:, :3]) * ys + ym, yte, dt, str(reg._program), table)


def run_pykan(Xtr, ytr, Xte, yte, table):
    ym, ys = ytr.mean(), ytr.std()
    ytr, yte = (ytr - ym) / ys, (yte - ym) / ys
    n = min(10000, len(ytr))
    torch_rows = min(n, 4000)
    dev = "cpu"
    ds = {
        "train_input": torch.tensor(Xtr[:torch_rows, :3], dtype=torch.float32),
        "train_label": torch.tensor(ytr[:torch_rows], dtype=torch.float32).unsqueeze(1),
        "test_input": torch.tensor(Xte[:4000, :3], dtype=torch.float32),
        "test_label": torch.tensor(yte[:4000], dtype=torch.float32).unsqueeze(1),
    }
    model = kan.KAN(width=[3, 5, 1], grid=5, k=3, seed=0, device=dev)
    t = time.perf_counter()
    model.fit(ds, opt="LBFGS", steps=30, lamb=1e-4)
    model.auto_symbolic()
    dt = time.perf_counter() - t
    with torch.no_grad():
        pred = model(torch.tensor(Xte[:4000, :3], dtype=torch.float32)).squeeze(1).numpy()
    score("pykan", pred * ys + ym, yte[:4000], dt, "KAN 3-5-1 auto_symbolic (see log)", table)


def run_pysindy(Xtr, ytr, Xte, yte, table):
    ym, ys = ytr.mean(), ytr.std()
    ytr, yte = (ytr - ym) / ys, (yte - ym) / ys
    lib = pysindy.PolynomialLibrary(degree=2, include_bias=False)
    model = pysindy.SINDy(feature_library=lib, optimizer=pysindy.STLSQ(threshold=1e-3))
    t = time.perf_counter()
    model.fit(Xtr[:, :3], t=1.0, x_dot=ytr.reshape(-1, 1))
    dt = time.perf_counter() - t
    pred = model.predict(Xte[:, :3]).ravel()
    names = " ".join(model.get_feature_names()[:6])
    score("pysindy", np.asarray(pred).ravel() * ys + ym, yte, dt, f"poly2 STLSQ: {names}...", table)


def run_jax_refit(Xall, yall, table):
    """Gradient-refine the PySR-discovered form's three constants on the full dump."""
    g, w, m, v = (jnp.array(Xall[:, i]) for i in range(4))
    y = jnp.array(yall)

    def loss(p):
        a, b, c, d = p
        pred = -a * (m + b * g) / jnp.sqrt(v + (g / c) ** 2) - d * w
        return jnp.mean((pred - y) ** 2)

    p = jnp.array((*KNOWN, 0.1))
    opt = jax_opt_steps()
    t = time.perf_counter()
    for _ in range(opt):
        gstep = jax.grad(loss)(p)
        p = p - 1e-3 * gstep
    dt = time.perf_counter() - t
    a, b, c, d = (float(x) for x in p)
    base = -a * (Xall[:, 2] + b * Xall[:, 0]) / np.sqrt(Xall[:, 3] + (Xall[:, 0] / c) ** 2)
    yv = np.asarray(yall)
    code = np.load("data/ste_dump.npz")["code"]
    tern = code != 99

    def r2(pred, mask):
        yy = yv[mask]
        return float(1 - np.sum((pred[mask] - yy) ** 2) / np.sum((yy - yy.mean()) ** 2))

    score(
        "jax-refit",
        base - d * Xall[:, 1],
        yv,
        dt,
        f"-{a:.4f}*(m+{b:.4f}g)/sqrt(v+(g/{c:.4f})^2)-{d:.4f}w  "
        f"[ternary R2 {r2(base, tern):.4f} | plain(code99) R2 {r2(base, ~tern):.4f}]",
        table,
    )


def run_exact(Xall, yall, table):
    """Replay AdamW exactly: the dump stores pre-step moments, so the moment update and
    bias correction must be re-applied before predicting dw. R2 1.0 means the rule is
    fully recoverable from measured data and every symbolic form is a compression of it."""
    d = np.load("data/ste_dump.npz")
    g, w, m, v = (Xall[:, i] for i in range(4))
    s = d["step"].astype(np.int64) + 1
    b1, b2, eps, wd = 0.9, 0.95, 1e-8, 0.1
    mh = (b1 * m + (1 - b1) * g) / (1 - b1**s)
    vh = np.sqrt((b2 * v + (1 - b2) * g * g) / (1 - b2**s))
    pred = -(wd * w + mh / (vh + eps))
    score("exact-replay", pred, np.asarray(yall), 0.0, "AdamW replay: -(wd*w + mh/(sqrt(vh)+eps))", table)


def jax_opt_steps():
    return 300


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=20000, help="train rows; test gets the same count")
    ap.add_argument("--skip", nargs="*", default=[], choices=["exact", "operon", "gplearn", "pykan", "pysindy", "jax"])
    a = ap.parse_args()
    Xtr, ytr, Xte, yte = load(a.rows)
    print(f"rows {len(ytr)} train / {len(yte)} test, target dw/lr, features g,w,m,v")
    d = np.load("data/ste_dump.npz")
    Xall = np.stack([d["g"], d["w"], d["m"], d["v"]], axis=1).astype(np.float64)
    yall = d["dw"] / d["lr"]
    table = []
    for name, fn in (
        ("exact", lambda: run_exact(Xall, yall, table)),
        ("jax", lambda: run_jax_refit(Xall, yall, table)),
        ("operon", lambda: run_operon(Xtr, ytr, Xte, yte, table)),
        ("pysindy", lambda: run_pysindy(Xtr, ytr, Xte, yte, table)),
        ("gplearn", lambda: run_gplearn(Xtr, ytr, Xte, yte, table)),
        ("pykan", lambda: run_pykan(Xtr, ytr, Xte, yte, table)),
    ):
        if name in a.skip:
            continue
        try:
            fn()
        except Exception as e:  # one engine failing must not kill the comparison
            traceback.print_exc()
            print(f"  {name:10s} FAILED {type(e).__name__}: {e}")
            table.append({"engine": name, "error": f"{type(e).__name__}: {e}"})
    OUT.write_text(json.dumps(table, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
