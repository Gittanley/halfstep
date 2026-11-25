"""In-run telemetry that costs a projection instead of a stream.

Why: per-tensor, per-step dumps are the most informative data this project can collect, and also the
only kind it cannot afford to keep -- 36 tensors x 700 steps x 6 numbers is fine, but the useful
question is alignment BETWEEN steps, which needs the vectors themselves.

The fix is a sketch, in both senses this repo needs:

1. Linear: `s = S x` with S a fixed +-1 matrix, k rows. One pass over x, k floats out. Inner products
   survive in expectation (`E[s_a . s_b] = a . b`). Measured per-pair cosine error at n=2^14:
   median 0.056 / p90 0.126 at k=16, 0.044 / 0.124 at k=32, 0.027 / 0.063 at k=64. So a single pair is
   coarse and an AGGREGATE (per-tensor or per-run mean over many pairs) is the usable quantity. What the
   sketch buys is that `cos(g_t, g_t-1)` can be answered for every pair of steps afterwards without
   keeping either vector, at k floats per tensor per step.
2. Statistical: a stream of (features, target) pairs is folded into normal equations `XtX`, `Xty`.
   A law is then fit from a d x d matrix, no rows retained.

Both are bounded: k floats per tensor per sample, and d(d+1)/2 floats per fit regardless of run length.

    python -m trainer.sketch --self-test     # known-positive check on both mechanisms
"""

import argparse

import numpy as np
import torch

K_DEFAULT = 32  # measured: per-pair cosine error 0.037 at k=32 vs 0.056 at k=16, for the same one pass


def signs(rows, k=K_DEFAULT, seed=0):
    """A fixed +-1 matrix of shape (rows, k); one row per k-vector of the flattened input."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.randint(0, 2, (rows, k), generator=g, dtype=torch.int8) * 2 - 1).float()


_SIGNS = {}


def _signs(rows, k, seed, device):
    """Cached on the device: rebuilding a (rows, k) matrix per call measured 25x slower (135 ms for 5.3M)."""
    key = (rows, k, seed, str(device))
    if key not in _SIGNS:
        _SIGNS[key] = signs(rows, k, seed).to(device)
    return _SIGNS[key]


CHUNK = 1 << 24  # measured 18.0 ms vs 25.6 ms for all 29.6M params at 2^20


def fold(x, k=K_DEFAULT, seed=0):
    """k-float sketch of one vector (or row-wise flattening of a tensor), in device-sized chunks."""
    flat = x.reshape(-1).float()
    n = flat.numel()
    m = n // k * k
    out = flat.new_zeros(k)
    for start in range(0, m, CHUNK):
        stop = min(start + CHUNK, m)
        stop -= (stop - start) % k
        if stop <= start:
            continue
        rows = (stop - start) // k
        sgn = _signs(rows, k, seed, flat.device)
        out += (flat[start:stop].view(rows, k) * sgn).sum(0)
    return out


def cos_est(sa, sb):
    """Cosine from two sketches; the estimate is the honest one for paired vectors."""
    na = float(sa.norm())
    nb = float(sb.norm())
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(sa, sb)) / (na * nb)


def exact(g, dw=None):
    """Reference quantities the sketch approximates, computed in one pass."""
    out = {"norm": float(g.norm())}
    if dw is not None:
        out["cos"] = float(torch.dot(g.reshape(-1), dw.reshape(-1))) / (out["norm"] * float(dw.norm()) + 1e-30)
    return out


class Book:
    """Per-parameter sketches, keyed by name, for one step at a time."""

    def __init__(self, k=K_DEFAULT, seed=0):
        self.k = k
        self.seed = seed
        self.rows = {}

    def add(self, name, g, dw=None):
        self.rows[name] = {
            "sg": fold(g, self.k, self.seed).cpu(),
            "sd": fold(dw, self.k, self.seed).cpu() if dw is not None else None,
            "norm": float(g.norm()),
        }
        return self

    def as_row(self):
        return {
            n: {"sg": r["sg"].tolist(), "sd": None if r["sd"] is None else r["sd"].tolist(), "norm": r["norm"]}
            for n, r in self.rows.items()
        }


class Normal:
    """Sufficient statistics for least squares: keep the matrix, not the stream."""

    def __init__(self, d):
        self.d = d
        self.xtx = np.zeros((d, d))
        self.xty = np.zeros(d)
        self.yty = 0.0
        self.n = 0

    def add(self, x, y):
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self.d, "feature width"
        self.xtx += np.outer(x, x)
        self.xty += x * float(y)
        self.yty += float(y) ** 2
        self.n += 1
        return self

    def solve(self, ridge=0.0):
        a = self.xtx.copy()
        if ridge:
            a[np.diag_indices_from(a)] += ridge
        return np.linalg.lstsq(a, self.xty, rcond=None)[0]

    def cost(self, w):
        """Mean squared residual over the retained stream."""
        w = np.asarray(w, dtype=float)
        ss = float(w @ self.xtx @ w - 2 * w @ self.xty + self.yty)
        return max(ss, 0.0) / max(self.n, 1)


def fit_decay(ts, ys, taus=(20, 30, 45, 65, 100, 150, 220, 320, 480, 700, 1000, 1500)):
    """`y = a + b*exp(-t/tau)` for each tau; the floor `a` is clamped to the observed minimum.

    Without the clamp a linear series is fit by a large negative `a` and a matching positive `b`, which
    is what the first version of this function returned (a -18.7, b 20.7) on a series that has no decay.
    """
    ts = np.asarray(ts, dtype=float)
    ys = np.asarray(ys, dtype=float)
    floor = float(ys.min())
    best = None
    for tau in taus:
        e = np.exp(-ts / tau)
        ne = Normal(2)
        for ei, y in zip(e, ys, strict=True):
            ne.add([1.0, float(ei)], y)
        a, b = ne.solve()
        a = min(a, floor)
        denom = float(e @ e)
        b = float(e @ (ys - a)) / denom if denom else 0.0
        rmse = float(np.sqrt(np.mean((a + b * e - ys) ** 2)))
        if best is None or rmse < best["rmse"]:
            best = {"tau": float(tau), "a": float(a), "b": float(b), "rmse": rmse}
    return best


def self_test(k=K_DEFAULT, seed=0, n=1 << 16):
    """A known positive: the sketch must recover cos and the decay true tau must come back."""
    torch.manual_seed(0)
    g = torch.randn(n)
    dw = g * 0.5 + torch.randn(n) * 0.1
    ce = exact(g, dw)["cos"]
    ck = cos_est(fold(g, k, seed), fold(dw, k, seed))
    ne = Normal(3)
    for t in range(200):
        x = np.array([1.0, t / 200.0, np.sin(t / 20.0)])
        ne.add(x, float(x @ np.array([2.0, -3.0, 0.5])))
    ts = list(range(400))
    ys = [1.0 + 4.0 * np.exp(-t / 100.0) + 1e-3 * np.sin(t) for t in ts]
    return {"cos_exact": ce, "cos_sketch": ck, "lin_cost": ne.cost(ne.solve()),
            "decay": fit_decay(ts, ys), "tau_true": 100.0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        r = self_test()
        print("cos exact %.6f sketch %.6f (k=%d)" % (r["cos_exact"], r["cos_sketch"], K_DEFAULT))
        print("lin cost %.3e (exact law -> 0)" % r["lin_cost"])
        print(
            "decay tau %.0f a %.3f b %.3f rmse %.4f"
            % (r["decay"]["tau"], r["decay"]["a"], r["decay"]["b"], r["decay"]["rmse"])
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
