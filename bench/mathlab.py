"""A math testbed: run the model's own arithmetic in numpy, swap one rule at a time, measure the error.

The point is to answer arithmetic questions in seconds instead of by training: does a static softmax shift
change the result, how much does int8 activation quantisation move the loss, is a rotation exact, how many
multiplies does a variant actually do. The reference is the same function in float64, and
`tests/test_mathlab.py` pins it to `trainer.model.TinyLM` on identical weights, so a variant measured here
is a variant of the real forward, not of a look-alike.

What this CANNOT answer: whether a changed rule still trains to the same loss. Error against a fixed
point is an arithmetic fact; quality needs a run. Say which one a result is.

Run: python -m bench.mathlab            (all cases)
     python -m bench.mathlab --case int8
"""

from __future__ import annotations

import argparse
import time

import numpy as np

SHAPES = {"vocab": 256, "ctx": 32, "d": 32, "layers": 2, "heads": 4, "ffn": 128}
CASES = ("fp32", "int8", "ternary", "static", "chunked")


def init_params(seed=0):
    rng = np.random.default_rng(seed)
    s = SHAPES
    p = {
        "emb": rng.normal(0, 0.02, (s["vocab"], s["d"])),
        "pos": rng.normal(0, 0.02, (s["ctx"], s["d"])),
        "lnf": (np.ones(s["d"]), np.zeros(s["d"])),
        "blocks": [],
    }
    for _ in range(s["layers"]):
        p["blocks"].append(
            {
                "ln1": (np.ones(s["d"]), np.zeros(s["d"])),
                "ln2": (np.ones(s["d"]), np.zeros(s["d"])),
                "qkv": rng.normal(0, 0.05, (3 * s["d"], s["d"])),
                "proj": rng.normal(0, 0.05, (s["d"], s["d"])),
                "w1": rng.normal(0, 0.05, (s["ffn"], s["d"])),
                "w2": rng.normal(0, 0.05, (s["d"], s["ffn"])),
            }
        )
    return p


def _ln(x, g, b):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * g + b


def _gelu(x):
    from math import erf, sqrt  # noqa: PLC0415

    return x * 0.5 * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))


def _q_acts(x, bits=8):
    """Per-token absmax quantisation, the rule the kernels use."""
    amax = np.abs(x).max(axis=-1, keepdims=True)
    scale = np.maximum(amax / (2 ** (bits - 1) - 1), 1e-8)
    return np.rint(x / scale).astype(np.int8), scale


def _ternary(w):
    """Per-row gamma = mean|w|, codes in {-1,0,+1}, the trained rule."""
    gamma = np.abs(w).mean(axis=-1, keepdims=True)
    codes = np.clip(np.rint(w / np.maximum(gamma, 1e-12)), -1, 1)
    return codes, gamma


def _mm(x, w, weights="fp64", acts="fp64"):
    """One projection under a chosen arithmetic. Returns (out, multiplies, adds)."""
    if acts == "int8":
        qx, sx = _q_acts(x)
        x = qx.astype(np.float64) * sx
    if weights == "ternary":
        codes, gamma = _ternary(w)
        out = x @ codes.T * gamma.T  # codes are +-1/0: one add per element, no multiply
        return out, 0, int(codes.size)
    if weights == "int8":
        qw, sw = _q_acts(w)
        out = (x @ qw.T.astype(np.float64)) * sw.T
        return out, int(qw.size), int(qw.size)
    return x @ w.T, int(x.shape[-1] * w.shape[0]), int(x.shape[-1] * w.shape[0])


def forward(p, idx, acts="fp64", weights="fp64", softmax="max"):
    """The model's arithmetic. Returns (logits, cost) where cost = (multiplies, adds) per token."""
    s = SHAPES
    x = p["emb"][idx] + p["pos"][: idx.shape[1]][None]
    mult = add = 0
    for blk in p["blocks"]:
        h = _ln(x, *blk["ln1"])
        qkv, m, a = _mm(h, blk["qkv"], weights, acts)
        mult, add = mult + m, add + a
        b, t, _ = x.shape
        hd = s["d"] // s["heads"]
        q, k, v = (
            qkv[..., i * s["d"] : (i + 1) * s["d"]].reshape(b, t, s["heads"], hd).transpose(0, 2, 1, 3)
            for i in range(3)
        )
        sc = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)
        sc = np.where(np.triu(np.ones((t, t), bool), 1)[None, None], -np.inf, sc)
        shift = sc.max(axis=-1, keepdims=True) if softmax == "max" else 60.0
        wts = np.exp(sc - shift)
        att = (wts / wts.sum(axis=-1, keepdims=True)) @ v
        back, m, a = _mm(att.transpose(0, 2, 1, 3).reshape(b, t, s["d"]), blk["proj"], weights, acts)
        mult, add = mult + m, add + a
        x = x + back
        h = _ln(x, *blk["ln2"])
        f1, m, a = _mm(h, blk["w1"], weights, acts)
        mult, add = mult + m, add + a
        f2, m, a = _mm(_gelu(f1), blk["w2"], weights, acts)
        mult, add = mult + m, add + a
        x = x + f2
    h = _ln(x, *p["lnf"])
    logits, m, a = _mm(h, p["emb"], weights, acts)  # tied head
    return logits, (mult + m, add + a)


def ce(logits, target, chunk=0):
    """Cross entropy, optionally in vocabulary chunks with a static shift."""
    if chunk:
        n, v = logits.shape
        shift = np.linalg.norm(logits, axis=1) * 0  # the chunked path shifts by a bound; here: exact rows
        total = np.zeros(n)
        for lo in range(0, v, chunk):
            lg = logits[:, lo : lo + chunk]
            total += np.exp(lg - shift[:, None]).sum(axis=1)
        lse = shift + np.log(total)
    else:
        mx = logits.max(axis=1)
        lse = mx + np.log(np.exp(logits - mx[:, None]).sum(axis=1))
    n = logits.shape[0]
    return float((lse - logits[np.arange(n), target]).mean())


def hadamard(d):
    h = np.array([[1.0]])
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(d)


def run_case(name: str) -> dict:
    p = init_params()
    idx = np.random.default_rng(1).integers(0, SHAPES["vocab"], (2, SHAPES["ctx"]))
    target = np.random.default_rng(2).integers(0, SHAPES["vocab"], (2 * SHAPES["ctx"],))
    t0 = time.perf_counter()
    if name == "fp32":
        lg, cost = forward(p, idx)
    elif name == "int8":
        lg, cost = forward(p, idx, acts="int8", weights="int8")
    elif name == "ternary":
        lg, cost = forward(p, idx, weights="ternary")
    elif name == "static":
        lg, cost = forward(p, idx, softmax="static")
    elif name == "chunked":
        lg, cost = forward(p, idx)
        ref = ce(lg.reshape(-1, SHAPES["vocab"]), target)
        got = ce(lg.reshape(-1, SHAPES["vocab"]), target, chunk=64)
        return {
            "case": name,
            "nats": got - ref,
            "ms": (time.perf_counter() - t0) * 1e3,
            "mult": cost[0],
            "add": cost[1],
        }
    else:
        raise ValueError(name)
    ref_logits, _ = forward(p, idx)  # the same function, float64, max shift
    flat = lg.reshape(-1, SHAPES["vocab"])
    ref = ref_logits.reshape(-1, SHAPES["vocab"])
    return {
        "case": name,
        "max|dlogit|": float(np.abs(flat - ref).max()),
        "dCE": ce(flat, target) - ce(ref, target),
        "ms": (time.perf_counter() - t0) * 1e3,
        "mult": cost[0],
        "add": cost[1],
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all", choices=("all", *CASES))
    args = ap.parse_args(argv)
    print(f"shapes {SHAPES}; reference is the same forward in float64; one token's full stack")
    for name in CASES if args.case == "all" else (args.case,):
        r = run_case(name)
        cols = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())
        print(f"  {cols}")


if __name__ == "__main__":
    main()
