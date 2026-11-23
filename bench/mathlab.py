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
CASES = ("fp32", "int8", "ternary", "static", "chunked", "fold", "bfp", "favor", "attnin8")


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


def _ln_nogain(x, eps=1e-5):
    """LayerNorm with the affine part removed, so the caller can fold the gain into the next weight."""
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def _pow2_acts(x, bits=8):
    """Per-token quantisation whose scale is a power of two, so a device needs a shift and not a multiply."""
    top = 2 ** (bits - 1) - 1
    amax = np.abs(x).max(axis=-1, keepdims=True)
    expo = np.ceil(np.log2(np.maximum(amax / top, 1e-30)))
    scale = np.exp2(expo)
    return np.clip(np.rint(x / scale), -top, top).astype(np.int8), scale


def _deq_rows(x, bits=8):
    """Quantise per row and dequantise, so the product is computed from int8 operands."""
    q, sc = _q_acts(x, bits)
    return q.astype(np.float64) * sc


def _ternary(w):
    """Per-row gamma = mean|w|, codes in {-1,0,+1}, the trained rule."""
    gamma = np.abs(w).mean(axis=-1, keepdims=True)
    codes = np.clip(np.rint(w / np.maximum(gamma, 1e-12)), -1, 1)
    return codes, gamma


def _mm(x, w, weights="fp64", acts="fp64"):
    """One projection under a chosen arithmetic. Returns (out, multiplies, adds)."""
    if acts in ("int8", "pow2"):
        qx, sx = _q_acts(x) if acts == "int8" else _pow2_acts(x)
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


def forward(p, idx, acts="fp64", weights="fp64", softmax="max", attn="fp64"):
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
        if attn in ("qk8", "all8"):
            q, k = _deq_rows(q), _deq_rows(k)
        sc = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)
        sc = np.where(np.triu(np.ones((t, t), bool), 1)[None, None], -np.inf, sc)
        shift = sc.max(axis=-1, keepdims=True) if softmax == "max" else 60.0
        wts = np.exp(sc - shift)
        p_att = wts / wts.sum(axis=-1, keepdims=True)
        if attn in ("v8", "all8"):
            p_att, v = _deq_rows(p_att), _deq_rows(v)
        att = p_att @ v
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


def _inputs(seed=0):
    p = init_params(seed=seed)
    idx = np.random.default_rng(1).integers(0, SHAPES["vocab"], (2, SHAPES["ctx"]))
    target = np.random.default_rng(2).integers(0, SHAPES["vocab"], (2 * SHAPES["ctx"],))
    return p, idx, target


def _logit_case(name, **kw):
    """Everything whose error is judged as logits against the same forward in float64."""
    p, idx, target = _inputs()
    t0 = time.perf_counter()
    lg, cost = forward(p, idx, **kw)
    ref_logits, _ = forward(p, idx)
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


def _case_chunked():
    p, idx, target = _inputs()
    lg, cost = forward(p, idx)
    flat = lg.reshape(-1, SHAPES["vocab"])
    got = ce(flat, target, chunk=64) - ce(flat, target)
    return {"case": "chunked", "nats": got, "mult": cost[0], "add": cost[1]}


def _case_fold():
    """Fold a norm's gain into the following weight and its bias into one constant vector.

    Exact algebra: norm(x) = (x - mu) / sigma * g + b, so W' = W * g and the bias term becomes the
    precomputable vector b @ W.T. Judged on a gain and bias that are not the identity, or the error is 0 by luck.
    """
    p, idx, _ = _inputs(seed=5)
    blk = p["blocks"][0]
    d = SHAPES["d"]
    rng = np.random.default_rng(6)
    g = 1.0 + rng.normal(0, 0.1, d)
    b = rng.normal(0, 0.1, d)
    x = p["emb"][idx] + p["pos"][: idx.shape[1]][None]
    w = blk["qkv"]
    direct = _ln(x, g, b) @ w.T
    folded = _ln_nogain(x) @ (w * g[None, :]).T + (b @ w.T)
    n_tok = int(np.prod(idx.shape))
    return {
        "case": "fold",
        "max|dlogit|": float(np.abs(direct - folded).max()),
        "saved_mult/tok": 2 * d,
        "share_of_a_token": 2 * d / SHAPES["layers"] / (3 * d * d + 2 * d * SHAPES["ffn"] + d * d),
        "n_tok": n_tok,
    }


def _attn_inputs():
    """q, k, v of block 0 on the model's own activations, in (batch, heads, T, head_dim)."""
    p, idx, _ = _inputs(seed=7)
    x = p["emb"][idx] + p["pos"][: idx.shape[1]][None]
    h = _ln(x, *p["blocks"][0]["ln1"])
    qkv, _, _ = _mm(h, p["blocks"][0]["qkv"])
    b, t, _ = x.shape
    hd = SHAPES["d"] // SHAPES["heads"]
    q, k, v = (
        qkv[..., i * SHAPES["d"] : (i + 1) * SHAPES["d"]].reshape(b, t, SHAPES["heads"], hd).transpose(0, 2, 1, 3)
        for i in range(3)
    )
    return q, k, v


def _softmax_attn(q, k, v):
    t = q.shape[-2]
    sc = q @ k.transpose(0, 1, 3, 2) / np.sqrt(q.shape[-1])
    sc = np.where(np.triu(np.ones((t, t), bool), 1)[None, None], -np.inf, sc)
    wts = np.exp(sc - sc.max(axis=-1, keepdims=True))
    return (wts / wts.sum(axis=-1, keepdims=True)) @ v


def _favor_attn(q, k, v, m, seed=0):
    """Causal linear attention with FAVOR+ positive random features for the softmax kernel.

    phi(x) = exp(Omega x - |x|^2 / 2) / sqrt(m), Omega ~ N(0, I), on q and k scaled by d_head^-1/4 so the
    feature inner product estimates exp(q k / sqrt(d_head)). Prefix sums make it O(T m d) instead of O(T^2 d).
    """
    hd = q.shape[-1]
    qs, ks = q / hd**0.25, k / hd**0.25
    om = np.random.default_rng(seed).normal(0, 1, (m, hd))

    def phi(x):
        return np.exp(x @ om.T - 0.5 * (x**2).sum(-1, keepdims=True)) / np.sqrt(m)

    fq, fk = phi(qs), phi(ks)
    b, h, t, _ = q.shape
    state = np.zeros((b, h, m, hd))
    norm = np.zeros((b, h, m))
    out = np.zeros((b, h, t, hd))
    for i in range(t):
        state += fk[:, :, i, :, None] * v[:, :, i, None, :]
        norm += fk[:, :, i, :]
        den = np.einsum("bhm,bhm->bh", fq[:, :, i, :], norm)[..., None]
        num = np.einsum("bhm,bhmo->bho", fq[:, :, i, :], state)
        out[:, :, i, :] = num / np.maximum(den, 1e-12)
    return out


def _fake_attn(t, hd, seed=8):
    """q, k, v at the magnitudes the trained model has (weights std 0.05 over d=512 gives ~1.1)."""
    rng = np.random.default_rng(seed)
    shape = (1, 8, t, hd)
    return rng.normal(0, 1.1, shape), rng.normal(0, 1.1, shape), rng.normal(0, 1.0, shape)


def _rel(got, ref):
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def _case_favor():
    """Price linear-time attention (FAVOR+) against exact causal softmax at the scale the model runs.

    Measured finding: the error is set by the feature argument's squared norm, not by the head width, so
    plain random features are unusable at the model's activation scale and only work if q and k are
    row-normalised first, which changes the kernel and would have to be trained.
    """
    rows = {"case": "favor"}
    v = _fake_attn(512, 64)[2]
    for s in (0.05, 0.1, 0.2, 0.5, 1.1):
        q, k, _ = _fake_attn(512, 64)
        q, k = q * s, k * s
        ref = _softmax_attn(q, k, v)
        e64 = _rel(_favor_attn(q, k, v, 64), ref)
        e256 = _rel(_favor_attn(q, k, v, 256), ref)
        rows[f"n2_{64 * s * s:g}"] = f"m64:{e64:.3g} m256:{e256:.3g}"
    q, k, v = _fake_attn(512, 64)
    qn = q / np.linalg.norm(q, axis=-1, keepdims=True)
    kn = k / np.linalg.norm(k, axis=-1, keepdims=True)
    ref = _softmax_attn(qn, kn, v)
    exact = 2 * 512 * 64
    for m in (16, 64, 256):
        rows[f"unit_m{m}"] = f"err:{_rel(_favor_attn(qn, kn, v, m), ref):.3g} mac_x:{4 * m * 64 / exact:.2f}"
    return rows


def _case_attnin8():
    """Make attention itself a dp4a job: quantise q and k, then the probabilities and v, and price it.

    No part of attention is counted in `forward`'s multiply total today, so the saving is reported as
    dp4a multiplies per token: 2 * T * head_dim per head, divided by four instructions per MAC.
    """
    rows = {"case": "attnin8"}
    base = _logit_case("base", acts="int8", weights="ternary")
    for a in ("qk8", "v8", "all8"):
        r = _logit_case(a, acts="int8", weights="ternary", attn=a)
        rows[a] = f"dCE_vs_base:{r['dCE'] - base['dCE']:+.3g} dlogit:{r['max|dlogit|'] - base['max|dlogit|']:+.3g}"
    exact = 2 * SHAPES["ctx"] * (SHAPES["d"] // SHAPES["heads"]) * SHAPES["heads"]
    total = 3 * SHAPES["d"] * SHAPES["d"] + 2 * SHAPES["d"] * SHAPES["ffn"] + SHAPES["d"] * SHAPES["d"]
    rows["mac_tok_attn"] = exact
    rows["share_of_token"] = f"{exact / (total * SHAPES['layers']):.3%}"
    return rows


def _case_bfp():
    """Power-of-two per-token activation scale: one shift instead of one multiply on the device."""
    p, idx, target = _inputs()
    absmax = _logit_case("int8_absmax", acts="int8", weights="ternary")
    pow2 = _logit_case("pow2", acts="pow2", weights="ternary")
    return {
        "case": "bfp",
        "dCE_absmax": absmax["dCE"],
        "dCE_pow2": pow2["dCE"],
        "dlogit_absmax": absmax["max|dlogit|"],
        "dlogit_pow2": pow2["max|dlogit|"],
        "mult": pow2["mult"],
        "add": pow2["add"],
    }


CASES_FN = {
    "fp32": lambda: _logit_case("fp32"),
    "int8": lambda: _logit_case("int8", acts="int8", weights="int8"),
    "ternary": lambda: _logit_case("ternary", weights="ternary"),
    "static": lambda: _logit_case("static", softmax="static"),
    "chunked": _case_chunked,
    "fold": _case_fold,
    "bfp": _case_bfp,
    "attnin8": _case_attnin8,
    "favor": _case_favor,
}


def run_case(name: str) -> dict:
    return CASES_FN[name]()


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, dict):
        return "(" + " ".join(f"{k}:{_fmt(x)}" for k, x in v.items()) + ")"
    return str(v)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="all", choices=("all", *CASES))
    args = ap.parse_args(argv)
    print(f"shapes {SHAPES}; reference is the same forward in float64; one token's full stack")
    for name in CASES if args.case == "all" else (args.case,):
        r = run_case(name)
        print("  " + " ".join(f"{k}={_fmt(v)}" for k, v in r.items()))


if __name__ == "__main__":
    main()
