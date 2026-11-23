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
CASES = (
    "fp32",
    "int8",
    "ternary",
    "static",
    "chunked",
    "fold",
    "bfp",
    "favor",
    "attnin8",
    "act_bits",
    "w_bits",
    "emb_block",
    "resid",
    "group_scale",
    "act_chan",
    "asym",
    "ce_prec",
    "rot_q",
    "ef_sr",
    "fp8_resid",
    "approx",
    "real_head",
    "real_int8",
    "real_repair",
    "real_bits2",
    "real_rank",
    "real_emb_bits",
    "real_emb_cb",
    "adam8_log",
)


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


def _gelu_tanh(x):
    """The tanh approximation of GELU: a different function, five cheap ops instead of an erf."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def _exp_poly(z, n=8):
    """exp as (1 + z/n)^n, positive for z >= -n. A different function, priced as one."""
    return np.maximum(1.0 + z / n, 1e-30) ** n


def _q_chan(x, bits=8):
    """Per-CHANNEL absmax: one scale per feature over the whole batch, instead of one per token row."""
    top = 2 ** (bits - 1) - 1
    axes = tuple(range(x.ndim - 1))
    amax = np.abs(x).max(axis=axes, keepdims=True)
    scale = np.maximum(amax / top, 1e-8)
    q = np.clip(np.rint(x / scale), -top, top)
    return q.astype(np.int8), scale


def _q_sr(x, bits=8, rng=None):
    """Stochastic rounding: round up with probability equal to the fractional part, so the error is unbiased."""
    rng = rng or np.random.default_rng(0)
    top = 2 ** (bits - 1) - 1
    amax = np.abs(x).max(axis=-1, keepdims=True)
    scale = np.maximum(amax / top, 1e-8)
    z = x / scale
    lo = np.floor(z)
    q = lo + (rng.random(z.shape) < (z - lo))
    return np.clip(q, -top, top).astype(np.int8), scale


def _asym_ternary(w):
    """Two-sided ternary: separate scale for negatives and positives. Costs one more fp16 per row."""
    a = np.abs(w[w < 0]).mean() if (w < 0).any() else 0.0
    b = w[w > 0].mean() if (w > 0).any() else 0.0
    q = np.where(w > b / 2, 1.0, np.where(w < -a / 2, -1.0, 0.0))
    rec = q * np.where(q > 0, b, a)
    return rec, a, b


def _q_fp8(x, exp_bits=4, man_bits=3):
    """Emulate e4m3: round the mantissa to 3 bits, clamp to the format's exponent range."""
    a = np.abs(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    e = np.clip(e, -(2 ** (exp_bits - 1)) + 1, 2 ** (exp_bits - 1) - 1 - man_bits)
    step = np.exp2(e - man_bits)
    return np.rint(x / step) * step


def _deq_rows(x, bits=8):
    """Quantise per row and dequantise, so the product is computed from int8 operands."""
    q, sc = _q_acts(x, bits)
    return q.astype(np.float64) * sc


def _cast(x, kind):
    """Round the residual stream to a narrower format, the way a bf16/fp16 activation buffer would."""
    if kind == "bf16":
        return (x.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32).astype(np.float64)
    if kind == "fp16":
        return x.astype(np.float16).astype(np.float64)
    if kind.startswith("pow2_"):
        q, sc = _pow2_acts(x, int(kind.split("_")[1]))
        return q.astype(np.float64) * sc
    return x


def _q_block(w, bits=4, group=32):
    """Per-group absmax quantisation over the input dimension: the layout a 4-bit weight packing uses."""
    top = 2 ** (bits - 1) - 1
    rows, cols = w.shape
    if cols % group:
        return _deq_rows(w, bits)
    g = w.reshape(rows, cols // group, group)
    scale = np.maximum(np.abs(g).max(axis=-1, keepdims=True) / top, 1e-12)
    q = np.clip(np.rint(g / scale), -top, top)
    return (q * scale).reshape(rows, cols).astype(np.float64)


def _ternary(w):
    """Per-row gamma = mean|w|, codes in {-1,0,+1}, the trained rule."""
    gamma = np.abs(w).mean(axis=-1, keepdims=True)
    codes = np.clip(np.rint(w / np.maximum(gamma, 1e-12)), -1, 1)
    return codes, gamma


def _mm(x, w, weights="fp64", acts="fp64", abits=8, wbits=8):
    """One projection under a chosen arithmetic. Returns (out, multiplies, adds)."""
    if acts == "chan":
        qx, sx = _q_chan(x, abits)
        x = qx.astype(np.float64) * sx
    elif acts == "sr":
        qx, sx = _q_sr(x, abits)
        x = qx.astype(np.float64) * sx
    elif acts in ("int8", "pow2"):
        qx, sx = _q_acts(x, abits) if acts == "int8" else _pow2_acts(x, abits)
        x = qx.astype(np.float64) * sx
    if weights == "ternary":
        codes, gamma = _ternary(w)
        out = x @ codes.T * gamma.T  # codes are +-1/0: one add per element, no multiply
        return out, 0, int(codes.size)
    if weights == "fp8":
        return x @ _q_fp8(w).T, int(w.size), int(w.size)
    if weights == "int8":
        qw, sw = _q_acts(w, wbits)
        out = (x @ qw.T.astype(np.float64)) * sw.T
        return out, int(qw.size), int(qw.size)
    return x @ w.T, int(x.shape[-1] * w.shape[0]), int(x.shape[-1] * w.shape[0])


def forward(
    p, idx, acts="fp64", weights="fp64", softmax="max", attn="fp64", abits=8, wbits=8, resid="fp64", gelu="erf"
):
    """The model's arithmetic. Returns (logits, cost) where cost = (multiplies, adds) per token."""
    s = SHAPES
    x = p["emb"][idx] + p["pos"][: idx.shape[1]][None]
    mult = add = 0
    for blk in p["blocks"]:
        h = _ln(x, *blk["ln1"])
        qkv, m, a = _mm(h, blk["qkv"], weights, acts, abits, wbits)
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
        wts = np.exp(sc - shift) if softmax != "poly" else _exp_poly(sc - shift)
        p_att = wts / wts.sum(axis=-1, keepdims=True)
        if attn in ("v8", "all8"):
            p_att, v = _deq_rows(p_att), _deq_rows(v)
        att = p_att @ v
        back, m, a = _mm(att.transpose(0, 2, 1, 3).reshape(b, t, s["d"]), blk["proj"], weights, acts, abits, wbits)
        mult, add = mult + m, add + a
        x = _cast(x + back, resid)
        h = _ln(x, *blk["ln2"])
        f1, m, a = _mm(h, blk["w1"], weights, acts, abits, wbits)
        mult, add = mult + m, add + a
        f2, m, a = _mm(_gelu(f1) if gelu == "erf" else _gelu_tanh(f1), blk["w2"], weights, acts, abits, wbits)
        mult, add = mult + m, add + a
        x = _cast(x + f2, resid)
    h = _ln(x, *p["lnf"])
    logits, m, a = _mm(h, p["emb"], weights, acts, abits, wbits)  # tied head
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


def _case_act_bits():
    """How low can activation precision go before the loss moves? Per-token absmax, ternary weights."""
    rows = {"case": "act_bits"}
    base = _logit_case("base", acts="int8", weights="ternary")["dCE"]
    for b in (2, 3, 4, 5, 6, 8):
        r = _logit_case(f"a{b}", acts="int8", weights="ternary", abits=b)
        rows[f"a{b}"] = f"dCE_vs_a8:{r['dCE'] - base:+.3g} dlogit:{r['max|dlogit|']:.3g}"
    return rows


def _case_w_bits():
    """Same question for weights, per-row absmax, int8 activations."""
    rows = {"case": "w_bits"}
    base = _logit_case("base", acts="int8", weights="int8")["dCE"]
    ternary = _logit_case("ternary", acts="int8", weights="ternary")["dCE"]
    rows["ternary"] = f"dCE_vs_w8:{ternary - base:+.3g}"
    for b in (2, 3, 4, 6, 8):
        r = _logit_case(f"w{b}", acts="int8", weights="int8", wbits=b)
        rows[f"w{b}"] = f"dCE_vs_w8:{r['dCE'] - base:+.3g}"
    return rows


def _case_emb_block():
    """Price the tied embedding table: per-row vs per-group scales at the same bit budget.

    This is the artifact's whole file, so the decision is bytes against nats. MiB counts codes plus one
    scale per row or per group.
    """
    p, idx, target = _inputs(seed=9)
    ref, _ = forward(p, idx)
    ref_ce = ce(ref.reshape(-1, SHAPES["vocab"]), target)
    rows = {"case": "emb_block", "n_el": int(p["emb"].size)}
    arms = {
        "row8": _deq_rows(p["emb"], 8),
        "row4": _deq_rows(p["emb"], 4),
        "blk4_g32": _q_block(p["emb"], 4, 32),
        "blk4_g8": _q_block(p["emb"], 4, 8),
        "blk3_g32": _q_block(p["emb"], 3, 32),
    }
    for name, table in arms.items():
        p2 = dict(p)
        p2["emb"] = table
        lg, _ = forward(p2, idx)
        dce = ce(lg.reshape(-1, SHAPES["vocab"]), target) - ref_ce
        bits = int(name.split("_")[0][-1])
        scales = p["emb"].shape[0] if name.startswith("row") else p["emb"].size // int(name.split("_g")[1])
        mib = (p["emb"].size * bits / 8 + scales * 4) / 2**20
        rows[name] = f"dCE:{dce:+.3g} MiB:{mib:.3f}"
    return rows


def _case_resid():
    """Can the residual stream live in bf16 or fp16? That is the activation buffer's byte count."""
    rows = {"case": "resid"}
    base = _logit_case("base")
    for kind in ("bf16", "fp16"):
        r = _logit_case(kind, resid=kind)
        rows[kind] = f"dCE:{r['dCE'] - base['dCE']:+.3g} dlogit:{r['max|dlogit|']:.3g}"
    return rows


def _case_group_scale():
    """Group-wise scales on weights with the shape the trained model has: ternary codes times a row gamma.

    Report relative L2 reconstruction error against stored bits per element (codes plus one fp16 scale per
    group). This is the arithmetic behind any 3- or 4-bit packing; quality still needs a run.
    """
    rng = np.random.default_rng(11)
    w = rng.normal(0, 0.05, (512, 512))
    codes, gamma = _ternary(w)
    w = codes * gamma
    rows = {"case": "group_scale", "cols": 512}
    for bits in (4, 3):
        for g in (512, 128, 64, 32, 16):
            rec = _q_block(w, bits, g)
            rel = float(np.linalg.norm(rec - w) / np.linalg.norm(w))
            rows[f"b{bits}_g{g}"] = f"rel:{rel:.4f} bits/el:{bits + 16 / g:.3f}"
    return rows


def _case_act_chan():
    """Per-channel activation scales against the per-token absmax the kernels use."""
    rows = {"case": "act_chan"}
    base = _logit_case("tok8", acts="int8", weights="ternary")["dCE"]
    for b in (8, 4, 3):
        tok = _logit_case(f"tok{b}", acts="int8", weights="ternary", abits=b)
        chan = _logit_case(f"chan{b}", acts="chan", weights="ternary", abits=b)
        rows[f"b{b}"] = f"tok:{tok['dCE'] - base:+.3g} chan:{chan['dCE'] - base:+.3g}"
    return rows


def _case_asym():
    """Two-sided ternary {-a, 0, +b} against the trained rule's symmetric {+-gamma, 0}, same 2 bits per weight."""
    p, idx, target = _inputs(seed=12)
    ref, _ = forward(p, idx)
    ref_ce = ce(ref.reshape(-1, SHAPES["vocab"]), target)
    rows = {"case": "asym"}
    sym, asym = {**p, "blocks": []}, {**p, "blocks": []}
    for k in ("emb", "pos"):
        codes, gamma = _ternary(p[k])
        sym[k] = codes * gamma
        asym[k] = _asym_ternary(p[k])[0]
    for blk in p["blocks"]:
        sb, ab = dict(blk), dict(blk)
        for name in ("qkv", "proj", "w1", "w2"):
            codes, gamma = _ternary(blk[name])
            sb[name] = codes * gamma
            ab[name] = _asym_ternary(blk[name])[0]
        sym["blocks"].append(sb)
        asym["blocks"].append(ab)
    for name, q in (("sym", sym), ("asym", asym)):
        lg, _ = forward(q, idx)
        rows[name] = f"dCE:{ce(lg.reshape(-1, SHAPES['vocab']), target) - ref_ce:+.4g}"
    return rows


def _case_ce_prec():
    """Cross entropy on bf16 or fp16 logits: the head's output buffer is the largest tensor in the step."""
    p, idx, target = _inputs()
    lg, _ = forward(p, idx)
    flat = lg.reshape(-1, SHAPES["vocab"])
    ref = ce(flat, target)
    rows = {"case": "ce_prec"}
    for kind in ("bf16", "fp16"):
        got = ce(_cast(flat, kind), target)
        rows[kind] = f"dCE:{got - ref:+.3g}"
    return rows


def _case_rot_q():
    """Rotate both operands by an exact Hadamard, then quantise: does the error fall at the same bits?"""
    p, idx, _ = _inputs(seed=13)
    d = SHAPES["d"]
    x = p["emb"][idx] + p["pos"][: idx.shape[1]][None]
    h = _ln(x, *p["blocks"][0]["ln1"])
    w = p["blocks"][0]["qkv"]
    ref = h @ w.T
    rot = hadamard(d)
    rows = {"case": "rot_q", "cols": d}
    spike = h.copy()
    spike[..., 0] *= 20.0  # one outlier channel, the situation rotation exists to fix
    for name, x in (("flat", h), ("spike", spike)):
        ref = x @ w.T
        for bits in (8, 4):
            plain = _deq_rows(x, bits) @ _deq_rows(w, bits).T
            turned = _deq_rows(x @ rot, bits) @ _deq_rows(w @ rot, bits).T
            rows[f"{name}_b{bits}"] = (
                f"plain:{np.linalg.norm(plain - ref) / np.linalg.norm(ref):.4f} "
                f"rot:{np.linalg.norm(turned - ref) / np.linalg.norm(ref):.4f}"
            )
    return rows


def _case_ef_sr():
    """Error feedback between quantised groups, and stochastic against nearest rounding, on one weight."""
    p, _, _ = _inputs(seed=14)
    w = p["blocks"][0]["qkv"]
    rows = {"case": "ef_sr"}
    for bits in (4, 3):
        plain = np.concatenate([_deq_rows(w[:, i : i + 32], bits) for i in range(0, w.shape[1], 32)], axis=1)
        held, carry = [], np.zeros((w.shape[0], 32))
        for i in range(0, w.shape[1], 32):
            blk = w[:, i : i + 32] + carry
            rec = _deq_rows(blk, bits)
            held.append(rec)
            carry = blk - rec
        ef = np.concatenate(held, axis=1)
        fast = w + np.random.default_rng(5).uniform(-1, 1, w.shape) * np.abs(w).max() / 2**bits
        sr = np.concatenate([_deq_rows(fast[:, i : i + 32], bits) for i in range(0, w.shape[1], 32)], axis=1)
        rows[f"b{bits}"] = (
            f"plain:{np.linalg.norm(plain - w) / np.linalg.norm(w):.4f} "
            f"ef:{np.linalg.norm(ef - w) / np.linalg.norm(w):.4f} "
            f"sr:{np.linalg.norm(sr - w) / np.linalg.norm(w):.4f}"
        )
    return rows


def _case_fp8_resid():
    """fp8 e4m3 weights and activations, and an int16 residual stream with a per-token exponent."""
    rows = {"case": "fp8_resid"}
    base = _logit_case("base", acts="int8", weights="ternary")["dCE"]
    for name, kw in (
        ("w_fp8", {"acts": "int8", "weights": "fp8"}),
        ("a_fp8", {"acts": "chan", "weights": "ternary", "abits": 3}),
        ("resid16", {"acts": "int8", "weights": "ternary", "resid": "pow2_15"}),
        ("resid12", {"acts": "int8", "weights": "ternary", "resid": "pow2_11"}),
    ):
        r = _logit_case(name, **kw)
        rows[name] = f"dCE_vs_base:{r['dCE'] - base:+.3g}"
    return rows


def _case_approx():
    """GELU as tanh, and exp as a cubic polynomial: both are different functions, not quantisation."""
    rows = {"case": "approx"}
    base = _logit_case("base")
    for name, kw in (("gelu_tanh", {"gelu": "tanh"}), ("exp_poly", {"softmax": "poly"})):
        r = _logit_case(name, **kw)
        rows[name] = f"dCE:{r['dCE'] - base['dCE']:+.3g} dlogit:{np.abs(r['max|dlogit|']).max():.3g}"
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


ART = "model_ref_codes.npz"
CKPT = "ck2.pt"
REAL = {"vocab": 8192, "ctx": 512, "d": 512, "layers": 8, "heads": 8, "ffn": 2048}
_R = {}


def set_shapes(s):
    """Point the module's geometry at a real checkpoint. forward() reads the global, so this comes first."""
    global SHAPES  # noqa: PLW0603
    SHAPES = dict(s)


def _int_tab(z, bits, name):
    raw, sc = z[name], z[name + "|scale"].astype(np.float64)
    b = bits[name]
    if b <= 4:
        top = 2 ** (b - 1) - 1
        codes = np.empty(raw.size * 2, np.float64)
        u = raw.astype(np.int16)  # uint8 minus top wraps negative codes to 255; widen first
        codes[0::2] = (u & 0x0F) - top
        codes[1::2] = ((u >> 4) & 0x0F) - top
    else:
        codes = raw.reshape(-1).astype(np.float64)
    return codes.reshape(sc.shape[0], -1) * sc


def artifact_params(path=ART):
    """The shipped artifact dequantised to float64, in this testbed's param layout.

    These dead-end questions are about the trained table, where row scales span decades; the 32-dim toy
    reproduces none of that.
    """
    from trainer.q158 import unpack_ternary  # noqa: PLC0415

    with np.load(path, allow_pickle=False) as z:
        bits = {n.split("|")[0]: int(n.split("|")[1]) for n in z["meta_int8"].tolist()}
        lo, pos = _int_tab(z, bits, "emb.weight"), _int_tab(z, bits, "pos.weight")
        hi_idx = z["meta_emb_hi"].astype(np.int64) if "meta_emb_hi" in z.files else np.zeros(0, np.int64)
        emb = np.zeros((lo.shape[0] + hi_idx.size, lo.shape[1]))
        emb[np.setdiff1d(np.arange(emb.shape[0]), hi_idx)] = lo
        if hi_idx.size:
            emb[hi_idx] = _int_tab(z, bits, "emb.weight.hi")
        names = z["meta_ternary"].tolist()
        layers = 1 + max(int(n.split(".")[1]) for n in names if n.startswith("blocks."))
        blocks = []
        for i in range(layers):
            blk = {}
            for ln in ("ln1", "ln2"):
                n = "blocks.%d.%s" % (i, ln)
                blk[ln] = (z[n + ".weight"].astype(np.float64), z[n + ".bias"].astype(np.float64))
            for w in ("qkv", "proj", "w1", "w2"):
                n = "blocks.%d.%s.weight" % (i, w)
                blk[w] = unpack_ternary(z[n], z[n + "|gamma"], z[n].shape[1] * 4).astype(np.float64)
            blocks.append(blk)
        lnf = (z["lnf.weight"].astype(np.float64), z["lnf.bias"].astype(np.float64))
    return {"emb": emb, "pos": pos, "lnf": lnf, "blocks": blocks}


def master_params(path=CKPT):
    """The trained fp32 masters: the network that was never used in a forward pass, gamma undamped."""
    import torch  # noqa: PLC0415

    sd = torch.load(path, weights_only=True, map_location="cpu")["model"]
    a = {k: v.double().numpy() for k, v in sd.items()}
    layers = 1 + max(int(k.split(".")[1]) for k in a if k.startswith("blocks."))
    blocks = [
        {
            "ln1": (a["blocks.%d.ln1.weight" % i], a["blocks.%d.ln1.bias" % i]),
            "ln2": (a["blocks.%d.ln2.weight" % i], a["blocks.%d.ln2.bias" % i]),
            **{w: a["blocks.%d.%s.weight" % (i, w)] for w in ("qkv", "proj", "w1", "w2")},
        }
        for i in range(layers)
    ]
    return {"emb": a["emb.weight"], "pos": a["pos.weight"], "lnf": (a["lnf.weight"], a["lnf.bias"]), "blocks": blocks}


def _real_tokens(seqs=2, path="data/shards_valid/shard-000000.bin"):
    tok = np.fromfile(path, dtype=np.uint16)[: seqs * REAL["ctx"]].astype(np.int64)
    return tok.reshape(seqs, REAL["ctx"])


def real():
    """The shipped model and 64 real held-out tokens, loaded once."""
    if "p" not in _R:
        set_shapes(REAL)
        _R["p"], _R["idx"] = artifact_params(), _real_tokens()
        _R["ref"] = forward(_R["p"], _R["idx"], **_REAL_KW)[0]
    return _R["p"], _R["idx"]


# tanh GELU moves the loss by 6e-08 (measured in the `approx` case) and makes a real-shape forward
# ~100x faster: the exact erf path is np.vectorize at 2M elements per block, 2.5 min per pass.
_REAL_KW = {"gelu": "tanh"}


def _real_loss(p, idx):
    lg, _ = forward(p, idx, **_REAL_KW)
    return ce(lg[:, :-1].reshape(-1, SHAPES["vocab"]), idx[:, 1:].reshape(-1))


def _real_dce(p, idx):
    loss = _real_loss(p, idx)
    return loss - _real_loss(_R["p"], idx), loss


def _ls_rows(w, bits=8, iters=3):
    """Per-row scale fitted by least squares instead of chosen as an absmax.

    This is the closed form s* = sum(W q) / sum(q^2), iterated; absmax is its one-step, error-maximising cousin.
    """
    top = 2 ** (bits - 1) - 1
    s = np.abs(w).max(axis=-1, keepdims=True) / top
    for _ in range(iters):
        q = np.clip(np.rint(w / np.maximum(s, 1e-12)), -top, top)
        s = np.maximum((w * q).sum(-1, keepdims=True) / np.maximum((q * q).sum(-1, keepdims=True), 1e-12), 1e-12)
    return np.clip(np.rint(w / s), -top, top) * s


def _tensor_rows(w, bits=8):
    """One scale for the whole tensor: the encoding the int8 dead end used."""
    top = 2 ** (bits - 1) - 1
    s = np.abs(w).max() / top
    return np.clip(np.rint(w / s), -top, top) * s


def _levels(w, n):
    """n-level uniform grid per row, centres fitted by least squares. 2 bits = 4 levels, the same bytes as ternary."""
    cent = np.linspace(-(n - 1) / 2, (n - 1) / 2, n)
    s = np.abs(w).max(axis=-1, keepdims=True) / abs(cent[0])
    q = None
    for _ in range(3):
        q = cent[np.abs(w[..., None] / s[..., None] - cent).argmin(-1)]
        s = np.maximum((w * q).sum(-1, keepdims=True) / np.maximum((q * q).sum(-1, keepdims=True), 1e-12), 1e-12)
    return q * s


def _map_weights(p, fn, keys=("qkv", "proj", "w1", "w2")):
    return {
        "emb": p["emb"],
        "pos": p["pos"],
        "lnf": p["lnf"],
        "blocks": [{**b, **{k: fn(b[k]) for k in keys}} for b in p["blocks"]],
    }


def _case_real_head():
    """Dead end: the ternary tied head was rejected at +0.4265 nats, blamed on a per-tensor int8 scale.

    The head IS the embedding here, so this arm is also the ternary-embedding question, priced on the real
    table instead of through QAT.
    """
    p, idx = real()
    emb = p["emb"]
    codes, gamma = _ternary(emb)
    rows = {"case": "real_head", "base_loss": round(_real_loss(p, idx), 4)}
    arms = {
        "i8_all": _deq_rows(emb, 8),
        "q4_absmax": _deq_rows(emb, 4),
        "q4_ls": _ls_rows(emb, 4),
        "ter_row": codes * gamma,
        "ter_abs": codes * np.abs(emb).mean(),
        "ter_ls": _levels(emb, 3),
        "lev16_ls": _levels(emb, 16),
    }
    for name, w in arms.items():
        dce, loss = _real_dce({**p, "emb": w}, idx)
        dl = np.abs(forward({**p, "emb": w}, idx, **_REAL_KW)[0] - _R["ref"]).mean()
        rows[name] = "dCE:%+.3g loss:%.4f |dlogit|:%.2g" % (dce, loss, dl)
    return rows


def _case_real_int8():
    """Dead end: post-hoc int8 on a ternary-trained model read 7.04.

    The note blames the scale, so fit it instead of taking an absmax.
    """
    p, idx = real()
    rows = {"case": "real_int8"}
    for name, fn in (("absmax", _deq_rows), ("ls", _ls_rows), ("per_tensor", _tensor_rows)):
        dce, loss = _real_dce(_map_weights(p, fn), idx)
        rows[name] = "dCE:%+.3g loss:%.4f" % (dce, loss)
    return rows


_BLK_KEYS = ("qkv", "proj", "w1", "w2")


def _flat(p):
    """Every weight matrix keyed once: "emb", and "0.qkv" ... "7.w2". A per-row repair needs one dict."""
    out = {"emb": p["emb"]}
    for i, b in enumerate(p["blocks"]):
        out.update({"%d.%s" % (i, k): b[k] for k in _BLK_KEYS})
    return out


def _unflat(p, d):
    return {
        "emb": d["emb"],
        "pos": p["pos"],
        "lnf": p["lnf"],
        "blocks": [{**b, **{k: d["%d.%s" % (i, k)] for k in _BLK_KEYS}} for i, b in enumerate(p["blocks"])],
    }


def _row_scale(p, s):
    """Scale every weight row by s, the shape of every cheap repair of the damped masters."""
    return _unflat(p, {k: v * s[k] for k, v in _flat(p).items()})


def _case_real_repair():
    """Dead end: no cheap repair of the damped masters (best global alpha 0.6 -> 2.2853).

    A global alpha is one number for a per-row problem, so fit the scale instead of choosing it.
    """
    p, idx = real()
    m = master_params()
    fp, fm = _flat(p), _flat(m)
    rows = {"case": "real_repair", "codes": round(_real_loss(p, idx), 4), "masters": round(_real_loss(m, idx), 4)}

    def const(a):
        return {k: np.full((v.shape[0], 1), a, np.float64) for k, v in fm.items()}

    arms = {
        "a0618": const(0.618),
        "rms_match": {
            k: np.linalg.norm(fp[k], axis=1, keepdims=True)
            / np.maximum(np.linalg.norm(fm[k], axis=1, keepdims=True), 1e-12)
            for k in fm
        },
        "ls_row": {
            k: (fm[k] * fp[k]).sum(1, keepdims=True) / np.maximum((fp[k] * fp[k]).sum(1, keepdims=True), 1e-12)
            for k in fm
        },
    }
    for name, s in arms.items():
        rows[name] = round(_real_loss(_row_scale(m, s), idx), 4)
    # a coarse alpha sweep is enough here: the question is whether ONE number per model can repair it
    sweep = {a: _real_loss(_row_scale(m, const(a)), idx) for a in (0.4, 0.6, 0.8, 1.0)}
    rows["best_alpha"] = "%s %.4f" % min(sweep.items(), key=lambda kv: kv[1])
    return rows


def _case_real_bits2():
    """Dead end: ternary beat 4 levels at equal bytes (5.0040 vs 5.3476).

    Post-hoc error says whether the 4-level loss was the grid or the training.
    """
    p, idx = real()
    rows = {"case": "real_bits2"}
    for name, fn in (
        ("ter", lambda w: _ternary(w)[0] * _ternary(w)[1]),
        ("lev4", lambda w: _levels(w, 4)),
        ("lev8", lambda w: _levels(w, 8)),
    ):
        dce, loss = _real_dce(_map_weights(p, fn), idx)
        rows[name] = "dCE:%+.3g loss:%.4f" % (dce, loss)
    return rows


def _case_real_rank():
    """Dead end: rank-96 embedding +0.614 under training. Post-hoc truncation prices the table's rank."""
    p, idx = real()
    u, sv, vt = np.linalg.svd(p["emb"], full_matrices=False)
    rows = {"case": "real_rank"}
    for r in (32, 96, 192, 256, 384):
        dce, loss = _real_dce({**p, "emb": (u[:, :r] * sv[:r]) @ vt[:r]}, idx)
        rows["r%d" % r] = "dCE:%+.3g loss:%.4f" % (dce, loss)
    rows["energy96"] = "%.4f" % ((sv[:96] ** 2).sum() / (sv**2).sum())
    return rows


def _case_real_emb_bits():
    """The shipped table keeps 30% of rows at 8 bits. Price moving those bytes to 3 and 2 bits per element."""
    p, idx = real()
    with np.load(ART, allow_pickle=False) as z:
        hi = z["meta_emb_hi"].astype(np.int64)
    m = master_params()["emb"]
    rows, d = m.shape
    rest = 5_086_719  # blocks, pos, scales and metadata, measured from the shipped file
    out = {"case": "real_emb_bits", "rows_hi": str(hi.size)}
    for name, keep_hi, bits in (("lo4", True, 4), ("lo3", True, 3), ("lo2", True, 2), ("un3", False, 3)):
        e = _ls_rows(m, bits).astype(np.float64)
        if keep_hi:
            e[hi] = _ls_rows(m, 8)[hi]
        n_hi = hi.size if keep_hi else 0
        size = (rows - n_hi) * d * bits / 8 + n_hi * d + rest
        dce, loss = _real_dce({**p, "emb": e}, idx)
        out[name] = "dCE:%+.4f MiB:%.2f" % (dce, size / 2**20)
    return out


def _case_adam8_log():
    """Dead end: 8-bit Adam state diverged (uint8 of sqrt(v) zeroed small entries).

    Retested in the log2 domain, where a scale-free quantity belongs.
    """
    rng = np.random.default_rng(0)
    n, steps, group, lr, eps = 4096, 20, 64, 1e-2, 1e-8
    tgt = rng.normal(0, 1, n)
    curv = np.exp(rng.uniform(-12, 2, n))

    def enc_v(v, kind):
        g = v.reshape(-1, group)
        if kind == "sqrt8":
            r = np.sqrt(g)
            sc = np.maximum(r.max(axis=1, keepdims=True), 1e-30)
            return ((np.rint(r / sc * 255.0) / 255.0 * sc) ** 2).reshape(-1)
        lo = np.log2(np.maximum(g.min(axis=1, keepdims=True), 1e-60))
        span = np.maximum(np.log2(np.maximum(g.max(axis=1, keepdims=True), 1e-60)) - lo, 1e-30)
        b = np.rint((np.log2(np.maximum(g, 1e-60)) - lo) / span * 255.0)
        return (2.0 ** (lo + span * b / 255.0)).reshape(-1)

    def run(kind=None):
        th, m, v = np.zeros(n), np.zeros(n), np.zeros(n)
        for _ in range(steps):
            g = curv * (th - tgt) / n
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            vq = v if kind is None else enc_v(v, kind)
            th = th - lr * m / (np.sqrt(np.maximum(vq, 0.0)) + eps)
        return float(0.5 * (curv * (th - tgt) ** 2).mean())

    base = run()
    rows = {"case": "adam8_log", "curv_decades": 14, "fp64": "%.6g" % base}
    for kind in ("sqrt8", "log8"):
        got = run(kind)
        rows[kind] = "%.6g x%.4f" % (got, got / base)
        rows[kind + "_ratio"] = round(got / base, 5)
    return rows


def _absmax_rows(w, bits=4):
    top = 2 ** (bits - 1) - 1
    step = np.abs(w).max(axis=1, keepdims=True) / top
    step = np.maximum(step, 1e-30)
    return np.clip(np.rint(w / step), -top, top) * step


def _lloyd_rows(w, levels=16, iters=20):
    """Per-row 1-D Lloyd-Max codebook: the optimal scalar quantiser at that bit width."""
    lo, hi = w.min(axis=1, keepdims=True), w.max(axis=1, keepdims=True)
    q = lo + (hi - lo) * (np.arange(levels)[None, :] + 0.5) / levels
    for _ in range(iters):
        edge = (q[:, 1:] + q[:, :-1]) / 2
        idx = (w[:, :, None] > edge[:, None, :]).sum(axis=2).clip(0, levels - 1)
        cnt = np.zeros_like(q)
        tot = np.zeros_like(q)
        np.add.at(cnt, (np.arange(w.shape[0])[:, None], idx), 1.0)
        np.add.at(tot, (np.arange(w.shape[0])[:, None], idx), w)
        q = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), q)
        q = np.sort(q, axis=1)
    edge = (q[:, 1:] + q[:, :-1]) / 2
    idx = (w[:, :, None] > edge[:, None, :]).sum(axis=2).clip(0, levels - 1)
    return np.take_along_axis(q, idx, axis=1), q


def _case_real_emb_cb():
    """Is the shipped 4-bit low-row grid the best 4-bit grid? Uniform absmax vs a per-row 16-level codebook."""
    p, idx = real()
    with np.load(ART, allow_pickle=False) as z:
        hi = z["meta_emb_hi"].astype(np.int64)
    m = master_params()["emb"]
    rows, d = m.shape
    lo_rows = np.setdiff1d(np.arange(rows), hi)
    rest = 5_086_719
    base_lo = (rows - hi.size) * d * 4 / 8
    out = {"case": "real_emb_cb", "rows_hi": str(hi.size)}
    arms = {
        "ship_absmax": (_absmax_rows(m[lo_rows], 4), 0),
        "cb16_fp16lvl": (_lloyd_rows(m[lo_rows], 16)[0], (rows - hi.size) * 16 * 2),
        "cb16_fp32lvl": (_lloyd_rows(m[lo_rows], 16)[0], (rows - hi.size) * 16 * 4),
        "uniform8": (_absmax_rows(m[lo_rows], 8), (rows - hi.size) * d * 4 / 8),
    }
    for name, (e_lo, extra) in arms.items():
        e = p["emb"].copy()
        e[lo_rows] = e_lo
        dce, _ = _real_dce({**p, "emb": e}, idx)
        size = rest + base_lo + extra
        out[name] = "dCE:%+.5f MiB:%.2f" % (dce, size / 2**20)
    return out


CASES_FN = {
    "fp32": lambda: _logit_case("fp32"),
    "int8": lambda: _logit_case("int8", acts="int8", weights="int8"),
    "ternary": lambda: _logit_case("ternary", weights="ternary"),
    "static": lambda: _logit_case("static", softmax="static"),
    "chunked": _case_chunked,
    "fold": _case_fold,
    "bfp": _case_bfp,
    "attnin8": _case_attnin8,
    "act_bits": _case_act_bits,
    "w_bits": _case_w_bits,
    "emb_block": _case_emb_block,
    "resid": _case_resid,
    "group_scale": _case_group_scale,
    "act_chan": _case_act_chan,
    "asym": _case_asym,
    "ce_prec": _case_ce_prec,
    "rot_q": _case_rot_q,
    "ef_sr": _case_ef_sr,
    "fp8_resid": _case_fp8_resid,
    "approx": _case_approx,
    "favor": _case_favor,
    "real_head": _case_real_head,
    "real_int8": _case_real_int8,
    "real_repair": _case_real_repair,
    "real_bits2": _case_real_bits2,
    "real_emb_cb": _case_real_emb_cb,
    "real_rank": _case_real_rank,
    "real_emb_bits": _case_real_emb_bits,
    "adam8_log": _case_adam8_log,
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
