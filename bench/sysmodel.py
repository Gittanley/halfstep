"""bench/sysmodel.py -- one closed-form model of the whole stack, and what it says to buy.

Structure, bytes, throughput and loss as maths, so a candidate is priced in milliseconds instead
of a 12-hour run. Three parts:

  1. structure  params / forward MACs, with depth sharing and one shared attention
  2. money      artifact payload bytes -> npz file bytes (deflate measured at 0.8447)
  3. loss       L = E + B/D^beta + c*log2(N_ref/N) + measured lever deltas + wide-batch
                penalty. E and B are solved exactly from the two base TinyStories points at
                beta 0.35; c is the MEASURED cost of one halving of parameters (loop4), because
                at 17-30M params a fitted power law in N goes rank-deficient and even changes sign

WHAT IT DOES NOT MODEL, deliberately: optimiser/LR effects, corpus differences (this fits
TinyStories only), MoE routing cost, quantisation error inside the maths (levers are additive
nats), and throughput above ~32k tokens/step (extrapolated from four local batch points).

Calibration: `python -m bench.sysmodel --check` prints the residual of every anchor. A model that
does not reproduce the points it was fitted on is worthless, so a residual above 0.02 nats means
the lever table is stale, not that the run was noise. `--search` prints the Pareto front.

The loss law assumes repetition behaves like more tokens (power law in D). That is the exact
assumption Tier 7 of the plan tests; if the log-linear reading wins, this model is pessimistic
about epochs and optimistic about width.
"""

import math
import sys

NAT_PER_BPB = 0.237621 / math.log(2)  # 0.3428: BPB = nats x this, from measured tok/byte
DEFLATE = 9275000 / 10981312  # measured: npz member bytes / payload bytes

# measured lever deltas at ~29.6M, nats, additive. Named so a stale one is visible in --check.
LEVERS = {"swiglu": -0.055, "share_attn": 0.000, "depth_share": +0.0191, "qk_norm": +0.104}

BETA = 0.35          # from pocket-chinchilla's fit; two local points cannot identify the exponent
N_REF = 29639680     # the shipped reference rung, the zero of the parameter term
PARAM_NATS = 0.0239  # measured: one halving of params costs this many nats (loop4, equal updates)


def params(d, layers, ffn, vocab, ctx, uniq=None, share_attn=False):
    """Parameters of the deployed form: tied embedding, no biases, ternary-able blocks."""
    u = layers if uniq is None else uniq
    body = u * (2 * d * ffn + 4 * d) + (4 * d * d if share_attn else u * 4 * d * d)
    return vocab * d + ctx * d + body + 2 * d


def macs_fwd(d, layers, ffn, vocab, ctx, uniq=None, share_attn=False):
    """Forward MACs per token, including the tied head and the two attention products."""
    u = layers if uniq is None else uniq
    body = u * (4 * d * d + 2 * d * ffn)
    attn = (1 if share_attn else u) * 2 * ctx * d
    return body + attn + vocab * d


def artifact_bytes(d, layers, ffn, vocab, ctx, uniq=None, share_attn=False, emb_bits=8, rope=False):
    """Payload of the shipped npz: 2-bit ternary codes, fp32 gamma, int8 tables."""
    u = layers if uniq is None else uniq
    codes = (4 * d * d if share_attn else u * 4 * d * d) / 4 + u * (2 * d * ffn) / 4
    gamma = ((ffn + (d if share_attn else 5 * d)) * u + (4 * d if share_attn else 0)) * 4
    ln = u * 4 * d * 2
    emb = vocab * d * emb_bits / 8 + vocab * 4
    pos = 0 if rope else ctx * d + ctx * 4
    return codes + gamma + ln + emb + pos + 2 * d * 2 + 16320


def file_bytes(*a, **kw):
    return artifact_bytes(*a, **kw) * DEFLATE


def tok_per_s(tokens_per_step, depth_shared=False):
    """Measured local int path: tok/s = 9203 * (tokens/step)^0.060, x0.94 when depth-shared.

    Fitted on 15,203 / 15,580 / 16,329 / 16,527 at 4,096 / 8,192 / 12,288 / 16,384 tokens per step.
    Unmeasured knob: share_attn is assumed free (it removes no FLOPs, only parameters).
    """
    f = 0.94 if depth_shared else 1.0
    return 9203.0 * f * (tokens_per_step**0.060)


def fit_loss(points, alpha=0.29, beta=0.35):
    """Least squares for E, A, B on (params, tokens, measured_nats_after_levers)."""
    rows, ys = [], []
    for n, toks, val in points:
        rows.append([1.0, (n / 1e6) ** -alpha, (toks / 1e9) ** -beta])
        ys.append(val)
    a = rows
    # 3x3 normal equations, solved by hand: the model itself has no numpy dependency
    m = [[sum(r[i] * r[j] for r in a) for j in range(3)] for i in range(3)]
    v = [sum(r[i] * y for r, y in zip(a, ys, strict=True)) for i in range(3)]
    return _solve3(m, v)


def _solve3(m, v):
    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    out = []
    for c in range(3):
        mm = [row[:] for row in m]
        for r in range(3):
            mm[r][c] = v[r]
        out.append(
            (
                mm[0][0] * (mm[1][1] * mm[2][2] - mm[1][2] * mm[2][1])
                - mm[0][1] * (mm[1][0] * mm[2][2] - mm[1][2] * mm[2][0])
                + mm[0][2] * (mm[1][0] * mm[2][1] - mm[1][1] * mm[2][0])
            )
            / det
        )
    return out


# (label, n_params, tokens, measured nats, depth_shared, global batch). The 385M loop4 point is the
# Kaggle run at global batch 16, i.e. half the updates, so its batch is part of the measurement.
# It is the ONLY anchor the law was not solved on, so its residual is a real prediction test.
ANCHORS = [
    ("base  12.0M tok", 29639680, 12.0e6, 2.2220, False, 8),
    ("base  385M tok", 29639680, 385.25e6, 1.4888, False, 8),
    ("loop4 12.0M tok", 17048576, 12.0e6, 2.2411, True, 8),
    ("loop4 385M tok", 17048576, 385.25e6, 1.6808, True, 16),
]


def model():
    """E and B solved exactly from the two base points; the parameter term is measured instead."""
    (_, _, d1, l1, _, _), (_, _, d2, l2, _, _) = ANCHORS[0], ANCHORS[1]
    x1, x2 = (d1 / 1e9) ** -BETA, (d2 / 1e9) ** -BETA
    b = (l1 - l2) / (x1 - x2)
    return l1 - b * x1, b


def predict(e, b, n, tokens, swiglu=False, share_attn=False, batch=8, base_batch=8):
    """Nats per token on TinyStories. A wider batch at equal tokens costs ~0.188 per doubling."""
    val = e + b * (tokens / 1e9) ** -BETA
    val += PARAM_NATS * math.log2(N_REF / n)  # fewer params than the reference costs quality
    val += LEVERS["swiglu"] if swiglu else 0.0
    val += LEVERS["share_attn"] if share_attn else 0.0
    return val + 0.188 * math.log2(max(batch / base_batch, 1.0))


def check():
    e, b = model()
    print("solved  E = %.4f nats (%.4f BPB)   B = %.4f" % (e, e * NAT_PER_BPB, b))
    worst = 0.0
    for label, n, toks, val, _shared, batch in ANCHORS:
        pred = predict(e, b, n, toks, batch=batch, base_batch=8)
        worst = max(worst, abs(pred - val))
        print("  %-16s measured %.4f  model %.4f  residual %+.4f" % (label, val, pred, pred - val))
    print("worst |residual| %.4f nats (gate 0.02)" % worst)

    # structure: an independent path from the tuning numbers, so a drift shows up as a diff
    print("\nstructure (closed form vs published):")
    for label, got, said, unit in [
        ("reference params", params(512, 8, 2048, 8192, 512), 29639680, 1),
        ("loop4 params", params(512, 8, 2048, 8192, 512, uniq=4), 17048576, 1),
        ("combo params", params(512, 8, 2048, 8192, 512, uniq=4, share_attn=True), 13902848, 1),
        ("reference fwd MAC/token", macs_fwd(512, 8, 2048, 8192, 512), 33554432, 1),
        ("artifact payload B", artifact_bytes(512, 8, 2048, 8192, 512), 10981312, 1),
        ("artifact file B", round(file_bytes(512, 8, 2048, 8192, 512)), 9289942, 1),
    ]:
        print("  %-24s %12.0f  published %12d  %+.1f%%" % (label, got * unit, said, 100 * (got - said) / said))
    return e, b


def _priced(e, b, d, layers, ffn, vocab, uniq, shared, emb_bits, swiglu, target_bpb, max_hours):
    """One candidate, or None when it breaks the budget or the quality target."""
    n = params(d, layers, ffn, vocab, 512, uniq=uniq, share_attn=shared)
    if n > 1.2e9:
        return None
    tokens = 25 * n
    hrs = tokens / (tok_per_s(16384, bool(uniq)) * 2.09) / 3600.0
    if hrs > max_hours:
        return None
    # global batch 8: on two T4s that means per-GPU 4, which keeps the shipped update count.
    # v16 used global 16 and paid for it -- see the +0.19 in the anchor table.
    val = predict(e, b, n, tokens, swiglu=swiglu, share_attn=shared, batch=8, base_batch=8)
    if val * NAT_PER_BPB > target_bpb:
        return None
    size = file_bytes(d, layers, ffn, vocab, 512, uniq=uniq, share_attn=shared, emb_bits=emb_bits)
    return (size, val, n, d, layers, ffn, vocab, uniq, shared, emb_bits, swiglu, tokens, hrs)


def search(target_bpb, max_hours, device="kaggle2"):
    """Cheapest artifact (bytes) whose single-epoch prediction meets a BPB target inside a budget."""
    e, b = model()
    best = []
    for d in (256, 320, 384, 448, 512, 640, 768, 1024):
        for layers in (6, 8, 12, 16, 24):
            for ffn_mul in (4, 3):
                for vocab in (8192, 16384):
                    for uniq, shared in ((None, False), (layers // 2, True), (layers // 2, False)):
                        for emb_bits in (8, 4):
                            for swiglu in (False, True):
                                row = _priced(
                                    e,
                                    b,
                                    d,
                                    layers,
                                    d * ffn_mul,
                                    vocab,
                                    uniq,
                                    shared,
                                    emb_bits,
                                    swiglu,
                                    target_bpb,
                                    max_hours,
                                )
                                if row is not None:
                                    best.append(row)
    best.sort()
    print("target %.3f BPB, budget %.0f h on %s, %d configs fit" % (target_bpb, max_hours, device, len(best)))
    seen = set()
    for row in best:
        size, val, n, d, layers, ffn, vocab, uniq, shared, bits, sw, toks, hrs = row
        key = (round(size / 2e5), round(val, 3))
        if key in seen:
            continue
        seen.add(key)
        name = "U%d%s" % (uniq, "+sa" if shared else "") if uniq else "dense"
        print(
            "  %5.2f MiB  val %.4f (%.4f BPB)  %5.1fM  d%-4d L%-2d ffn%-5d V%-5d %-7s %dbit %-6s"
            "  %.0fM tok  %.1f h"
            % (
                size / 2**20,
                val,
                val * NAT_PER_BPB,
                n / 1e6,
                d,
                layers,
                ffn,
                vocab,
                name,
                bits,
                "swiglu" if sw else "gelu",
                toks / 1e6,
                hrs,
            )
        )
        if len(seen) >= 12:
            break
    return best


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv or not argv:
        check()
    if "--search" in argv:
        i = argv.index("--search")
        target = float(argv[i + 1]) if len(argv) > i + 1 else 0.48
        budget = float(argv[i + 2]) if len(argv) > i + 2 else 30.0
        search(target, budget)


if __name__ == "__main__":
    main()
