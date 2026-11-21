"""trainer/cost_model.py -- exact MAC accounting for one training step.

Conventions this file exists to keep straight:
  - 6*N*D is FLOPs. MACs are 3*N*D. Our measured engines report T-MAC/s, so every
    time here is computed from MACs. Mixing the two overstates a schedule by 2x.
  - A MAC is one multiply-add, so 4.13 T-MAC/s == 8.26 TFLOP/s.
  - Attention terms (ctx*d per layer for the score and the value product) are real
    MACs that the "6ND" rule of thumb omits: they add 12.5% here at ctx=512.
  - Non-GEMM work (softmax, layernorm, residuals, optimizer) is counted in element
    visits and NOT timed, so every duration below is a lower bound.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Cfg:
    vocab: int = 8192
    ctx: int = 512
    d: int = 512
    layers: int = 8
    heads: int = 8
    ffn: int = 2048
    tied: bool = True


# measured on this machine, in T-MAC/s (not TFLOP/s)
RATES = {
    "dp4a": 4.13e12,     # trainer/csrc/gemm_dp4a.cu: 42.7% of the 9.66 register ceiling
    "dp4a_dx": 3.75e12,  # trainer/csrc/gemm_dx.cu: 91% of the forward rate
    "dp4a_dw": 3.42e12,  # trainer/csrc/gemm_dw.cu: transposed staging costs 17%
    "bf16": 0.7315e12,   # torch bf16 autocast: 1.463 TFLOP/s / 2
    "fp32": 0.9390e12,   # torch fp32: 1.878 TFLOP/s / 2
    "dw_f32": 1.030e12,  # trainer/csrc/gemm_dw_f32.cu: the float-pipe wgrad the hybrid split needs
}

# integer dW does not run at the forward rate: the operands are token-major, so the
# staging step transposes through shared memory (measured 3.42 vs 4.13 T-MAC/s)
# "dw_f32" is the design choice: Task Z measured integer wgrad 1.44 loss worse at stack scale,
# so the step cost that matters is the float-pipe one, not the cheaper integer one.
DW_RATES = {"dp4a": RATES["dp4a_dw"], "dw_f32": RATES["dw_f32"],
            "bf16": RATES["bf16"], "fp32": RATES["fp32"]}
DX_RATES = {"dp4a": RATES["dp4a_dx"], "bf16": RATES["bf16"], "fp32": RATES["fp32"]}


def param_breakdown(cfg):
    per_layer = {
        "qkv": 3 * cfg.d * cfg.d,
        "attn_out": cfg.d * cfg.d,
        "ffn_up": cfg.d * cfg.ffn,
        "ffn_down": cfg.ffn * cfg.d,
    }
    body = cfg.layers * sum(per_layer.values())
    embed = cfg.vocab * cfg.d
    head = 0 if cfg.tied else cfg.vocab * cfg.d
    return {"per_layer": per_layer, "body": body, "embedding": embed,
            "head_separate": head, "total": body + embed + head}


def fwd_macs_per_token(cfg):
    """MACs per token for one forward pass, by group."""
    p = param_breakdown(cfg)
    head = cfg.vocab * cfg.d            # the tied embedding is still a dense matmul
    attn = cfg.layers * 2 * cfg.ctx * cfg.d   # QK^T and A*V, ctx*d each, per layer
    return {"body": p["body"], "head": head, "attention": attn,
            "embedding_gather": 0, "total": p["body"] + head + attn}


def step_macs_per_token(cfg):
    """One step == forward + backward, and backward is 2x forward stage by stage."""
    f = fwd_macs_per_token(cfg)["total"]
    return {"fwd": f, "bwd_dx": f, "bwd_dw": f, "total": 3 * f}


def non_gemm_visits_per_token(cfg):
    """Element visits for ops that carry no MACs. Untimed; listed for completeness."""
    per_layer = {
        "softmax_fwd": cfg.ctx,
        "softmax_bwd": cfg.ctx,
        "ln_fwd": 2 * cfg.d,
        "ln_bwd": 4 * cfg.d,
        "gelu_fwd": cfg.ffn,
        "gelu_bwd": cfg.ffn,
        "residuals": 4 * cfg.d,
    }
    return {k: v * cfg.layers for k, v in per_layer.items()}


def plan(cfg, dW_engine="dp4a"):
    """Time one step per token. dW_engine decides whether the weight-gradient GEMM
    stays on the integer pipe (dp4a) or must run bf16 (BitNet-style STE)."""
    s = step_macs_per_token(cfg)
    t_fwd = s["fwd"] / RATES["dp4a"]
    t_dx = s["bwd_dx"] / DX_RATES["dp4a"]    # dX = dOut x W (codes transposed, gamma folded)
    t_dw = s["bwd_dw"] / DW_RATES[dW_engine]  # dW = dOut^T x activations (transposed)
    return {"fwd_s": t_fwd, "bwd_dx_s": t_dx, "bwd_dw_s": t_dw,
            "step_s": t_fwd + t_dx + t_dw, "dW_engine": dW_engine}


def hours(cfg, tokens, dW_engine="dp4a"):
    return plan(cfg, dW_engine)["step_s"] * tokens / 3600.0


# Measured, not assumed (bench/train_bpe.py, 2026-11-19): 8k BPE with byte_fallback
# trained on a 200 MB head, evaluated on the held-out valid split.
#   train bytes 1,924,281,556   valid split 19.4 MB   stories 2,119,718
#   tokens/byte 0.2358 (valid) / 0.2381 (train tail)
# A byte-level tokenizer would be 1.0 tokens/byte, i.e. 4.2x the compute.
# Exact-duplicate removal is measured, not assumed (bench/dedup.py): 2,119,489 docs ->
# 1,799,248, i.e. 15.11% of stories and 15.64% of bytes are verbatim repeats.
# The 30.02% of the valid split that also appears in train is decontaminated before any
# quality screen, or dedup would be blamed for a leak artefact.
CORPUS = {
    "name": "TinyStories-v1 train",
    "bytes": 1_924_281_556,
    "bytes_dedup": 1_593_992_088,
    "tokens_per_byte": 0.2358,
    "tokens_per_byte_dedup": 0.2391,
    "stories": 2_119_718,
    "stories_dedup": 1_799_248,
    "valid_docs": 21_990,
    "valid_docs_clean": 15_389,
    "valid_leak_fraction": 0.3002,
}


def corpus_tokens(corpus=CORPUS, dedup=True):
    if dedup:
        return corpus["bytes_dedup"] * corpus["tokens_per_byte_dedup"]
    return corpus["bytes"] * corpus["tokens_per_byte"]


def epoch_hours(cfg=None, dW_engine="dp4a", corpus=CORPUS, dedup=True):
    """One epoch over the measured corpus. Defaults to the deduplicated corpus, which is
    the one the training plan intends to consume."""
    cfg = cfg or Cfg()
    return hours(cfg, corpus_tokens(corpus, dedup=dedup), dW_engine)


def hours_for_corpus(cfg, gigabytes, tokens_per_byte, dW_engine="dp4a"):
    """Epoch time for a corpus that is measured in BYTES.

    Cost is per token, so the tokenizer decides the schedule: a byte-level
    tokenizer is 1.0 tokens/byte and a 4-byte BPE is ~0.25, which is a 4x
    difference in compute for identical text. This is why every corpus
    figure in this project carries its tokens/byte.
    """
    return hours(cfg, gigabytes * 1e9 * tokens_per_byte, dW_engine)


def table(cfg, tokens):
    p = param_breakdown(cfg)
    f = fwd_macs_per_token(cfg)
    s = step_macs_per_token(cfg)
    a = plan(cfg, "dp4a")
    b = plan(cfg, "bf16")
    rows = ["# Cost model", "", "## Parameters", "", "| group | params |", "|---|---:|"]
    for k, v in p["per_layer"].items():
        rows.append("| %s (per layer) | %s |" % (k, format(v, ",")))
    rows += [
        "| body (x%d layers) | %s |" % (cfg.layers, format(p["body"], ",")),
        "| embedding (tied) | %s |" % format(p["embedding"], ","),
        "| **total** | **%s** |" % format(p["total"], ","),
        "", "## MACs per token", "", "| stage | MACs |", "|---|---:|",
        "| forward body | %s |" % format(f["body"], ","),
        "| forward head | %s |" % format(f["head"], ","),
        "| forward attention (ctx=%d) | %s |" % (cfg.ctx, format(f["attention"], ",")),
        "| **forward total** | **%s** |" % format(f["total"], ","),
        "| backward dX (integer: W is ternary) | %s |" % format(s["bwd_dx"], ","),
        "| backward dW | %s |" % format(s["bwd_dw"], ","),
        "| **step total** | **%s** |" % format(s["total"], ","),
        "",
        "The 6ND rule of thumb would say %s MACs per token; it omits the attention " % format(3 * p["total"], ","),
        "terms, which are %.1f%% of the true figure." % (100.0 * f["attention"] / f["total"]),
        "", "## Step time and epoch time", "",
        "| dW engine | fwd | bwd dX | bwd dW | step | %dM tokens |" % round(tokens / 1e6),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for eng, r in (("dp4a", a), ("bf16", b)):
        rows.append("| %s | %.1f us | %.1f us | %.1f us | %.1f us | %.2f h |" % (
            eng, r["fwd_s"] * 1e6, r["bwd_dx_s"] * 1e6, r["bwd_dw_s"] * 1e6,
            r["step_s"] * 1e6, r["step_s"] * tokens / 3600.0))
    rows += [
        "",
        "An integer dW saves %.1f h per epoch: that is the entire value of Task I6." % (
            (b["step_s"] - a["step_s"]) * tokens / 3600.0),
        "",
    ]
    return "\n".join(rows)


if __name__ == "__main__":
    import sys
    tok = float(sys.argv[1]) if len(sys.argv) > 1 else 470e6
    print(table(Cfg(), tok))
