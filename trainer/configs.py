"""trainer/configs.py -- the named rungs of the ladder, in one place.

Every experiment names a rung instead of repeating four numbers. Two config families exist
because they serve different purposes: `cost_model.Cfg` is the arithmetic model (GEMM MACs
and parameters, no positions or norms), `model.ModelCfg` is the real torch object. A test
asserts they agree up to exactly the difference that separates them, so neither can drift.

The regime numbers are the important part of this file. They record why a finding on one rung
cannot automatically be trusted on another: the embedding is 40% of micro and 14% of the
reference, so a micro result about the transformer body is measured in a different regime,
while a micro result about the tokenizer is measured in an amplified one.
"""

import dataclasses
from dataclasses import dataclass

from trainer.cost_model import Cfg, fwd_macs_per_token, param_breakdown
from trainer.loop import TrainCfg
from trainer.model import ModelCfg


@dataclass(frozen=True)
class Rung:
    name: str
    model: ModelCfg
    cost: Cfg
    train: TrainCfg
    trust: str  # what this rung may be believed about


def _rung(name, d, layers, heads, ffn, ctx, trust, lr, batch, seq):
    model = ModelCfg(vocab=8192, ctx=ctx, d=d, layers=layers, heads=heads, ffn=ffn)
    cost = Cfg(vocab=8192, ctx=ctx, d=d, layers=layers, heads=heads, ffn=ffn)
    train = TrainCfg(batch_size=batch, seq_len=seq, lr=lr, warmup=50, total_steps=2000)
    return Rung(name=name, model=model, cost=cost, train=train, trust=trust)


# Not in LADDER: a smoke rung for "does this code path run", never for a quality number. One step
# here costs about a millisecond, so a broken path is found in seconds instead of minutes.
TINY = _rung("tiny", 128, 2, 4, 512, 128, "nothing: code paths only", 3e-3, 4, 128)
MICRO = _rung(
    "micro",
    256,
    4,
    4,
    1024,
    256,
    "pipeline, checkpoints, resume, tokenizer/vocab (amplified), LR sanity",
    3e-3,
    16,
    256,
)
SMALL = _rung("small", 384, 6, 6, 1536, 512, "body architecture, data mixture, schedule shape", 2e-3, 12, 512)
REFERENCE = _rung("reference", 512, 8, 8, 2048, 512, "the final quality number only", 1.5e-3, 8, 512)

# The body of the borrowed-base flagship (SmolLM2-135M shape at the shipped 8192 vocabulary),
# in the ladder for nothing: it exists so a T4 session can quote tok/s and peak VRAM at the size the
# product route actually trains. Its lr and batch are the reference rung's, not measured here.
SMOL135 = _rung(
    "smol135",
    576,
    30,
    9,
    1536,
    512,
    "throughput and memory only: the flagship body size, no quality claim. Plain MHA and a "
    "GELU FFN, because `cost_model.Cfg` cannot express the flagship's grouped K/V or SwiGLU, "
    "so this is the body size, not the flagship's exact shape",
    1.5e-3,
    8,
    512,
)

# The borrowed base's EXACT shape (SmolLM2-135M: rope theta 1e5, 9 heads over 3 KV, SwiGLU at ffn
# 2304 under the 2/3 convention, rms eps 1e-5, tied, vocab 49152) so --warm-start can load its state
# dict strict. Not in LADDER: quality numbers here are fine-tune deltas against the same warm start,
# not from-scratch rungs.
SMOL135B = Rung(
    name="smol135b",
    model=ModelCfg(
        vocab=49152,
        ctx=8192,
        d=576,
        layers=30,
        heads=9,
        n_kv=3,
        ffn=2304,
        tied=True,
        swiglu=True,
        norm="rms",
        norm_eps=1e-5,
        pos_enc="rope",
        rope_theta=100000.0,
    ),
    cost=Cfg(vocab=49152, ctx=8192, d=576, layers=30, heads=9, ffn=2304),
    train=TrainCfg(batch_size=8, seq_len=512, lr=3e-4, warmup=50, total_steps=3000),
    trust="borrowed-base fine-tunes: compare arms against the same warm start, never against the ladder",
)

LADDER = (MICRO, SMALL, REFERENCE)


def with_vocab(rung, vocab):
    """Same rung with a different tokenizer vocabulary. The embedding and the tied head are the
    only things that change; the body, the schedule and the step budget stay put, which is what a
    vocab comparison needs."""
    return dataclasses.replace(
        rung,
        model=dataclasses.replace(rung.model, vocab=vocab),
        cost=dataclasses.replace(rung.cost, vocab=vocab),
    )


def get(name):
    for r in (*LADDER, TINY, SMOL135, SMOL135B):
        if r.name == name:
            return r
    names = ", ".join(r.name for r in (*LADDER, TINY))
    raise KeyError("unknown rung %r; have %s" % (name, names))


def regime(rung):
    """Parameter and MAC shares. These are the numbers that decide transfer."""
    pb = param_breakdown(rung.cost)
    m = fwd_macs_per_token(rung.cost)
    embed = rung.cost.vocab * rung.cost.d
    return {
        "params": pb["total"],
        "embed": embed,
        "body": pb["body"],
        "body_to_embed": pb["body"] / embed,
        "embed_share": embed / pb["total"],
        "attn_mac_share": m["attention"] / m["total"],
        "body_mac_share": m["body"] / m["total"],
    }
