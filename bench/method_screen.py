"""Training-method A/B on a fixed corpus: optimiser, LR, decay, clipping.

One variable per arm, paired seeds, same data order, held-out loss at the end. The point is comparability,
so every arm runs the same steps and the same rung; what changes is named in the arm's override dict.

A new corpus needs its own gate, not the 0.34 measured on TinyStories micro: see the printed paired sd.

Run: python -m bench.method_screen --arms base lion --steps 700 --seeds 5 --train data/shards_wt2 \\
         --val data/shards_wt2_valid
"""

import argparse
import time

import numpy as np
import torch

from bench.qat_screen import paired
from bench.qat_screen import run_arm as qat_run_arm
from trainer.configs import LADDER
from trainer.eval import heldout_batches

RUNGS = {r.name: r for r in LADDER}
ARMS = {
    "base": {},
    "lion": {"opt": "lion"},
    "lion_lr5": "lion_lr5",
    "lion_lr10": "lion_lr10",
    "sgd": {"opt": "sgd"},
    # 8-bit moments: fp8 m + log2 v, 2.19 B/param, +26% step time at the reference rung
    "opt8": {"opt": "opt8"},
    "lr2x": "lr2x",
    "lr_half": "lr_half",
    "wd0": {"weight_decay": 0.0},
    "wd_higher": "wd_higher",
    # integer GEMM path in torch: forward and dX integer, then dW integer as well
    "int": {"int_gemm": True},
    "int_dw": {"int_gemm": True, "int_dw": True},
    "int_head": {"int_gemm": True, "int_dw": True, "int_head": True},
    "muon": "muon",
    # P2.1: GQA costs no step time and -12.5% params at the reference rung; only quality is unmeasured
    "gqa2": {"n_kv": 2},
    "muon_lr10": "muon_lr10",
    # eval protocol matched to the small rung so losses are comparable across rungs
    "ctx512": "ctx512",
    "vocab16k": "vocab16k",
    "emb_int8": "emb_int8",
    "emb_rank": "emb_rank",
    "q4": "q4",
    "q8": "q8",
    "adamw_time": "adamw_time",
    "muon_time": "muon_time",
    "muon_fast": "muon_fast",
    "bigbatch": "bigbatch",
    "bigbatch_lion": "bigbatch_lion",
    "qknorm": "qknorm",
    "qknorm_lr2": "qknorm_lr2",
    "rmsnorm": "rmsnorm",
    "loop3": {"layers": 3, "depth": 6},
    "loop2": {"layers": 2, "depth": 6},
    "loop4": {"layers": 4, "depth": 8},
    # ternary weights with the quantisation residual carried between steps (trainer/qat.py:ternary_ef)
    "ef": {"_qat": "ternary_ef"},
    "mlp_share": {"share_mlp": True},
    "attn_share": {"share_attn": True},
    # the structural finding combined: 4 distinct blocks, one attention for all 8 depths
    "combo": {"layers": 4, "depth": 8, "share_attn": True},
    # the same with the exact Hadamard rotation; RMSNorm is required for it to be a reparameterisation
    "combo_rot": {"layers": 4, "depth": 8, "share_attn": True, "norm": "rms", "rot": True},
    # gate*up at 2/3 width: the parameter count stays level with the GELU FFN
    "swiglu": {"swiglu": True},
    # position encodings that carry position in attention instead of a learned table
    # (rope and alibi each drop the ctx*d table: -262,144 parameters at the reference rung)
    "rope": {"pos_enc": "rope"},
    "alibi": {"pos_enc": "alibi"},
    "lslope": {"pos_enc": "lslope"},
    # one shared key/value head for every query head: the far end of the GQA axis
    "mqa": {"n_kv": 1},
    # PLAN Part 10 T4: ALiBi is the only position scheme that can grow with context (no table),
    # so the same 4,096 tokens per step at 4x and 8x the sequence length is the arm that proves it.
    # PLAN T5: the same ~29.6M parameters in a different shape. A recipe that only works at
    # d512/L8 is not a recipe, it is a coincidence, and the 1B extrapolation in claim C4 leans on it.
    "wide": {"d": 768, "layers": 4, "ffn": 2048, "heads": 12},
    "deep": {"d": 384, "layers": 14, "ffn": 1536, "heads": 6},
    "alibi_ctx1024": {"pos_enc": "alibi", "ctx": 1024, "batch_size": 4, "seq_len": 1024},
    "alibi_ctx2048": {"pos_enc": "alibi", "ctx": 2048, "batch_size": 2, "seq_len": 2048},
    # the same levers composed: a modern-recipe stack against the classic one
    "rope_swiglu": {"pos_enc": "rope", "swiglu": True},
    "rope_gqa2": {"pos_enc": "rope", "n_kv": 2},
    "alibi_gqa2": {"pos_enc": "alibi", "n_kv": 2},
    "rope_swiglu_gqa2": {"pos_enc": "rope", "swiglu": True, "n_kv": 2},
    # exact reparameterisation of the residual stream (needs rms norm), and an untied head
    "rot_rms": {"norm": "rms", "rot": True},
    "untied": {"tied": False},
    # one extra block predicting t+2 through the same head; discarded at export
    "mtp": {"mtp": 0.3},
    "mtp01": {"mtp": 0.1},
    # the deployable arithmetic: does the MLP-shape win survive ternary weights and int8 acts
    "int_swiglu": {"int_gemm": True, "int_dw": True, "int_head": True, "swiglu": True},
    # depth against width at level parameters (small rung: 13.96M base, 13.84M deep, 13.53M wide).
    # Sizing note: both need a 2+ hour run to resolve a 0.05 effect, so they are not screened at micro.
    "shape_deep": {"d": 320, "layers": 9, "heads": 8, "ffn": 1280},
    "shape_wide": {"d": 448, "layers": 4, "heads": 8, "ffn": 1792},
    # integer path controlled for batch size: 700 steps at batch 16 vs 350 at batch 32 = equal tokens
    "int_ref": {"int_gemm": True, "int_dw": True, "int_head": True},
    "int_b32_lr2": "int_b32_lr2",
    "int_b32_lr14": "int_b32_lr14",
    # 531 steps at batch 32 is the same wall clock as 700 steps at batch 16 on the micro rung
    # (47,871 against 32,664 tok/s measured)
    "int_b32_time": {
        "int_gemm": True,
        "int_dw": True,
        "int_head": True,
        "checkpoint": True,
        "batch_size": 32,
        "_steps": 531,
    },
    "int_half": {"int_gemm": True, "int_dw": True, "int_head": True, "_steps": 350},
    "int_b32": {
        "int_gemm": True,
        "int_dw": True,
        "int_head": True,
        "checkpoint": True,
        "batch_size": 32,
        "_steps": 350,
    },
    # the gradient noise scale grows ~10x during a run (bench/gns.py), so this spends the same 2.87M
    # tokens as int_ref with 8/16/32 in thirds: 466 + 233 + 117 = 816 steps instead of 700
    "int_ramp": {
        "int_gemm": True,
        "int_dw": True,
        "int_head": True,
        "checkpoint": True,
        "_ramp": [[466, 8], [233, 16], [117, 32]],
        "_steps": 816,
    },
    # the other end of the same budget: if the wide-batch cost is an update-count term, batch 8 with
    # twice the updates must win at equal tokens (1400 x 8 x 256 = 700 x 16 x 256 = 2.87M)
    "int_b8": {"int_gemm": True, "int_dw": True, "int_head": True, "batch_size": 8, "_steps": 1400},
    # one more doubling of updates at the same token budget (2800 x 4 x 256): where does it stop paying?
    "int_b4": {"int_gemm": True, "int_dw": True, "int_head": True, "batch_size": 4, "_steps": 2800},
    # GQA at reference scale, 15M tokens at batch 8 x 512 (3,662 steps) against a matched base.
    # It is a parameter lever, not a speed one (+75 MiB less VRAM at batch 8, step time unchanged),
    # so the only open question is what the -3.7M parameters (-12.5%) cost in nats.
    "int_15m": {"int_gemm": True, "int_dw": True, "int_head": True, "batch_size": 8, "_steps": 3662},
    "gqa2_15m": {"int_gemm": True, "int_dw": True, "int_head": True, "batch_size": 8, "n_kv": 2, "_steps": 3662},
    "gqa4_15m": {"int_gemm": True, "int_dw": True, "int_head": True, "batch_size": 8, "n_kv": 4, "_steps": 3662},
    # SwiGLU at the reference rung on TinyStories, 15M tokens: micro measured -0.0295 (1.4 sigma, int
    # path) and small -0.0546 (fp32). This is the arm that decides whether the next big run has it.
    "int_swiglu_15m": {
        "int_gemm": True,
        "int_dw": True,
        "int_head": True,
        "swiglu": True,
        "batch_size": 8,
        "_steps": 3662,
    },
}


RELATIVE = {
    # fp32 control for the ternary/fp32 ladder (PLAN Part 10, claim C3): no quantisation at all
    "fp32": lambda _cfg: {"_qat": "fp32"},
    "int_b32_lr14": lambda cfg: {
        "int_gemm": True,
        "int_dw": True,
        "int_head": True,
        "checkpoint": True,
        "batch_size": 32,
        "_steps": 350,
        "lr": cfg.lr * 1.4,
    },
    # wide batch halves the update count, so the matched arm doubles the peak LR
    "int_b32_lr2": lambda cfg: {
        "int_gemm": True,
        "int_dw": True,
        "int_head": True,
        "checkpoint": True,
        "batch_size": 32,
        "_steps": 350,
        "lr": cfg.lr * 2,
    },
    "lr2x": lambda cfg: {"lr": cfg.lr * 2},
    "lr_half": lambda cfg: {"lr": cfg.lr * 0.5},
    "lion_lr5": lambda cfg: {"opt": "lion", "lr": cfg.lr / 5},
    "lion_lr10": lambda cfg: {"opt": "lion", "lr": cfg.lr / 10},
    # QK-norm bounds attention logits; the point of it is being able to raise the LR
    "qknorm": lambda _cfg: {"qk_norm": True},
    "qknorm_lr2": lambda cfg: {"qk_norm": True, "lr": cfg.lr * 2},
    "rmsnorm": lambda _cfg: {"norm": "rms"},
    "wd_higher": lambda _cfg: {"weight_decay": 0.3},
    # effective batch 252 sequences (21 x 12) by accumulation at the small rung
    # Muon wants a much larger step than AdamW: the orthogonalised update has unit scale
    # equal wall-clock arms: AdamW gets 1716 steps in the 597 s Muon takes for 1332
    # 16384 vocab covers 7.4% more text per token, so 1180 steps see the same 32.7 MB
    "vocab16k": lambda _cfg: {"vocab": 16384, "_steps": 1180},
    # the tied embedding is 66% of the shipped file, so its precision is the size lever
    "emb_int8": lambda _cfg: {"_qat": "emb_int8"},
    "emb_rank": lambda _cfg: {"_qat": "emb_rank"},
    # re-measured after the quantiser grid bug: these were run with a clipped grid before
    "q8": lambda _cfg: {"_qat": "q8"},
    "q4": lambda _cfg: {"_qat": "q4"},
    "ctx512": lambda _cfg: {"ctx": 512, "batch_size": 12, "seq_len": 512},
    "adamw_time": lambda _cfg: {"_steps": 1716},
    "muon_time": lambda _cfg: {"opt": "muon", "lr": 0.02, "_steps": 1332},
    # the same wall clock, two arithmetic changes: batched Newton-Schulz and the embedding on Adam
    "muon_fast": lambda _cfg: {"opt": "muon_batch_noemb", "lr": 0.02, "_steps": 1332},
    "muon": lambda _cfg: {"opt": "muon"},
    "muon_lr10": lambda cfg: {"opt": "muon", "lr": cfg.lr * 10},
    # effective batch 252 sequences by accumulation, with steps divided so tokens match the base arm
    "bigbatch": lambda _cfg: {"accum": 21, "_steps": 63},
    "bigbatch_lion": lambda _cfg: {"accum": 21, "_steps": 63, "opt": "lion"},
}


def resolve(arm, cfg):
    """Expand relative arms (they need the rung's own value) into absolute TrainCfg overrides."""
    if arm in RELATIVE:
        return RELATIVE[arm](cfg)
    return ARMS[arm]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", choices=sorted(RUNGS))
    ap.add_argument("--arms", nargs="+", default=["base", "lion"], choices=list(ARMS) + list(RELATIVE))
    ap.add_argument(
        "--steps", type=int, default=None, help="overrides an arm's own _steps, so --dry can shorten any arm"
    )
    ap.add_argument(
        "--allow-unequal-steps",
        action="store_true",
        help="permit arms that resolve to different step counts (only for a deliberate wall-clock match)",
    )
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rung = RUNGS[args.rung]
    # A run is only readable if every arm sees the same number of steps. It was silent until
    # 2026-11-28 13:25: `--arms base muon_time` ran base 700 steps (the default) and muon_time 1,332
    # (its own `_steps`), and the pair was written down as an equal-steps -0.50 nats when it was -0.19.
    if args.steps is None and not args.allow_unequal_steps:
        counts = {}
        for arm in args.arms:
            counts[arm] = dict(resolve(arm, rung.train)).get("_steps", 700)
        if len(set(counts.values())) > 1:
            raise SystemExit(
                "arms resolve to different step counts (%s): pass --steps to match them, or "
                "--allow-unequal-steps if the difference is the point of the run"
                % ", ".join("%s=%d" % kv for kv in counts.items())
            )

    print(
        "%s: %s steps, batch %d x %d, %d seeds, arms %s, train %s"
        % (
            args.rung,
            args.steps if args.steps else "own",
            rung.train.batch_size,
            rung.train.seq_len,
            args.seeds,
            " ".join(args.arms),
            args.train,
        ),
        flush=True,
    )
    ev = heldout_batches(args.val, 8, rung.train.batch_size, rung.train.seq_len)

    results = {a: [] for a in args.arms}
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        for arm in args.arms:
            t = time.perf_counter()
            over = dict(resolve(arm, rung.train))
            # accumulated arms must shrink their step count or they see accum-times more tokens
            own_steps = over.pop("_steps", 700)
            steps_arm = own_steps if args.steps is None else args.steps
            qat_arm = over.pop("_qat", "ternary+int8")
            ramp = over.pop("_ramp", None)
            r = qat_run_arm(rung, seed, steps_arm, qat_arm, args.train, ev, device, overrides=over, ramp=ramp)
            results[arm].append(r["val"])
            print(
                "  seed %d %-9s %s val %.4f  train_last %.4f  %5.0f tok/s  (%3.0fs)"
                % (seed, arm, over, r["val"], r["train_last"], r["tok_s"], time.perf_counter() - t),
                flush=True,
            )

    base = results[args.arms[0]]
    print("\nheld-out loss:", flush=True)
    for arm in args.arms:
        v = np.array(results[arm])
        line = "  %-9s mean %.4f  min %.4f  max %.4f" % (arm, v.mean(), v.min(), v.max())
        if arm != args.arms[0]:
            diffs, sd, se = paired(base, results[arm])
            line += "   paired vs %s: mean %+.4f sd %.4f se %.4f" % (args.arms[0], diffs.mean(), sd, se)
        print(line, flush=True)

    print(
        "\nHeld-out loss only. One corpus, one rung, one horizon: a win here is a candidate, not a verdict.\n"
        "Speed figures include the host-side quantiser and are not performance measurements.",
        flush=True,
    )


if __name__ == "__main__":
    main()
