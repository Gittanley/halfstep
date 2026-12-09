"""trainer/train.py -- the runnable entry point for a rung of the ladder.

    python -m trainer.train --rung micro --shards data/shards_probe --steps 120

This is the torch reference loop, so its numbers are ADVISORY: the host is shared and noisy,
and the integer path that this project is building is expected to be several times faster.
What it is good for is proving the pipeline end to end on real shards: batching across shard
boundaries, the loss curve, checkpoint/resume, and a measured tokens/s to compare against the
cost model.

Resume:
    python -m trainer.train --rung micro --shards ... --steps 120 --resume ck.pt
continues at the checkpointed step with the checkpointed data position and optimizer moments.
"""

import argparse
import dataclasses
import os
import subprocess
import sys
import time

import torch

from trainer import determinism, gpulock
from trainer.configs import get
from trainer.data import open_shards
from trainer.eval import eval_loss, heldout_batches
from trainer.gctrl import GCtrl, GOpenLoop, live_mass
from trainer.loop import StepMask, load_ckpt, make_optimizer, run, save_ckpt
from trainer.model import TinyLM, n_params
from trainer.qat import apply_qat
from trainer.sources import EpochShardSource, ShardSource, WorldSource


def _build_eval(args, rung, train_cfg=None):
    """Fixed held-out batches, or None when eval is off.

    Identical inputs for every arm and every checkpoint, so a difference between them is the model
    and not which batches the run happened to hit. The shape is the TRAINING shape, so an override of
    --batch/--seq cannot silently evaluate at the rung's default width.
    """
    if not (args.eval_shards and args.eval_every):
        return None
    cfg = train_cfg or rung.train
    return heldout_batches(args.eval_shards, args.eval_batches, cfg.batch_size, cfg.seq_len)


def _make_on_step(args, model, opt, ev, dev, train_cfg, source, ctrl=None):
    """Per-step logging plus periodic held-out eval and checkpointing.

    Extracted from main() to keep it readable. `source` is the ShardSource, which advances in place
    during the run, so a checkpoint written mid-run records the position the run has reached.
    """

    def on_step(r):
        print("step %5d  loss %7.4f  lr %.2e" % (r["step"], r["loss"], r["lr"]))
        if ctrl is not None:
            # on_step fires at the log interval and p drifts by ~4e-5 over 100 steps, so the
            # controller's 25-step cadence buys nothing here; it moves at the log interval instead
            a, p, g = ctrl.update(model, r["step"])
            print("           gctrl a=%.4f p=%.4f G=%.2f" % (a, p, g))
        # on_step fires at the log interval, so trigger on the step number itself: evaluating at
        # (step + 1) meant a 20-step log interval with eval_every 20 could never fire at all.
        if ev is not None and r["step"] % args.eval_every == 0:
            print("           val %7.4f  (held-out, %d batches)" % (eval_loss(model, ev, dev), len(ev)))
        if args.save_every and args.save and r["step"] % args.save_every == 0:
            path = "%s-%06d.pt" % (args.save, r["step"])
            save_ckpt(path, model, opt, r["step"], train_cfg, source=source)
            print("           checkpoint %s" % path)

    return on_step


def _add_model_flags(ap):
    """Flags that change the model or its numerics, kept out of main() to stay readable."""
    ap.add_argument(
        "--experts", type=int, default=0, help="0 = dense MLP; N replaces the FFN with N full-width routed experts"
    )
    ap.add_argument("--top-k", type=int, default=2, help="experts per token when --experts > 1")
    ap.add_argument("--layers", type=int, default=0, help="unique blocks (0 = rung default)")
    ap.add_argument("--depth", type=int, default=0, help="layers applied in the body: depth > layers shares weights")
    ap.add_argument(
        "--int", action="store_true", help="integer dp4a forward, backward and tied head (1.37x measured, batch 8)"
    )
    ap.add_argument(
        "--no-int-dw", action="store_true", help="keep the int8 weight-gradient path off (it scales dY per tensor)"
    )
    ap.add_argument(
        "--no-fused-rule", action="store_true", help="keep rule_* updates on the torch path (debug the fused kernel)"
    )
    ap.add_argument(
        "--act-ckpt", action="store_true", help="gradient checkpointing: recompute activations, frees ~54%% VRAM"
    )
    ap.add_argument("--swiglu", action="store_true", help="gate*up FFN at 2/3 width; parameter count stays level")
    ap.add_argument(
        "--pos-enc",
        default="alibi",
        choices=("table", "rope", "alibi", "lslope"),
        help="position encoding: ALiBi bias (default; 1.39 nats ahead of the table at equal steps), "
        "learned table, rotary, or the LEARNED slopes (lslope)",
    )
    ap.add_argument(
        "--share-attn", action="store_true", help="one qkv+proj for all depths; measured null at -24.8%% block params"
    )
    ap.add_argument(
        "--share-mlp",
        action="store_true",
        help="one FFN for all depths; measured +0.37 nats, so this is the control arm",
    )
    ap.add_argument(
        "--rot", action="store_true", help="Hadamard rotation of the residual stream; forces norm=rms, which it needs"
    )
    ap.add_argument(
        "--n-kv", type=int, default=0, help="KV heads (0 = one per query head); 2 is measured free at -12.5%% params"
    )
    ap.add_argument(
        "--amp",
        default="none",
        choices=["none", "fp16"],
        help="fp16 autocast on the matmuls; fp16 only (Turing has no bf16)",
    )
    ap.add_argument(
        "--qat-emb4",
        action="store_true",
        help="also train the tied embedding through the 4-bit absmax grid it ships in (T10.1)",
    )
    ap.add_argument(
        "--opt",
        default="",
        type=_opt_name,
        help="optimizer: adamw | adamw_fused | lion | sgd | opt8 | rule_<name> (trainer/steopt.py)",
    )
    ap.add_argument(
        "--boundary",
        nargs=2,
        type=float,
        metavar=("A", "S"),
        help="ternary boundary surrogate: amplitude and width (trainer/qat.py); needs --qat, ternary only",
    )
    ap.add_argument("--thresh", type=float, default=0.5, help="ternary dead zone in units of gamma")
    ap.add_argument(
        "--dampen",
        type=float,
        default=0.0,
        help="oscillation dampening (Nagel 2022): backward adds dampen * (w - Q(w))/gamma to pull each "
        "master weight toward its own grid point; needs --qat and --boundary, 0 = off",
    )
    ap.add_argument(
        "--step-mask",
        type=float,
        nargs=2,
        metavar=("A", "S"),
        default=None,
        help="apply the boundary bump to the OPTIMISER STEP instead of the gradient (trainer/loop.py::"
        "StepMask): the composition of Muon with the boundary lever that law 1.39 says the gradient mask "
        "cannot reach; needs --qat",
    )
    ap.add_argument(
        "--step-mask-suppress",
        type=float,
        metavar="A",
        default=0.0,
        help="suppressor-only step mask (trainer/loop.py::StepMask shape='supp'): k = 1 - A away from the "
        "ternary threshold and k = 1 at it, i.e. the 93%% of the shipped shape that carries the gain, with "
        "no amplifier, so the threshold weights are never pushed (law 1.34's rotation is what makes the "
        "full shape anti-compose with Muon). Needs --qat; 0 = off",
    )
    ap.add_argument(
        "--step-mask-suppress-width",
        type=float,
        default=None,
        help="width S of the suppressor mask (default 0.05); needs --step-mask-suppress, since the "
        "suppressor has no A S pair of its own to carry the width",
    )
    ap.add_argument(
        "--g-open",
        type=float,
        default=0.0,
        help="same hold on G as --g-ctrl, but `a(t)` comes from the measured p(t) law "
        "(trainer/gctrl.py::GOpenLoop) instead of a live read of the weights: no per-update cost; "
        "needs --qat, 0 = off",
    )
    ap.add_argument(
        "--g-ctrl",
        type=float,
        default=0.0,
        help="hold the row-mean gradient amplification G at this value by re-solving the boundary "
        "amplitude as the bump mass drifts (trainer/gctrl.py); needs --qat, 0 = off",
    )
    ap.add_argument(
        "--g-ctrl-off",
        type=float,
        default=0.0,
        help="stop the --g-ctrl bump once the live bump mass falls to this multiple of its own equilibrium "
        "(0.0483*G^-0.87). Past that point the held amplification only flips codes (docs/MATH.md 1.52); "
        "needs --g-ctrl, 0 = never stop",
    )


_GEOMETRY = (
    # fields that change what the WEIGHTS mean; a warm start onto a different geometry is a silent
    # broken forward (the 2026-12-09 --pos-enc incident). ctx and training-only fields stay free.
    "vocab",
    "d",
    "layers",
    "heads",
    "ffn",
    "tied",
    "share_attn",
    "share_mlp",
    "n_kv",
    "n_experts",
    "swiglu",
    "norm",
    "norm_eps",
    "pos_enc",
    "rope_theta",
    "rot",
)


def _fmt_cfg(fields, cfg) -> str:
    """Render the given ModelCfg fields from a cfg object or its asdict."""
    vals = [cfg[f] if isinstance(cfg, dict) else getattr(cfg, f) for f in fields]
    return " ".join("%s=%r" % (f, v) for f, v in zip(fields, vals, strict=True))


def _check_warm_geometry(args, cfg) -> None:
    """Refuse a warm start whose checkpoint geometry disagrees with the flags.

    2026-12-09: the --pos-enc default (alibi) silently rebuilt a rope-trained warm start as an
    alibi model; both Kaggle arms then trained on a broken forward and a GPU-hour was wasted.
    The checkpoint's cfg is the truth about the weights, so a mismatch is a refused run, not a
    warning.
    """
    if not args.warm_start:
        return
    blob_cfg = torch.load(args.warm_start, map_location="cpu", weights_only=True)["cfg"]
    bad = {f: (blob_cfg[f], getattr(cfg, f)) for f in _GEOMETRY if f in blob_cfg and blob_cfg[f] != getattr(cfg, f)}
    if bad:
        raise SystemExit(
            "warm start %s was trained with %s; the flags would build %s. Pass the matching flags "
            "or drop the ones that disagree." % (args.warm_start, _fmt_cfg(bad, blob_cfg), _fmt_cfg(bad, cfg))
        )


def _build_model(args, rung, dev):
    """Rung config, with the FFN optionally replaced by routed experts."""
    cfg = rung.model
    if args.experts:
        cfg = dataclasses.replace(cfg, n_experts=args.experts, top_k=args.top_k)
    if args.layers or args.depth:
        # --depth alone changes the repeat of the block stack, so it may not be silently ignored.
        cfg = dataclasses.replace(cfg, layers=args.layers or cfg.layers, depth=args.depth or args.layers or cfg.layers)
    if args.int:
        cfg = dataclasses.replace(cfg, int_gemm=True, int_dw=not args.no_int_dw, int_head=True)
    if args.act_ckpt:
        cfg = dataclasses.replace(cfg, checkpoint=True)
    if args.swiglu or args.ffn or args.lowrank or args.lowrank_attn:
        cfg = dataclasses.replace(
            cfg,
            swiglu=args.swiglu,
            ffn=args.ffn or cfg.ffn,
            lowrank=args.lowrank or cfg.lowrank,
            lowrank_attn=args.lowrank_attn or cfg.lowrank_attn,
        )
    if args.pos_enc != "table" or args.ctx or args.vocab or args.ce_stride > 1:
        cfg = dataclasses.replace(
            cfg,
            pos_enc=args.pos_enc,
            ctx=args.ctx or cfg.ctx,
            vocab=args.vocab or cfg.vocab,
            ce_stride=args.ce_stride,
        )
    if args.share_attn or args.share_mlp:
        cfg = dataclasses.replace(cfg, share_attn=args.share_attn, share_mlp=args.share_mlp)
    if args.rot:
        cfg = dataclasses.replace(cfg, rot=True, norm="rms")
    if args.n_kv:
        cfg = dataclasses.replace(cfg, n_kv=args.n_kv)
    if args.init_std:
        cfg = dataclasses.replace(cfg, init_std=args.init_std)
    if args.subln:
        cfg = dataclasses.replace(cfg, subln=True)
    _check_warm_geometry(args, cfg)
    model = TinyLM(cfg).to(dev)
    if cfg.rot:
        from trainer.rotate import rotate_model  # noqa: PLC0415  (only when asked for)

        rotate_model(model)
    return model


def _report(hist, dt, rung, dev, world=1, cfg=None):
    """Throughput, peak memory and the loss span, printed once per run."""
    done = len(hist)
    cfg = cfg or rung.train
    toks = cfg.batch_size * cfg.seq_len * done * world
    print("%d steps in %.1f s -> %.0f tok/s (advisory: torch reference loop)" % (done, dt, toks / dt))
    if dev.type == "cuda":
        print("peak VRAM %.0f MiB" % (torch.cuda.max_memory_allocated() / (1 << 20)))
    if hist:
        print("loss %.4f -> %.4f" % (hist[0]["loss"], hist[-1]["loss"]))


def _train_cfg(rung, args, dev):
    """Rung config plus the command line's overrides. The LR schedule is defined against --steps, so
    the horizon has to travel with it."""
    over = {"total_steps": args.steps, "device": str(dev), "amp": args.amp, "int_gemm": bool(args.int)}
    if args.batch:
        over["batch_size"] = args.batch
    if args.seq:
        over["seq_len"] = args.seq
    if args.opt:
        over["opt"] = args.opt
    if args.ns_steps is not None:  # `--ns-steps 0` is a real arm: zero orthogonalisation steps
        over["ns_steps"] = args.ns_steps
    if args.lr is not None:
        over["lr"] = args.lr
    if args.min_lr_frac is not None:
        over["min_lr_frac"] = args.min_lr_frac
    return rung.train.__class__(**{**rung.train.__dict__, **over})


def _compile(model, on):
    """Compile the training path only: checkpoints, parameter counting and evaluation stay on the eager
    module, so a compiled run saves exactly the state_dict an uncompiled one would."""
    return torch.compile(model, mode="reduce-overhead") if on else model


def _opt_name(name):
    """Argparse type: the classifiers are fixed but `rule_*` names come from trainer/steopt.py."""
    if name in ("", "adamw", "adamw_fused", "lion", "sgd", "opt8") or name.startswith(("rule_", "muon")):
        return name
    raise argparse.ArgumentTypeError("unknown optimizer %r" % (name,))


def _parser():
    """Every flag in one place; main() stays under the linter's statement limit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", help="micro | small | reference")
    ap.add_argument("--shards", required=True, help="directory written by trainer.data.write_shards")
    ap.add_argument(
        "--epoch-order",
        action="store_true",
        help="sample every window exactly once per epoch instead of i.i.d. crops; needed to compare "
        "epoch 1 with epoch 2 at matched tokens",
    )
    ap.add_argument(
        "--steps", type=int, default=100, help="absolute schedule horizon; the LR curve is defined against it"
    )
    ap.add_argument(
        "--until", type=int, default=None, help="stop at this absolute step (default: the horizon); used to split a run"
    )
    ap.add_argument(
        "--ns-steps",
        type=int,
        default=None,
        help="Newton-Schulz iterations per Muon update (default 5): each one costs NS_macs of the step "
        "(law 1.30), so this trades wall clock for orthogonality -- price it with law 1.29",
    )
    ap.add_argument(
        "--init-std",
        type=float,
        default=None,
        help="override the 0.02 weight init std; muP's 1/sqrt(d_in) is 0.0442 at d 512 and 0.0313 at d 1024 context",
    )
    ap.add_argument(
        "--step-mask-g",
        type=float,
        default=None,
        help="closed-loop step mask: re-solve its amplitude every step for this bump-mass target G "
        "(MATH 1.40c) instead of pinning a, so the mask cannot keep pumping as the mass collapses",
    )
    ap.add_argument(
        "--step-mask-anneal",
        type=float,
        default=0.0,
        help="fade the step mask's amplitude linearly to zero over this many steps (needs --step-mask)",
    )
    ap.add_argument(
        "--step-mask-follow",
        type=float,
        default=0.0,
        metavar="A",
        help="amplitude follows the LR: a(t) = A * lr(t)/lr_peak. The mask cannot move a weight its step does "
        "not reach (reach = lr/gamma, MATH 1.44), so this is the parameter-free schedule; needs --step-mask.",
    )
    ap.add_argument(
        "--lr",
        type=float,
        default=None,
        help="peak learning rate, overriding the rung config (the cosine schedule and the optimiser both "
        "read cfg.lr, so this moves the whole ladder together); 0 or less is refused",
    )
    ap.add_argument(
        "--min-lr-frac",
        type=float,
        default=None,
        help="floor of the cosine schedule as a fraction of --lr (1.0 = constant LR). The step mask's reach is "
        "lr/gamma (MATH 1.44), so holding the LR is how the reach law is tested against the horizon.",
    )
    ap.add_argument(
        "--step-mask-reach-cap",
        type=float,
        default=9.0,
        help="caps what --step-mask-reach may raise the amplitude to (9.0 = uncapped, 0.98 = never amplify "
        "past the pinned amplitude and give up reach instead)",
    )
    ap.add_argument(
        "--step-mask-reach",
        type=float,
        default=0.0,
        help="hold the mask's reach eps_r*(1+a) constant instead of its amplitude (bench/stepmask_sim.py: "
        "eps_r = lr/gamma falls 10x over a 3000-step cosine, so a pinned a loses that much reach)",
    )
    ap.add_argument(
        "--subln",
        action="store_true",
        help="extra RMSNorm before `proj` and before `w2` (SubLN); changes the parameter set, so fresh runs only",
    )
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume", default=None)
    ap.add_argument(
        "--warm-start",
        default=None,
        help="load WEIGHTS from this checkpoint but start a fresh schedule at step 0 (resume keeps the step count)",
    )
    ap.add_argument(
        "--fresh-opt",
        action="store_true",
        help="load --resume weights but discard its optimizer moments (they can be denormal after DDP)",
    )
    ap.add_argument("--save", default=None)
    ap.add_argument("--device", default=None, help="default: cuda when available")
    ap.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="allow non-reproducible reductions (faster, and measurably noisy)",
    )
    ap.add_argument(
        "--qat",
        default="none",
        choices=["none", "weights", "acts"],
        help="ternary weights ('weights') plus int8 activations ('acts'), STE",
    )
    ap.add_argument("--eval-shards", default=None, help="held-out shard dir for periodic evaluation")
    ap.add_argument("--eval-every", type=int, default=0, help="evaluate every N steps (0 = never)")
    ap.add_argument("--save-every", type=int, default=0, help="write a checkpoint every N steps (0 = only at the end)")
    ap.add_argument("--batch", type=int, default=0, help="batch size PER GPU/process (0 = rung default)")
    ap.add_argument(
        "--seq",
        type=int,
        default=0,
        help="tokens per sample (0 = rung default); stops at the rung's context, so the pos table still covers it",
    )
    ap.add_argument(
        "--ctx",
        type=int,
        default=0,
        help="position-table length (0 = rung default); the context sweep needs it because --seq above "
        "the rung's ctx is refused",
    )
    ap.add_argument(
        "--vocab",
        type=int,
        default=0,
        help="tokenizer vocabulary size (0 = rung default); the embedding and tied head grow with it, so a "
        "32k tokenizer needs this or the ids overflow the table",
    )
    ap.add_argument(
        "--ffn",
        type=int,
        default=0,
        help="FFN width (0 = rung default); the FFN is 67%% of a block's MACs at `small`, so this is the "
        "lever that actually deletes work, and the held-out loss it costs is the number to read",
    )
    ap.add_argument(
        "--lowrank",
        type=int,
        default=0,
        help="FFN as two rank-r factors each way (0 = dense); r = ffn/2 matches a dense half-width FFN "
        "in MACs and parameters while keeping the activation at full width, which is the comparison",
    )
    ap.add_argument(
        "--lowrank-attn",
        type=int,
        default=0,
        help="attention qkv and proj as two rank-r factors (0 = dense); r = 2d/3 matches the "
        "dense block in MACs and parameters, the comparison the FFN lowrank arm already ran",
    )
    ap.add_argument(
        "--ce-stride",
        type=int,
        default=1,
        help="train on every k-th position only (1 = all); the head is 23%% of the forward MACs at `small`, "
        "so k=2 deletes 11%% of the step's arithmetic, measured 1.081x, at a quality cost that has to be "
        "measured on held-out loss",
    )
    ap.add_argument("--gpus", type=int, default=1, help="processes to launch under torchrun; >1 is data parallel")
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the training step: measured 1.155x here (needs triton on Windows)",
    )
    _add_model_flags(ap)
    ap.set_defaults(deterministic=True)
    return ap


_RDZV_PORT = "29601"


def _ddp_worker(rank, world, argv):
    """One Windows worker: mp.spawn cannot pass the process group, only the environment."""
    os.environ.update(
        RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank), MASTER_ADDR="127.0.0.1", MASTER_PORT=_RDZV_PORT
    )
    main(argv)


def _ddp_cmd(gpus, argv):
    """Child command line for torchrun. argv is the caller's list, not sys.argv: a Kaggle kernel calls
    main(argv) directly, so sys.argv there holds the kernel's own options and no --shards."""
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        str(gpus),
        "-m",
        "trainer.train",
        *argv,
    ]


def _init_dist(gpus, cuda, argv=None):
    """(rank, world, local) and the process group. --gpus N relaunches the whole command under
    torchrun, so nothing else in this file has to know a second GPU exists."""
    argv = sys.argv[1:] if argv is None else list(argv)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if gpus > 1 and world == 1:
        if sys.platform == "win32":
            # Windows torch ships without libuv, so torchrun's c10d rendezvous refuses to start
            # there ("use_libuv was requested but PyTorch was built without libuv support")
            torch.multiprocessing.spawn(_ddp_worker, args=(gpus, argv), nprocs=gpus)
            raise SystemExit(0)
        cmd = _ddp_cmd(gpus, argv)
        print("launching %d workers: %s" % (gpus, " ".join(cmd)), flush=True)
        raise SystemExit(subprocess.call(cmd))
    if world > 1:
        if cuda:
            if local >= torch.cuda.device_count():
                raise SystemExit(
                    "--gpus %d asked for device %d but only %d are visible" % (gpus, local, torch.cuda.device_count())
                )
            torch.cuda.set_device(local)
        torch.distributed.init_process_group("nccl" if cuda else "gloo")
    return rank, world, local


def _device(args, world, local):
    if args.device:
        return torch.device(args.device)
    if torch.cuda.is_available():
        return torch.device("cuda:%d" % local if world > 1 else "cuda")
    return torch.device("cpu")


def _refuse_silent_flags(args, start, rung=None):  # noqa: PLR0912, PLR0915
    """Flags whose effect is invisible unless another flag is set: refuse them instead of running the wrong arm."""
    ctx_limit = args.ctx or (rung.model.ctx if rung is not None else 0)
    if args.seq and ctx_limit and args.seq > ctx_limit:
        raise SystemExit(
            f"--seq {args.seq} is longer than the context {ctx_limit}: the position table ends "
            f"there and the run would train on positions it never learned"
        )
    if args.boundary and args.qat == "none":
        raise SystemExit(
            "--boundary only acts under --qat: without it the run trains EXACTLY like the plain arm "
            "(this is how queue id 18 became a duplicate of id 16). Add --qat token."
        )
    if args.dampen and not args.boundary:
        raise SystemExit(
            "--dampen is a term inside the boundary surrogate (trainer/qat.py::ternary_boundary), which "
            "only exists when --boundary is given: without it the run is bit-identical to the plain arm. "
            "Pass --boundary A S."
        )
    if args.ns_steps is not None and not args.opt.startswith("muon"):
        raise SystemExit(
            "--ns-steps only moves the Newton-Schulz iteration count inside Muon (trainer/loop.py::Muon): "
            "every other optimizer never calls it, so the run is bit-identical to the same arm without the "
            "flag. Pass --opt muon, muon_batch or muon_batch_noemb."
        )
    if args.ffn and args.ffn % 2:
        raise SystemExit("--ffn must be even: the wasm/SIMD kernels pack two lanes per vector")
    if args.ce_stride < 1:
        raise SystemExit("--ce-stride must be >= 1 (1 = every position, the default)")
    if args.ce_stride > 1 and getattr(args, "int_gemm", False):
        raise SystemExit("--ce-stride with --int-gemm is not wired: the integer head packs a fixed [B,T] tile")
    if args.step_mask_reach_cap != 9.0 and not args.step_mask_reach:
        raise SystemExit(
            "--step-mask-reach-cap bounds --step-mask-reach, which is not given: the cap would change nothing."
        )
    if args.step_mask_reach and not (args.step_mask or args.step_mask_g):
        raise SystemExit(
            "--step-mask-reach sets the step mask's amplitude from the current lr and gamma, which only "
            "exists when --step-mask or --step-mask-g is given: without either the run is bit-identical to "
            "the plain arm."
        )
    if args.step_mask_follow and not (args.step_mask or args.step_mask_g):
        raise SystemExit(
            "--step-mask-follow scales the step mask's amplitude, which only exists when --step-mask or "
            "--step-mask-g is given: without either the run is bit-identical to the plain arm."
        )
    if args.step_mask_anneal and not (args.step_mask or args.step_mask_g):
        raise SystemExit(
            "--step-mask-anneal scales the step mask's amplitude, which only exists when --step-mask or "
            "--step-mask-g is given: without either the run is bit-identical to the plain arm."
        )
    if args.step_mask_g and args.step_mask:
        raise SystemExit(
            "--step-mask-g solves the mask's amplitude from the live bump mass, so a pinned a is ignored: "
            "pass one of --step-mask A S or --step-mask-g G."
        )
    if args.step_mask_suppress and (args.step_mask or args.step_mask_g):
        raise SystemExit(
            "--step-mask-suppress IS a step mask, in suppressor-only form (shape='supp'); passing it with "
            "--step-mask A S or --step-mask-g G would build two masks and the second would overwrite the "
            "first. Pass --step-mask-suppress A alone."
        )
    if args.step_mask_suppress < 0.0 or args.step_mask_suppress >= 1.0:
        raise SystemExit(
            "--step-mask-suppress A keeps k = 1 - A away from the threshold, so A must sit in [0, 1): "
            "A = 1 would zero the step of every settled weight and stop the run."
        )
    if args.step_mask_suppress_width is not None and not args.step_mask_suppress:
        raise SystemExit(
            "--step-mask-suppress-width only sets the width of the suppressor mask: pass "
            "--step-mask-suppress A as well, otherwise the run is identical to the plain arm."
        )
    if args.lr is not None and args.lr <= 0.0:
        raise SystemExit("--lr must be positive: a zero or negative peak LR trains nothing")
    # Numeric flags that a negative or out-of-range value turns into a silent no-op or an unbounded
    # write loop: refuse them at the boundary, where the message can name the flag.
    if args.batch < 0:
        raise SystemExit("--batch %d: use 0 for the rung default, a positive batch otherwise" % args.batch)
    if args.seq < 0:
        raise SystemExit("--seq %d: use 0 for the rung default, a positive length otherwise" % args.seq)
    if args.eval_every < 0:
        raise SystemExit(
            "--eval-every %d: a negative interval makes `step %% N == 0` true at every log step, so the "
            "run would evaluate on every logged step. Use 0 for never." % args.eval_every
        )
    if args.save_every < 0:
        raise SystemExit(
            "--save-every %d: a negative interval makes `step %% N == 0` true at every log step, so the "
            "run would write a checkpoint (and fill the disk) on every logged step. Use 0 for end-only."
            % args.save_every
        )
    if not 0.0 <= args.thresh <= 1.0:
        raise SystemExit(
            "--thresh %g is a dead zone in units of gamma and must sit in [0, 1]: below 0 nothing is ever "
            "zeroed (the arm is silently --thresh 0) and above 1 every weight is zeroed (the model output "
            "is constant)." % args.thresh
        )
    if args.step_mask_suppress and args.qat == "none":
        raise SystemExit(
            "--step-mask-suppress acts on the QAT-wrapped weights; without --qat nothing is wrapped, so the "
            "run is bit-identical to the plain arm. Add --qat acts."
        )
    if args.step_mask_suppress and args.boundary:
        raise SystemExit(
            "--step-mask-suppress is the boundary lever applied to the step; --boundary would apply it "
            "again to the gradient (law 1.39's anti-composition). Pass one."
        )
    if (args.step_mask or args.step_mask_g) and args.qat == "none":
        raise SystemExit(
            "--step-mask acts on the QAT-wrapped weights; without --qat nothing is wrapped, so the run is "
            "bit-identical to the plain arm. Add --qat acts."
        )
    if (args.step_mask or args.step_mask_g) and args.boundary:
        raise SystemExit(
            "--step-mask IS the boundary lever, applied to the step. Passing --boundary as well applies it "
            "twice (once to the gradient, once to the step), which is the anti-composition law 1.39 warns "
            "about. Pass one."
        )
    if args.g_open and args.g_ctrl:
        raise SystemExit(
            "--g-open and --g-ctrl both write the boundary amplitude; pass one. The open loop exists "
            "because it drops --g-ctrl's live mass read, so combining them keeps the cost and loses the "
            "measurement."
        )
    if args.g_open and args.qat == "none":
        raise SystemExit(
            "--g-open moves the boundary amplitude, which only exists under --qat: without it the run is "
            "bit-identical to the plain arm. Add --qat acts."
        )
    if args.g_ctrl_off and not args.g_ctrl:
        raise SystemExit(
            "--g-ctrl-off stops the --g-ctrl bump at its own equilibrium mass; without --g-ctrl there is no "
            "bump to stop and the run would be bit-identical to the plain arm."
        )
    if args.g_ctrl and args.qat == "none":
        raise SystemExit(
            "--g-ctrl moves the boundary amplitude, which only exists under --qat: without it the run is "
            "bit-identical to the plain arm. Add --qat acts."
        )
    if args.int and (args.qat != "none" or args.boundary or args.g_ctrl):
        raise SystemExit(
            "the --int dp4a kernels quantise weights themselves and never call the QAT wrapper "
            "(trainer/model.py:146 int_linear), so --qat/--boundary change nothing on that path and the arm "
            "is bit-identical to the plain one (queue id 20 == id 16). Drop --int or drop the quantisation flags."
        )
    if args.resume and args.warm_start:
        raise SystemExit("--resume and --warm-start are different things: pick one")
    if start is not None:
        until = args.steps if args.until is None else args.until
        if until <= start:
            raise SystemExit(
                "nothing to do: --until/--steps is %d but the checkpoint is already at step %d. "
                "Pass --until %d or more for a continuation, or --warm-start for a fresh schedule."
                % (until, start, start + 1)
            )


def main(argv=None):  # noqa: PLR0915, PLR0912 -- the extra statements are the flags that refuse to run wrong arms
    args = _parser().parse_args(argv)
    _refuse_silent_flags(args, None)

    if args.deterministic:
        determinism.enable()

    cuda = args.device is None and torch.cuda.is_available()
    if cuda and os.environ.get("WORLD_SIZE", "1") == "1":
        # one GPU job per machine; worker processes inherit the parent's lock by staying alive under it
        gpulock.hold()
    rank, world, local = _init_dist(args.gpus, cuda, argv)
    rung = get(args.rung)
    dev = _device(args, world, local)

    torch.manual_seed(0)
    model = _build_model(args, rung, dev)
    if args.qat != "none":
        # a controller needs a boundary to move: start it from the neutral amplitude when none is given
        bnd = tuple(args.boundary) if args.boundary else ((0.5, 0.05) if (args.g_ctrl or args.g_open) else None)
        n = apply_qat(
            model,
            None if args.qat == "weights" else "token",
            embed=args.qat_emb4,
            emb_bits=4 if args.qat_emb4 else None,
            boundary=bnd,
            thresh=args.thresh,
            dampen=args.dampen,
        )
        extra = ", boundary a=%g s=%g" % bnd if bnd else ""
        if args.dampen:
            extra += ", dampen %g" % args.dampen
        print("qat: %s (%d modules)%s%s" % (args.qat, n, ", embedding at 4 bits" if args.qat_emb4 else "", extra))
    shards = open_shards(args.shards)
    source = (EpochShardSource if args.epoch_order else ShardSource)(shards, seed=rung.train.seed)
    if world > 1:
        source = WorldSource(source, rank, world, dev)
    train_cfg = _train_cfg(rung, args, dev)
    opt = make_optimizer(model, train_cfg)
    if args.step_mask or args.step_mask_g or args.step_mask_suppress:
        a, s = args.step_mask if args.step_mask else (0.0, 0.05)
        opt = StepMask(
            opt,
            model,
            a=a if not args.step_mask_suppress else args.step_mask_suppress,
            s=s if args.step_mask_suppress_width is None else args.step_mask_suppress_width,
            target_g=args.step_mask_g,
            anneal=args.step_mask_anneal,
            reach=args.step_mask_reach,
            reach_cap=args.step_mask_reach_cap,
            follow=args.step_mask_follow,
            cfg=train_cfg,
            shape="supp" if args.step_mask_suppress else "full",
        )
    if args.no_fused_rule and getattr(opt, "mode", None) is not None:
        opt.mode = None
    ev = _build_eval(args, rung, train_cfg)

    start = 0
    if args.resume:
        start, _ = load_ckpt(args.resume, model, None if args.fresh_opt else opt, source=source)
        print("resumed at step %d" % start)
    if args.warm_start:
        load_ckpt(args.warm_start, model, None, source=source)
        print("warm start from %s: weights only, schedule at step 0" % args.warm_start)

    if rank == 0:
        print(
            "rung %s: %d params, %d shard tokens, device %s, world %d | trust: %s"
            % (rung.name, n_params(model), shards.total_tokens, dev, world, rung.trust)
        )

    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _refuse_silent_flags(args, start, rung)
    until = args.steps if args.until is None else args.until
    ctrl = None
    if args.g_ctrl:
        ctrl = GCtrl(
            s=args.boundary[1] if args.boundary else 0.05,
            target=args.g_ctrl,
            off=args.g_ctrl_off,
        )
    elif args.g_open:
        s_w = args.boundary[1] if args.boundary else 0.05
        ctrl = GOpenLoop(target=args.g_open, s=s_w).start(live_mass(model, s=s_w))
    on_step = _make_on_step(args, model, opt, ev, dev, train_cfg, source, ctrl=ctrl) if rank == 0 else None

    train_model = _compile(model, args.compile)
    if world > 1:
        train_model = torch.nn.parallel.DistributedDataParallel(
            train_model, device_ids=[local] if dev.type == "cuda" else None
        )
    hist, opt, source = run(
        train_model,
        shards,
        train_cfg,
        log_every=args.log_every,
        steps=until - start,
        on_step=on_step,
        source=source,
        start_step=start,
        opt=opt,
    )
    dt = time.perf_counter() - t0

    if rank == 0:
        _report(hist, dt, rung, dev, world, cfg=train_cfg)
        if ev is not None:
            # Only log steps evaluate, and the last step is a log step only when log_every divides the
            # horizon -- an arm queried with --eval-every = its own length therefore finished with no
            # held-out number at all. Always evaluate once at the end: it is the number quoted.
            print("           final val %7.4f  (held-out, %d batches)" % (eval_loss(model, ev, dev), len(ev)))
    done = len(hist)

    if args.save and rank == 0:
        save_ckpt(args.save, model, opt, start + done, train_cfg, source=source)
        print("saved %s" % args.save)
    return hist


if __name__ == "__main__":
    main()
