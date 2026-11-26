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
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import load_ckpt, make_optimizer, run, save_ckpt
from trainer.model import TinyLM, n_params
from trainer.qat import apply_qat
from trainer.sources import ShardSource, WorldSource


def _build_eval(args, rung):
    """Fixed held-out batches, or None when eval is off.

    Identical inputs for every arm and every checkpoint, so a difference between them is the model
    and not which batches the run happened to hit.
    """
    if not (args.eval_shards and args.eval_every):
        return None
    return heldout_batches(args.eval_shards, args.eval_batches, rung.train.batch_size, rung.train.seq_len)


def _make_on_step(args, model, opt, ev, dev, train_cfg, source):
    """Per-step logging plus periodic held-out eval and checkpointing.

    Extracted from main() to keep it readable. `source` is the ShardSource, which advances in place
    during the run, so a checkpoint written mid-run records the position the run has reached.
    """

    def on_step(r):
        print("step %5d  loss %7.4f  lr %.2e" % (r["step"], r["loss"], r["lr"]))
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


def _build_model(args, rung, dev):
    """Rung config, with the FFN optionally replaced by routed experts."""
    cfg = rung.model
    if args.experts:
        cfg = dataclasses.replace(cfg, n_experts=args.experts, top_k=args.top_k)
    if args.layers:
        cfg = dataclasses.replace(cfg, layers=args.layers, depth=args.depth or args.layers)
    if args.int:
        cfg = dataclasses.replace(cfg, int_gemm=True, int_dw=not args.no_int_dw, int_head=True)
    if args.act_ckpt:
        cfg = dataclasses.replace(cfg, checkpoint=True)
    if args.swiglu:
        cfg = dataclasses.replace(cfg, swiglu=True)
    if args.share_attn or args.share_mlp:
        cfg = dataclasses.replace(cfg, share_attn=args.share_attn, share_mlp=args.share_mlp)
    if args.rot:
        cfg = dataclasses.replace(cfg, rot=True, norm="rms")
    if args.n_kv:
        cfg = dataclasses.replace(cfg, n_kv=args.n_kv)
    model = TinyLM(cfg).to(dev)
    if cfg.rot:
        from trainer.rotate import rotate_model  # noqa: PLC0415  (only when asked for)

        rotate_model(model)
    return model


def _report(hist, dt, rung, dev, world=1):
    """Throughput, peak memory and the loss span, printed once per run."""
    done = len(hist)
    toks = rung.train.batch_size * rung.train.seq_len * done * world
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
    if args.opt:
        over["opt"] = args.opt
    return rung.train.__class__(**{**rung.train.__dict__, **over})


def _compile(model, on):
    """Compile the training path only: checkpoints, parameter counting and evaluation stay on the eager
    module, so a compiled run saves exactly the state_dict an uncompiled one would."""
    return torch.compile(model, mode="reduce-overhead") if on else model


def _opt_name(name):
    """Argparse type: the classifiers are fixed but `rule_*` names come from trainer/steopt.py."""
    if name in ("", "adamw", "adamw_fused", "lion", "sgd", "opt8") or name.startswith("rule_"):
        return name
    raise argparse.ArgumentTypeError("unknown optimizer %r" % (name,))


def _parser():
    """Every flag in one place; main() stays under the linter's statement limit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", help="micro | small | reference")
    ap.add_argument("--shards", required=True, help="directory written by trainer.data.write_shards")
    ap.add_argument(
        "--steps", type=int, default=100, help="absolute schedule horizon; the LR curve is defined against it"
    )
    ap.add_argument(
        "--until", type=int, default=None, help="stop at this absolute step (default: the horizon); used to split a run"
    )
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume", default=None)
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


def main(argv=None):
    args = _parser().parse_args(argv)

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
        n = apply_qat(
            model,
            None if args.qat == "weights" else "token",
            embed=args.qat_emb4,
            emb_bits=4 if args.qat_emb4 else None,
            boundary=tuple(args.boundary) if args.boundary else None,
            thresh=args.thresh,
        )
        extra = ", boundary a=%g s=%g" % tuple(args.boundary) if args.boundary else ""
        print("qat: %s (%d modules)%s%s" % (args.qat, n, ", embedding at 4 bits" if args.qat_emb4 else "", extra))
    shards = Shards(args.shards)
    source = ShardSource(shards, seed=rung.train.seed)
    if world > 1:
        source = WorldSource(source, rank, world, dev)
    train_cfg = _train_cfg(rung, args, dev)
    opt = make_optimizer(model, train_cfg)
    if args.no_fused_rule and getattr(opt, "mode", None) is not None:
        opt.mode = None
    ev = _build_eval(args, rung)

    start = 0
    if args.resume:
        start, _ = load_ckpt(args.resume, model, None if args.fresh_opt else opt, source=source)
        print("resumed at step %d" % start)

    if rank == 0:
        print(
            "rung %s: %d params, %d shard tokens, device %s, world %d | trust: %s"
            % (rung.name, n_params(model), shards.total_tokens, dev, world, rung.trust)
        )

    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    until = args.steps if args.until is None else args.until
    on_step = _make_on_step(args, model, opt, ev, dev, train_cfg, source) if rank == 0 else None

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
        _report(hist, dt, rung, dev, world)
    done = len(hist)

    if args.save and rank == 0:
        save_ckpt(args.save, model, opt, start + done, train_cfg, source=source)
        print("saved %s" % args.save)
    return hist


if __name__ == "__main__":
    main()
