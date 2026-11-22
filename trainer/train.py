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
import time

import torch

from trainer import determinism
from trainer.configs import get
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import load_ckpt, make_optimizer, run, save_ckpt
from trainer.model import TinyLM, n_params
from trainer.qat import apply_qat
from trainer.sources import ShardSource


def _build_eval(args, rung):
    """Fixed held-out batches, or None when eval is off.

    Identical inputs for every arm and every checkpoint, so a difference between them is the model
    and not which batches the run happened to hit.
    """
    if not (args.eval_shards and args.eval_every):
        return None
    return heldout_batches(args.eval_shards, args.eval_batches,
                           rung.train.batch_size, rung.train.seq_len)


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
            print("           val %7.4f  (held-out, %d batches)"
                  % (eval_loss(model, ev, dev), len(ev)))
        if args.save_every and args.save and r["step"] % args.save_every == 0:
            path = "%s-%06d.pt" % (args.save, r["step"])
            save_ckpt(path, model, opt, r["step"], train_cfg, source=source)
            print("           checkpoint %s" % path)

    return on_step


def _add_model_flags(ap):
    """Flags that change the model or its numerics, kept out of main() to stay readable."""
    ap.add_argument("--experts", type=int, default=0,
                    help="0 = dense MLP; N replaces the FFN with N full-width routed experts")
    ap.add_argument("--top-k", type=int, default=2, help="experts per token when --experts > 1")
    ap.add_argument("--layers", type=int, default=0, help="unique blocks (0 = rung default)")
    ap.add_argument("--depth", type=int, default=0,
                    help="layers applied in the body: depth > layers shares weights")
    ap.add_argument("--int", action="store_true",
                    help="integer dp4a forward, backward and tied head (1.37x measured, batch 8)")
    ap.add_argument("--act-ckpt", action="store_true",
                    help="gradient checkpointing: recompute activations, frees ~54%% VRAM")
    ap.add_argument("--swiglu", action="store_true",
                    help="gate*up FFN at 2/3 width; parameter count stays level")
    ap.add_argument("--amp", default="none", choices=["none", "fp16"],
                    help="fp16 autocast on the matmuls; fp16 only (Turing has no bf16)")


def _build_model(args, rung, dev):
    """Rung config, with the FFN optionally replaced by routed experts."""
    cfg = rung.model
    if args.experts:
        cfg = dataclasses.replace(cfg, n_experts=args.experts, top_k=args.top_k)
    if args.layers:
        cfg = dataclasses.replace(cfg, layers=args.layers, depth=args.depth or args.layers)
    if args.int:
        cfg = dataclasses.replace(cfg, int_gemm=True, int_dw=True, int_head=True)
    if args.act_ckpt:
        cfg = dataclasses.replace(cfg, checkpoint=True)
    if args.swiglu:
        cfg = dataclasses.replace(cfg, swiglu=True)
    return TinyLM(cfg).to(dev)


def _report(hist, dt, rung, dev):
    """Throughput, peak memory and the loss span, printed once per run."""
    done = len(hist)
    toks = rung.train.batch_size * rung.train.seq_len * done
    print("%d steps in %.1f s -> %.0f tok/s (advisory: torch reference loop)"
          % (done, dt, toks / dt))
    if dev.type == "cuda":
        print("peak VRAM %.0f MiB" % (torch.cuda.max_memory_allocated() / (1 << 20)))
    if hist:
        print("loss %.4f -> %.4f" % (hist[0]["loss"], hist[-1]["loss"]))


def _train_cfg(rung, args, dev):
    """Rung config plus the command line's overrides. The LR schedule is defined against --steps, so
    the horizon has to travel with it."""
    over = {"total_steps": args.steps, "device": str(dev), "amp": args.amp}
    if args.batch:
        over["batch_size"] = args.batch
    return rung.train.__class__(**{**rung.train.__dict__, **over})


def _compile(model, on):
    """Compile the training path only: checkpoints, parameter counting and evaluation stay on the eager
    module, so a compiled run saves exactly the state_dict an uncompiled one would."""
    return torch.compile(model, mode="reduce-overhead") if on else model


def _parser():
    """Every flag in one place; main() stays under the linter's statement limit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", help="micro | small | reference")
    ap.add_argument("--shards", required=True, help="directory written by trainer.data.write_shards")
    ap.add_argument("--steps", type=int, default=100,
                    help="absolute schedule horizon; the LR curve is defined against it")
    ap.add_argument("--until", type=int, default=None,
                    help="stop at this absolute step (default: the horizon); used to split a run")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--save", default=None)
    ap.add_argument("--device", default=None, help="default: cuda when available")
    ap.add_argument("--no-deterministic", dest="deterministic", action="store_false",
                    help="allow non-reproducible reductions (faster, and measurably noisy)")
    ap.add_argument("--qat", default="none", choices=["none", "weights", "acts"],
                    help="ternary weights ('weights') plus int8 activations ('acts'), STE")
    ap.add_argument("--eval-shards", default=None, help="held-out shard dir for periodic evaluation")
    ap.add_argument("--eval-every", type=int, default=0, help="evaluate every N steps (0 = never)")
    ap.add_argument("--save-every", type=int, default=0,
                    help="write a checkpoint every N steps (0 = only at the end)")
    ap.add_argument("--batch", type=int, default=0, help="batch size (0 = rung default)")
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the training step: measured 1.155x here (needs triton on Windows)")
    _add_model_flags(ap)
    ap.set_defaults(deterministic=True)
    return ap


def main(argv=None):
    args = _parser().parse_args(argv)

    if args.deterministic:
        determinism.enable()

    rung = get(args.rung)
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    torch.manual_seed(0)
    model = _build_model(args, rung, dev)
    if args.qat != "none":
        print("qat: %s (%d linear layers)"
              % (args.qat, apply_qat(model, None if args.qat == "weights" else "token")))
    shards = Shards(args.shards)
    source = ShardSource(shards, seed=rung.train.seed)
    train_cfg = _train_cfg(rung, args, dev)
    opt = make_optimizer(model, train_cfg)
    ev = _build_eval(args, rung)

    start = 0
    if args.resume:
        start, _ = load_ckpt(args.resume, model, opt, source=source)
        print("resumed at step %d" % start)

    print("rung %s: %d params, %d shard tokens, device %s | trust: %s"
          % (rung.name, n_params(model), shards.total_tokens, dev, rung.trust))

    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    until = args.steps if args.until is None else args.until
    on_step = _make_on_step(args, model, opt, ev, dev, train_cfg, source)

    train_model = _compile(model, args.compile)
    hist, opt, source = run(train_model, shards, train_cfg, log_every=args.log_every,
                            steps=until - start, on_step=on_step,
                            source=source, start_step=start, opt=opt)
    dt = time.perf_counter() - t0

    _report(hist, dt, rung, dev)
    done = len(hist)

    if args.save:
        save_ckpt(args.save, model, opt, start + done, train_cfg, source=source)
        print("saved %s" % args.save)
    return hist


if __name__ == "__main__":
    main()
