"""Train with each candidate update rule and compare final held-out loss and steps-to-target.

An offline fit cannot price a step, so every rule here is trained with, at equal steps, equal data order
and paired seeds. The primary read is steps to reach the control's final training loss, because the T14.3
gate is stated in steps; the held-out loss at equal steps is the secondary read and decides ties.

    python -m bench.rule_screen --rung micro --steps 700 --seeds 3 --train data/shards_wt2
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

from bench import control_cache, data_guard
from bench.qat_screen import paired
from trainer import configs, determinism, sketch
from trainer.configs import LADDER
from trainer.data import open_shards
from trainer.diag import grad_norm as diag_grad
from trainer.diag import pred_stats as diag_pred
from trainer.diag import resid_stats as diag_resid
from trainer.diag import sample as diag_sample
from trainer.eval import eval_loss, heldout_batches
from trainer.export import save_compressed
from trainer.gctrl import GCtrl
from trainer.loop import Muon, TrainCfg, lr_at, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat
from trainer.steopt import RuleAdamW

RUNGS = {r.name: r for r in LADDER}
RULES = ["adam", "grad", "aug", "clip", "tag", "mix", "aug_sched", "aug_p2", "aug_p3", "aug_p4"]


def run(  # noqa: PLR0912, PLR0915 - one arm builder; splitting it would only move the branches
    rung,
    seed,
    steps,
    rule,
    train_dir,
    eval_batches,
    device,
    lr_scale=1.0,
    grad_c=None,
    thresh=0.5,
    qat_on=True,
    grad_b=None,
    boundary=None,
    diag_every=None,
    acts=False,
    band=0.25,
    sketch_k=0,
    split=False,
    g_target=None,
    g_s=0.05,
    artifact=None,
    opt_name="adam",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM(rung.model).to(device)
    # ternary weights, int8 acts: the rule acts on STE gradients. `boundary` swaps only the backward curve
    if qat_on:
        apply_qat(model, acts="token", boundary=boundary, thresh=thresh)
    # a boundary controller: hold the row-mean gradient amplification G fixed while the bump mass drifts
    ctrl = GCtrl(s=g_s, target=g_target) if g_target else None
    ghist = []
    cfg = rung.train
    cfg = TrainCfg(**{**cfg.__dict__, "total_steps": steps, "lr": cfg.lr * lr_scale})
    params = [p for p in model.parameters() if p.requires_grad]
    if opt_name == "muon":
        # Muon ignores the rule: the boundary/controller acts on the model's STE, so the gradient it
        # sees is already the shaped one. That is exactly the composition question (PLAN X.6 item 2).
        opt = Muon(params, lr=cfg.lr)
    else:
        opt = RuleAdamW(params, rule=rule, lr=cfg.lr, betas=(0.9, 0.95), c=grad_c, b=grad_b, total=steps)
    shards = open_shards(train_dir)
    gen = np.random.default_rng(seed)
    curve, diag, t0 = [], [], time.perf_counter()
    prev = None
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        out = train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg)
        if ctrl is not None and step % ctrl.every == 0:
            ga, gp, gg = ctrl.update(model)
            ghist.append((step, ga, gp, gg))
        curve.append(out["loss"])
        if diag_every and step % diag_every == 0:
            # per-token loss on diag steps only: one extra forward, amortised over diag_every steps
            idx = torch.from_numpy(x).to(device)
            resid = diag_resid(model, idx) if acts else None
            with torch.no_grad():
                lg = model(idx)
                tl = torch.nn.functional.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]),
                    torch.from_numpy(y).to(device).reshape(-1),
                    reduction="none",
                ).reshape(x.shape)
                # held-out probe: the controller's val signal, 4 fixed batches
                vp = float(
                    np.mean(
                        [
                            float(
                                torch.nn.functional.cross_entropy(
                                    model(bx.to(device)).reshape(-1, lg.shape[-1]), by.to(device).reshape(-1)
                                )
                            )
                            for bx, by in eval_batches[:4]
                        ]
                    )
                )
            pred = diag_pred(lg)
            row, prev = diag_sample(model, prev, band=band, opt=opt, tok_loss=tl, vp=vp, resid=resid, pred=pred)
            row.update(step=step, loss=out["loss"], gn=diag_grad(model))
            if sketch_k:
                book = sketch.Book(k=sketch_k)
                for name, p in model.named_parameters():
                    if p.dim() >= 2 and p.grad is not None:
                        book.add(name, p.grad)
                row["sketch"] = book.as_row()
            diag.append(row)
    dt = time.perf_counter() - t0
    out = {"seed": seed, "rule": rule, "val": eval_loss(model, eval_batches, device), "curve": curve, "sec": dt}
    if artifact:
        out["artifact"] = _write_artifact(model, artifact)
    if split:
        # M6: half the held-out set decides, the other half confirms; a verdict that flips is selection noise
        half = len(eval_batches) // 2
        out["val_a"] = eval_loss(model, eval_batches[:half], device)
        out["val_b"] = eval_loss(model, eval_batches[half:], device)
    if ctrl is not None:
        out["g_hist"] = ghist
    if diag_every:
        out["diag"] = diag
    return out


def steps_to(curve, target):
    """First step whose 25-step mean reaches `target`; the full length when it never does."""
    c = np.convolve(np.asarray(curve), np.ones(25) / 25, mode="valid")
    hit = np.nonzero(c <= target)[0]
    return int(hit[0]) if len(hit) else len(curve)


def _rung(args):
    r = RUNGS[args.rung]
    return r if args.vocab is None else configs.with_vocab(r, args.vocab)


def _gctrl_arms(args):
    """The controller's own arm: starts at the default boundary and moves `a` from there."""
    if not args.g_ctrl:
        return []
    return [(f"{r}_gctrl{args.g_ctrl:g}", (0.5, args.g_ctrl_s, "gauss"), r, None, args.thresh[0]) for r in args.rules]


def _write_artifact(model, path):
    """The end-to-end price: write the file this arm would ship and report its bytes."""
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_compressed(model, path, emb_bits=8)
    return {"path": path, "bytes": pathlib.Path(path).stat().st_size}


def _tag(rule, grad_c, boundary, g_target, g_s=None):
    """A filename that keeps two arms of one run apart."""
    if g_target:
        return f"{rule}_gctrl{g_target:g}" if g_s is None else f"{rule}_gctrl{g_target:g}s{g_s:g}"
    if boundary:
        return f"{rule}_bnd{boundary[0]:g}s{boundary[1]:g}"
    return f"{rule}_c{grad_c:g}" if grad_c is not None else rule


def _arm_rows(args, rule, grad_c, boundary, thresh, eval_batches, dev, cache, g_target=None):
    """Train every seed of one arm, or reuse it. Reuse is exact only because main() enables determinism."""
    rows, reused = [], 0
    for s in range(args.seeds):
        sig = control_cache.signature(
            rung=args.rung,
            train=args.train,
            steps=args.steps,
            seed=s,
            rule=rule,
            qat_on=not args.no_qat,
            thresh=thresh,
            lr_scale=args.lr_scale,
            grad_c=grad_c,
            grad_b=args.grad_b,
            boundary=boundary,
            diag_every=args.diag_every,
            band=0.25,
            g_target=g_target,
            deterministic=args.deterministic,
            sketch_k=args.sketch,
            acts=args.acts,
            opt=args.opt,
        )
        if sig in cache:
            rows.append(cache[sig])
            reused += 1
            continue
        row = run(
            _rung(args),
            s,
            args.steps,
            rule,
            args.train,
            eval_batches,
            dev,
            boundary=boundary,
            grad_c=grad_c,
            thresh=thresh,
            qat_on=not args.no_qat,
            grad_b=args.grad_b,
            diag_every=args.diag_every,
            sketch_k=args.sketch,
            acts=args.acts,
            g_target=g_target,
            opt=args.opt,
            extra={"g_s": args.g_ctrl_s, "dev": str(args.device)},
            artifact=None
            if not args.artifact_dir
            else f"{args.artifact_dir}/{_tag(rule, grad_c, boundary, g_target, args.g_ctrl_s)}_s{s}.npz",
        )
        if args.cache:
            control_cache.put(cache, sig, row, args.cache)
        rows.append(row)
    return rows, reused


def _summary(res, args):
    """Steps-to-target against the control's own final loss, the paired deltas, and the JSON write."""
    base = res.get("adam", [])
    # without the control arm there is nothing to compare to: use the first arm's own final loss, so
    # steps-to-target still means "steps to the level this run ends at" rather than 0 for every arm
    ref = base or res[next(iter(res))]
    target = float(np.mean([np.mean(r["curve"][-50:]) for r in ref]))
    print("control final train loss %.4f" % target)
    for rule, runs in res.items():
        st = [steps_to(r["curve"], target) for r in runs]
        line = "%-13s steps-to-target %s mean %.0f" % (rule, st, np.mean(st))
        if base and rule != "adam":
            d, sd, se = paired([r["val"] for r in base], [r["val"] for r in runs])
            line += " | paired vs adam: mean %+.4f sd %.4f se %.4f" % (d.mean(), sd, se)
        print(line)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(
        json.dumps(
            {"rung": args.rung, "vocab": _rung(args).model.vocab, "steps": args.steps, "target": target, "runs": res},
            indent=1,
        ),
        encoding="utf-8",
    )
    print("wrote %s" % args.out)


def _artifact_arg(ap):
    ap.add_argument(
        "--artifact-dir",
        default="",
        help="write each arm's shippable npz here (save_compressed, emb_bits=8) and record its bytes",
    )


def main():  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", choices=sorted(RUNGS))
    ap.add_argument(
        "--vocab", type=int, default=None, help="override the rung's vocabulary (a 4096 tokenizer needs a 4096 head)"
    )
    ap.add_argument("--rules", nargs="+", default=RULES, choices=RULES)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="multiplies cfg.lr; the LR-matched control")
    ap.add_argument(
        "--grad-c",
        nargs="+",
        type=float,
        default=[None],
        metavar="C",
        help="coefficient of g per arm; one arm per value (T14.3 used 0.1119)",
    )
    ap.add_argument("--grad-b", type=float, default=None, help="scale of g inside the sqrt of the grad rule")
    ap.add_argument(
        "--g-ctrl",
        type=float,
        default=0.0,
        help="boundary controller: hold the row-mean amplification G at this value (0 = off)",
    )
    ap.add_argument("--g-ctrl-s", type=float, default=0.05, help="bump width the controller monitors")
    ap.add_argument(
        "--boundary",
        nargs="+",
        type=float,
        default=[],
        metavar="A",
        help="ternary STE boundary multipliers: one arm per amplitude A (T15.6)",
    )
    ap.add_argument(
        "--boundary-s",
        nargs="+",
        type=float,
        default=[0.25],
        help="width(s) of the threshold bump; one arm per width (T15.6a)",
    )
    ap.add_argument(
        "--boundary-shape", default="gauss", choices=["gauss", "tri"], help="bump shape: exp or exp-free triangular"
    )
    ap.add_argument(
        "--opt",
        default="adam",
        choices=["adam", "muon"],
        help="optimizer: RuleAdamW (rules apply) or Muon, which ignores the rule but sees the same STE gradient",
    )
    ap.add_argument(
        "--thresh",
        nargs="+",
        type=float,
        default=[0.5],
        help="dead zone(s) in units of gamma; one run per value, label suffix _t<thresh> (T21.1)",
    )
    ap.add_argument(
        "--no-qat",
        action="store_true",
        help="train plain fp32 (no ternary weights, no int8 acts): is the rule about quantisation at all (T21.2)",
    )
    ap.add_argument(
        "--diag-every",
        type=int,
        default=None,
        help="record per-tensor diagnostics every N steps into the run row (the sketch needs this)",
    )
    ap.add_argument(
        "--acts",
        action="store_true",
        help="also record residual-stream std and spike ratio per block (one extra forward per diag step)",
    )
    ap.add_argument(
        "--sketch",
        type=int,
        default=0,
        help="k-float per-tensor sketch of the gradients on diag steps; 0 disables (measured 18 ms per "
        "diag step at the reference rung, 10 ms at micro)",
    )
    ap.add_argument("--out", default="logs/rule_screen.json")
    _artifact_arg(ap)
    ap.add_argument(
        "--cache",
        default="logs/controls.json",
        help="reuse already-trained seed-runs by signature; empty string disables (bench/control_cache.py)",
    )
    ap.add_argument("--fresh", action="store_true", help="recompute every seed-run instead of reading the cache")
    ap.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="allow non-reproducible reductions: two identical runs then differ by up to 0.19 nats mid-run",
    )
    args = ap.parse_args()
    data_guard.guard(args.train, args.val, allow="--allow-cross-corpus" in sys.argv)
    if args.deterministic:
        # a cached control equals a fresh one only if the run is reproducible
        print(determinism.enable())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rung = _rung(args)
    eval_batches = heldout_batches(args.val, 32, rung.train.batch_size, rung.model.ctx)

    res = {}
    # `--boundary` adds one arm per (rule, amplitude) rather than replacing the plain arm: the controls
    # have to come from the same run to stay paired.
    one_c = len(args.grad_c) == 1
    one_t = len(args.thresh) == 1
    arms = [
        (
            r + ("" if one_c else f"_c{c:g}") + ("" if one_t else f"_t{t:g}"),
            None,
            r,
            None if one_c else c,
            t,
        )
        for r in args.rules
        for c in args.grad_c
        for t in args.thresh
    ]
    arms += [
        (
            f"{r}_bnd{a:g}s{s:g}"
            + ("" if one_c else f"_c{c:g}")
            + ("" if args.boundary_shape == "gauss" else "_" + args.boundary_shape),
            (a, s, args.boundary_shape),
            r,
            None if one_c else c,
            args.thresh[0],
        )
        for s in args.boundary_s
        for a in args.boundary
        for r in args.rules
        for c in args.grad_c
    ]
    arms += _gctrl_arms(args)
    if args.opt == "muon":  # the label carries the optimizer, so its rows can never be read as an Adam arm
        arms = [("muon_" + label, *rest) for label, *rest in arms]
    cache = control_cache.load(args.cache) if args.cache and not args.fresh else {}
    reused = 0
    for label, boundary, rule, grad_c, thresh in arms:
        g_target = args.g_ctrl if "_gctrl" in label else None
        rows, r = _arm_rows(args, rule, grad_c, boundary, thresh, eval_batches, dev, cache, g_target)
        res[label] = rows
        reused += r
        vals = [row["val"] for row in rows]
        print(
            "%-13s val %.4f (mean of %d) %.0f s/arm"
            % (label, np.mean(vals), len(vals), np.mean([row["sec"] for row in rows]))
        )

    # write the runs before the summary: a crash in the summary (a label collision did that once)
    # must not cost the training time that produced them
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(
        json.dumps({"rung": args.rung, "steps": args.steps, "runs": res}, indent=1), encoding="utf-8"
    )

    if reused:
        print("reused %d of %d seed-runs from %s" % (reused, sum(len(v) for v in res.values()), args.cache))

    _summary(res, args)


if __name__ == "__main__":
    main()
