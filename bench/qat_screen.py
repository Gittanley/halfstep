"""Quality screen: which part of the integer path costs loss?

The integer prototype measured +1.44 (flat) and +3.11 (scheduled) against fp32. That stack ternarised
weights AND quantised activations AND ran a host optimiser. This harness cuts it into arms so the cost
can be attributed to one of them:

  fp32         - reference model
  ternary      - nn.Linear weights ternarised (STE), same quantiser as the exporter
  ternary+int8 - the same, plus per-token int8 activations (STE), the rule the kernels use

All arms share the seed, so the same init and the same data order, and the comparison is paired.

Run: python -u -m bench.qat_screen --arms fp32 ternary ternary+int8 --steps 1200 --seeds 3
"""

import argparse
import time
from dataclasses import replace

import numpy as np
import torch

from trainer.configs import MICRO, REFERENCE, SMALL
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import lr_at, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat, code_change_rate, code_snapshot, factorise_embedding

RUNGS = {"micro": MICRO, "small": SMALL, "reference": REFERENCE}
ARMS = {
    "fp32": None,
    "ternary": "weights",
    "ternary+int8": "token",
    "ternary+int8+emb": "token+emb",
    "ternary_ef": "token",
    "emb_int8": "token",
    "emb_rank": "token",
    "q2": "token",
    "q4": "token",
    "q8": "token",
}
# arms that carry the ternary quantisation residual into the next step (trainer/qat.py::ternary_ef)
EF_ARMS = {"ternary_ef"}
# weight levels per arm: 2 = one bit, 3 and 4 = two bits, 8 = three bits
LEVELS = {"q2": 2, "q4": 4, "q8": 8}
# embedding arms: levels for a quantised table, rank for a factorised one
EMB_LEVELS = {"ternary+int8+emb": 3, "emb_int8": 255}
RANK_ARMS = {"emb_rank": 96}


def _tokens(steps, bands, cfg):
    """Tokens seen: the band totals, or one flat batch when there is no ramp."""
    if not bands:
        return steps * cfg.batch_size * cfg.seq_len
    total, prev = 0, 0
    for end, bs in bands:
        total += (end - prev) * bs
        prev = end
    return total * cfg.seq_len


def _batch_at(bands, step, default):
    for end, bs in bands:
        if step < end:
            return bs
    return bands[-1][1] if bands else default


def run_arm(rung, seed, steps, arm, train_dir, eval_batches, device, overrides=None, ramp=None):
    acts = ARMS[arm]
    emb_levels = EMB_LEVELS.get(arm)
    rank = RANK_ARMS.get(arm)
    quantised = acts is not None
    if arm == "ternary+int8+emb":
        acts = acts.removesuffix("+emb")
    torch.manual_seed(seed)
    np.random.seed(seed)
    fields = rung.model.__dataclass_fields__
    model_over = {k: v for k, v in (overrides or {}).items() if k in fields}
    model = TinyLM(replace(rung.model, **model_over) if model_over else rung.model).to(device)
    if getattr(model.cfg, "rot", False):
        from trainer.rotate import rotate_model  # noqa: PLC0415  (only arms that ask for it)

        rotate_model(model)
    if rank:
        factorise_embedding(model, rank)
    n_q = 0
    if quantised:
        n_q = apply_qat(
            model,
            None if acts == "weights" else acts,
            embed=emb_levels is not None,
            levels=LEVELS.get(arm, 3),
            emb_levels=emb_levels,
            ef=arm in EF_ARMS,
        )
    cfg = rung.train
    trim = {**cfg.__dict__, "total_steps": steps, **{k: v for k, v in (overrides or {}).items() if k not in fields}}
    cfg = type(cfg)(**trim)
    opt = make_optimizer(model, cfg)
    shards = Shards(train_dir)
    gen = np.random.default_rng(seed)
    bands = []
    if ramp:
        end = 0
        for n, bs in ramp:
            end += n
            bands.append((end, bs))
    losses, t0 = [], time.perf_counter()
    prev = code_snapshot(model) if quantised else None
    activity = float("nan")
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = shards.batch(_batch_at(bands, step, cfg.batch_size), cfg.seq_len, gen)
        out = train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg)
        losses.append(out["loss"])
        if quantised and step >= steps - 50:
            cur = code_snapshot(model)
            activity = code_change_rate(prev, cur)
            prev = cur
    dt = time.perf_counter() - t0
    val = eval_loss(model, eval_batches, device)
    return {
        "seed": seed,
        "val": val,
        "train_last": float(np.mean(losses[-50:])),
        "code_activity": activity,
        "layers": n_q,
        "tok_s": _tokens(steps, bands, cfg) / dt,
    }


def paired(base, arm):
    diffs = np.array([b - a for a, b in zip(base, arm, strict=True)])
    sd = float(diffs.std(ddof=1)) if len(diffs) > 1 else float("nan")
    se = sd / np.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
    return diffs, sd, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", choices=sorted(RUNGS))
    ap.add_argument("--arms", nargs="+", default=["fp32", "ternary", "ternary+int8"], choices=list(ARMS))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--train", default="data/shards_probe")
    ap.add_argument("--val", default="data/shards_valid")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rung = RUNGS[args.rung]
    print(
        "rung %s: %d steps, batch %d x %d, %d seeds, arms %s, device %s"
        % (rung.name, args.steps, rung.train.batch_size, rung.train.seq_len, args.seeds, " ".join(args.arms), device),
        flush=True,
    )
    ev = heldout_batches(args.val, 8, rung.train.batch_size, rung.train.seq_len)

    results = {a: [] for a in args.arms}
    for seed in range(args.seed_start, args.seed_start + args.seeds):
        for arm in args.arms:
            t = time.perf_counter()
            r = run_arm(rung, seed, args.steps, arm, args.train, ev, device)
            results[arm].append(r["val"])
            print(
                "  seed %d %-13s val %.4f  train_last %.4f  code_move %s  %5.0f tok/s  (%3.0fs)"
                % (
                    seed,
                    arm,
                    r["val"],
                    r["train_last"],
                    "%.3f" % r["code_activity"] if r["layers"] else "  -  ",
                    r["tok_s"],
                    time.perf_counter() - t,
                ),
                flush=True,
            )

    print("\nheld-out loss per arm:", flush=True)
    for arm in args.arms:
        vals = np.array(results[arm])
        print("  %-13s mean %.4f  min %.4f  max %.4f" % (arm, vals.mean(), vals.min(), vals.max()), flush=True)

    base = results.get("fp32")
    if base is not None:
        print("\npaired against fp32 (difference - fp32), per seed:", flush=True)
        for arm in args.arms:
            if arm == "fp32":
                continue
            d, sd, se = paired(base, results[arm])
            print("  %-13s %s" % (arm, np.array2string(d, precision=4)), flush=True)
            print(
                "      mean %+.4f  median %+.4f  sd %.4f  se %.4f  -> %s"
                % (
                    d.mean(),
                    float(np.median(d)),
                    sd,
                    se,
                    "inside 2 se (not resolved)"
                    if abs(d.mean()) < 2 * se
                    else "%.1f se from zero" % (abs(d.mean()) / se),
                ),
                flush=True,
            )
    else:
        print("\nno fp32 arm run; add 'fp32' to compare", flush=True)
    print(
        "\nHeld-out loss only. Speed figures here include the host-side quantiser and are not "
        "performance measurements.",
        flush=True,
    )


if __name__ == "__main__":
    main()
