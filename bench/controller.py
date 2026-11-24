"""Online supervisor harness: a run whose (grad_c, boundary, lr) can change mid-run from live state.

The gymnasium loop: the trainer emits an enriched state row every ctrl_every steps, a policy maps
state -> action, the run applies the action, and every (state, action) transition lands in a JSON
log so a supervisor NN can be trained offline and later run online. The policy is any callable
state_row -> {"c": float|None, "a": float|None, "s": float|None, "lr_mult": float}; None leaves a
knob unchanged. Actions are clipped to the measured box: c in [0, 1.2], a in [0, 1], s in
[0.02, 0.5], lr_mult in [0.25, 4] -- outside it the predictor is an extrapolation (T14.8).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from bench.rule_screen import RUNGS
from trainer.data import Shards
from trainer.diag import grad_norm as diag_grad
from trainer.diag import sample as diag_sample
from trainer.eval import heldout_batches
from trainer.loop import TrainCfg, lr_at, train_step
from trainer.model import TinyLM
from trainer.qat import QATLinear, apply_qat
from trainer.steopt import RuleAdamW, _make_grad

BOX = {"c": (0.0, 1.2), "a": (0.0, 1.0), "s": (0.02, 0.5), "lr_mult": (0.25, 4.0)}


def _clip_action(action):
    out = {}
    for k, v in action.items():
        if v is None:
            out[k] = None
        else:
            lo, hi = BOX[k]
            out[k] = float(min(hi, max(lo, v)))
    return out


def apply_action(model, opt, action):
    """Mutate the live run: grad-rule constants, boundary tuples, and return the lr multiplier."""
    a = _clip_action(action)
    if a.get("c") is not None and hasattr(opt, "rule"):
        opt.rule = _make_grad(a["c"], getattr(opt, "_b", 4.2017))
    if a.get("a") is not None or a.get("s") is not None:
        for m in model.modules():
            if isinstance(m, QATLinear) and m.boundary is not None:
                b = m.boundary
                m.boundary = (
                    a.get("a") if a.get("a") is not None else b[0],
                    a.get("s") if a.get("s") is not None else b[1],
                )
    return a.get("lr_mult") or 1.0


def run_controlled(
    rung,
    seed,
    steps,
    policy,
    train_dir,
    eval_batches,
    device,
    ctrl_every=50,
    base=None,
    band=0.25,
):
    """A grad+boundary run at the measured corner whose knobs follow `policy` every ctrl_every steps."""
    base = base or {"c": 0.1119, "a": 0.5, "s": 0.05}
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM(rung.model).to(device)
    apply_qat(model, acts="token", boundary=(base["a"], base["s"]))
    cfg = TrainCfg(**{**rung.train.__dict__, "total_steps": steps})
    opt = RuleAdamW(
        [p for p in model.parameters() if p.requires_grad],
        rule="grad",
        lr=cfg.lr,
        betas=(0.9, 0.95),
        c=base["c"],
    )
    opt._b = 4.2017
    shards = Shards(train_dir)
    gen = np.random.default_rng(seed)
    curve, transitions, t0 = [], [], time.perf_counter()
    prev, lr_mult = None, 1.0
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg) * lr_mult
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        out = train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg)
        curve.append(out["loss"])
        if step % ctrl_every == 0 or step == steps - 1:
            with torch.no_grad():
                lg = model(torch.from_numpy(x).to(device))
                tl = torch.nn.functional.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]), torch.from_numpy(y).to(device).reshape(-1), reduction="none"
                ).reshape(x.shape)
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
            row, prev = diag_sample(model, prev, band=band, opt=opt, tok_loss=tl)
            state = {
                **row,
                "step": step,
                "step_frac": step / max(steps - 1, 1),
                "loss": out["loss"],
                "gn": diag_grad(model),
                "vp": vp,
                "lr": lr_at(step, cfg) * lr_mult,
            }
            action = _clip_action(policy(state) or {})
            lr_mult = apply_action(model, opt, action)
            transitions.append({"step": step, "state": state, "action": action})
    dt = time.perf_counter() - t0
    from trainer.eval import eval_loss  # noqa: PLC0415

    return {
        "seed": seed,
        "val": eval_loss(model, eval_batches, device),
        "curve": curve,
        "transitions": transitions,
        "sec": dt,
    }


def corner_policy(_state):
    """The measured corner, constant: the control the policies must beat."""
    return {}


def ramp_c_policy(state):
    """c from 0 at the start to 1.2 at the end: is time-varying c better than the flat null?"""
    return {"c": 1.2 * state["step_frac"]}


def ramp_a_policy(state):
    """boundary amplitude 1.0 -> 0.5: hard early, soft late."""
    return {"a": 1.0 - 0.5 * state["step_frac"]}


def lr08_policy(_state):
    """Smooth 0.8x lr trace: widens the ensemble's trusted lr manifold (T14.10)."""
    return {"lr_mult": 0.8}


def lr12_policy(_state):
    """Smooth 1.2x lr trace: the other side of the trusted lr manifold."""
    return {"lr_mult": 1.2}


def lr_delay_policy(state):
    """Delayed decay: hold 1.15x until 60% of the run, then drop to 0.8x."""
    return {"lr_mult": 1.15 if state["step_frac"] < 0.6 else 0.8}


POLICIES = {
    "corner": corner_policy,
    "ramp_c": ramp_c_policy,
    "ramp_a": ramp_a_policy,
    "lr08": lr08_policy,
    "lr12": lr12_policy,
    "lr_delay": lr_delay_policy,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro", choices=sorted(RUNGS))
    ap.add_argument("--policies", nargs="+", default=["corner", "ramp_c", "ramp_a"], choices=sorted(POLICIES))
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ctrl-every", type=int, default=50)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    ap.add_argument("--out", default="logs/ctrl.json")
    a = ap.parse_args()
    import torch  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = RUNGS[a.rung]
    batches = heldout_batches(a.val, 32, r.train.batch_size, r.model.ctx)
    runs = []
    for name in a.policies:
        for seed in range(a.seeds):
            res = run_controlled(r, seed, a.steps, POLICIES[name], a.train, batches, device, a.ctrl_every)
            res["policy"] = name
            runs.append(res)
            print(f"  {name:8s} seed {seed} val {res['val']:.4f} {res['sec']:.0f}s", flush=True)
    pathlib.Path(a.out).write_text(json.dumps({"rung": a.rung, "runs": runs}), encoding="utf-8")
    by = {}
    for res in runs:
        by.setdefault(res["policy"], []).append(res["val"])
    for name, vals in by.items():
        print(f"  {name:8s} mean val {np.mean(vals):.4f}")


if __name__ == "__main__":
    main()
