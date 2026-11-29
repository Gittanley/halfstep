"""Muon, second pass: can the orthogonalisation be made cheap enough to pay for itself?

v1 measurement (`bench/method_screen.py`): Muon is -0.1877 nats (sd 0.0027) at equal STEPS but 23%
slower per step, and the equal-WALL-CLOCK arm (`muon_time`, 1332 steps against AdamW's 1716) tied. So the
quality gain is real and the price is the Newton-Schulz chain: 5 iterations x 3 matmuls per 2-D weight.

Two ways to cut it that keep the method intact:

  steps   fewer NS iterations. Quintic convergence means 3 iterations already put the singular values in
          a usable band; orthogonality is measured here, not assumed.
  reuse   recompute the orthogonalised momentum every k steps and reuse the direction in between. The
          momentum turns slowly, so this prices the question "how stale may the polar factor be".

Everything is compared at a fixed WALL-CLOCK budget, because that is the axis v1 lost on.

    python -m bench.muon2 --check              # orthogonality of NS3 vs NS5 (CPU, seconds)
    python -m bench.muon2 --budget 240 --seeds 2   # equal-time arms (GPU)
"""

import argparse
import json
import time

import numpy as np
import torch

from bench.ns_batch import batched
from bench.rule_screen import RUNGS
from trainer import determinism
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import TrainCfg, lr_at, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat

A, B, C = 3.4445, -4.7750, 2.0315
# Refit by `python -m bench.ns_poly` for a fixed step count; the stock triple is tuned for five steps and
# saturates (band 0.318 over s in [0.01, 1], min s 0.47). The four-step refit reaches band 0.121, the
# five-step refit 0.029 and 61% of directions inside 1% of 1, i.e. a much closer polar factor.
COEFS = {
    "stock": (A, B, C),
    "refit4": (3.1874, -4.4350, 2.1379),
    "refit5": (2.6734, -3.2237, 1.5486),
    # fitted on s in [3e-3, 1] because 3.9% of the real weight spectrum sits below 0.01 sigma_max
    "refit5_wide": (3.2096, -4.4112, 2.0839),
}


def newton_schulz(g, steps=5, coefs=None):
    """Orthogonalise with the quintic Newton-Schulz iteration; float32 because this card has no bf16."""
    a, b, c = COEFS[coefs or "stock"]
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        x = a * x + (b * aa + c * (aa @ aa)) @ x
    return (x.T if transposed else x).to(g.dtype)


class Muon2(torch.optim.Optimizer):
    """Orthogonalised momentum for 2-D weights, AdamW for the rest; `reuse` recycles the direction."""

    def __init__(
        self,
        params,
        lr=0.02,
        momentum=0.95,
        betas=(0.9, 0.999),
        steps=5,
        reuse=1,
        coefs="stock",
        exclude=(),
        batch_ns=False,
    ):
        super().__init__(
            params,
            {
                "lr": lr,
                "momentum": momentum,
                "betas": betas,
                "coefs": coefs,
                "weight_decay": 0.0,
                "steps": steps,
                "reuse": reuse,
            },
        )
        self._tick = 0
        # the reference Muon leaves embeddings to Adam: orthogonalising a lookup table's rows is not a
        # matrix update, and the tied embedding is 36% of this model's Newton-Schulz flops
        self._dense_only = {id(p) for p in exclude}
        self._batch_ns = batch_ns

    @torch.no_grad()
    def step(self):
        self._tick += 1
        if self._batch_ns:
            return self._step_batched()
        for grp in self.param_groups:
            reuse = max(1, int(grp["reuse"]))
            fresh = (self._tick - 1) % reuse == 0
            for p in grp["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if p.dim() >= 2 and id(p) not in self._dense_only:
                    m = st.setdefault("m", torch.zeros_like(p))
                    m.mul_(grp["momentum"]).add_(p.grad)
                    if fresh or "u" not in st:
                        st["u"] = newton_schulz(p.grad.add(m, alpha=grp["momentum"]), int(grp["steps"]), grp["coefs"])
                    p.mul_(1 - grp["lr"] * grp["weight_decay"])
                    p.add_(st["u"], alpha=-grp["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)
                else:
                    m = st.setdefault("m", torch.zeros_like(p))
                    v = st.setdefault("v", torch.zeros_like(p))
                    b1, b2 = grp["betas"]
                    m.mul_(b1).add_(p.grad, alpha=1 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    p.mul_(1 - grp["lr"] * grp["weight_decay"])
                    p.addcdiv_(m, v.sqrt().add_(1e-8), value=-grp["lr"])

    @torch.no_grad()
    def _step_batched(self):
        """Same iterates, one `bmm` per shape group instead of one per matrix (`bench.ns_batch`)."""
        grp = self.param_groups[0]
        reuse = max(1, int(grp["reuse"]))
        fresh = (self._tick - 1) % reuse == 0
        mats, dirs = [], []
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if p.dim() >= 2 and id(p) not in self._dense_only:
                    m = st.setdefault("m", torch.zeros_like(p))
                    m.mul_(g["momentum"]).add_(p.grad)
                    if fresh or "u" not in st:
                        mats.append(p.grad.add(m, alpha=g["momentum"]))
                        dirs.append(p)
                else:
                    m = st.setdefault("m", torch.zeros_like(p))
                    v = st.setdefault("v", torch.zeros_like(p))
                    b1, b2 = g["betas"]
                    m.mul_(b1).add_(p.grad, alpha=1 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.addcdiv_(m, v.sqrt().add_(1e-8), value=-g["lr"])
        if mats:
            us = batched(mats, int(grp["steps"]), COEFS[grp["coefs"]])
            for p, u in zip(dirs, us, strict=True):
                self.state[p]["u"] = u
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is not None and p.dim() >= 2 and id(p) not in self._dense_only:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.add_(self.state[p]["u"], alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)


def decayed(seed=0, n=512, decay=0.9):
    """A matrix with the spectrum a trained weight's momentum has: fast-decaying singular values."""
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(n, n, generator=g)
    v = torch.randn(n, n, generator=g)
    s = torch.tensor([decay**i for i in range(n)])
    return (u * s) @ v.T / n**0.5


def orthogonality(steps, mat=None):
    """Singular-value spread after NS(n), and the cosine of the direction against a converged NS10."""
    g = decayed() if mat is None else mat
    u = newton_schulz(g, steps)
    s = torch.linalg.svdvals(u)
    ref = newton_schulz(g, 10).flatten()
    cos = float(torch.dot(u.flatten(), ref) / (u.norm() * ref.norm()))
    return float(s.max()), float(s.min()), cos


def run(budget_s, seed, rung_name, train, valid, device, arm):
    rung = RUNGS[rung_name]
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM(rung.model).to(device)
    apply_qat(model, acts="token", boundary=arm["boundary"])
    cfg = TrainCfg(**{**rung.train.__dict__, "lr": rung.train.lr * arm["lr"]})
    if arm["opt"] == "adam":
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
    else:
        excl = [model.emb.weight] if arm.get("noemb") else []
        opt = Muon2(
            model.parameters(),
            lr=cfg.lr,
            steps=arm["steps"],
            reuse=arm["reuse"],
            coefs=arm["coefs"],
            exclude=excl,
            batch_ns=bool(arm.get("batched")),
        )
        opt.param_groups[0]["weight_decay"] = cfg.weight_decay
    shards = Shards(train)
    gen = np.random.default_rng(seed)
    batches = heldout_batches(valid, 32, cfg.batch_size, cfg.seq_len)
    curve, t0, step = [], time.perf_counter(), 0
    while True:
        for grp in opt.param_groups:
            grp["lr"] = cfg.lr * (lr_at(min(step, cfg.total_steps - 1), cfg) / cfg.lr)
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        out = train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg)
        curve.append(out["loss"])
        step += 1
        if time.perf_counter() - t0 >= budget_s:
            break
    return {
        "seed": seed,
        "arm": arm["name"],
        "steps": step,
        "sec": time.perf_counter() - t0,
        "val": eval_loss(model, batches, device),
        "curve": curve,
    }


# `boundary` is the elementwise direction change from `ternary_boundary`, applied to the STE gradient, so it
# stacks with any optimiser. lr_mult 0.5 on the tight-polar arm because a near-exact polar factor is a
# longer step than the stock saturating iteration.
ARMS = (
    {"name": "adam", "opt": "adam", "steps": 5, "reuse": 1, "lr": 1.0, "coefs": "stock", "boundary": None},
    {"name": "muon_stock5", "opt": "muon", "steps": 5, "reuse": 1, "lr": 1.0, "coefs": "stock", "boundary": None},
    {"name": "muon_refit4", "opt": "muon", "steps": 4, "reuse": 1, "lr": 1.0, "coefs": "refit4", "boundary": None},
    {"name": "muon_refit5", "opt": "muon", "steps": 5, "reuse": 1, "lr": 1.0, "coefs": "refit5", "boundary": None},
    {"name": "muon_refit5_half", "opt": "muon", "steps": 5, "reuse": 1, "lr": 0.5, "coefs": "refit5", "boundary": None},
    {"name": "muon_wide5", "opt": "muon", "steps": 5, "reuse": 1, "lr": 1.0, "coefs": "refit5_wide", "boundary": None},
    {"name": "muon_refit4_r2", "opt": "muon", "steps": 4, "reuse": 2, "lr": 1.0, "coefs": "refit4", "boundary": None},
    {"name": "muon_refit4_r4", "opt": "muon", "steps": 4, "reuse": 4, "lr": 1.0, "coefs": "refit4", "boundary": None},
    # embedding on Adam, as the reference Muon does it: 36% of NS flops removed at no expected cost
    {
        "name": "muon_refit4_noemb",
        "opt": "muon",
        "steps": 4,
        "reuse": 1,
        "lr": 1.0,
        "coefs": "refit4",
        "boundary": None,
        "noemb": True,
    },
    {
        "name": "muon_refit5_noemb",
        "opt": "muon",
        "steps": 5,
        "reuse": 1,
        "lr": 1.0,
        "coefs": "refit5",
        "boundary": None,
        "noemb": True,
    },
    # batched NS: one bmm per shape group, so 18 launches become 5 per multiplication
    {
        "name": "muon_refit4_batch",
        "opt": "muon",
        "steps": 4,
        "reuse": 1,
        "lr": 1.0,
        "coefs": "refit4",
        "boundary": None,
        "batched": True,
    },
    {
        "name": "muon_refit4_batch_noemb",
        "opt": "muon",
        "steps": 4,
        "reuse": 1,
        "lr": 1.0,
        "coefs": "refit4",
        "boundary": None,
        "batched": True,
        "noemb": True,
    },
    {
        "name": "muon_refit5_batch_noemb",
        "opt": "muon",
        "steps": 5,
        "reuse": 1,
        "lr": 1.0,
        "coefs": "refit5",
        "boundary": None,
        "batched": True,
        "noemb": True,
    },
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=240.0, help="seconds of training per arm-seed")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--valid", default="data/shards_wt2_valid")
    ap.add_argument("--device", default=None)
    ap.add_argument("--check", action="store_true", help="print NS3 vs NS5 singular-value spread and exit")
    ap.add_argument("--out", default="logs/muon2.json")
    ap.add_argument("--dry", action="store_true", help="one short arm at 20 s to prove the loop runs")
    # a dry run must never overwrite a paid result file (it did once, 2026-11-27 03:59)

    ap.add_argument("--arms", default=None, help="comma-separated arm names; default is every arm")
    args = ap.parse_args()
    if args.dry and args.out == "logs/muon2.json":
        args.out = "logs/muon_dry.json"
    if args.check:
        for n in (1, 2, 3, 5):
            smax, smin, cos = orthogonality(n)
            print("NS%d: singular values %.4f .. %.4f, cosine to NS10 %.6f" % (n, smin, smax, cos))
        return
    budget = 20.0 if args.dry else args.budget
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.dry is False:
        print(determinism.enable())
    want = set(args.arms.split(",")) if args.arms else None
    res = {}
    for arm in ARMS:
        if want and arm["name"] not in want:
            continue
        rows = []
        for s in range(1 if args.dry else args.seeds):
            t = time.perf_counter()
            rows.append(run(budget, s, args.rung, args.train, args.valid, device, arm))
            print(
                "%-16s seed %d  %d steps in %.0f s  val %.4f"
                % (rows[-1]["arm"], s, rows[-1]["steps"], time.perf_counter() - t, rows[-1]["val"])
            )
        res[rows[0]["arm"]] = rows
    if "adam" not in res:  # an --arms subset is scored against the adam rows recorded elsewhere
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print("wrote %s (no adam arm in this run, so no deltas)" % args.out)
        return
    base = res["adam"]
    print("\nequal wall-clock deltas against adam (negative is better):")
    bm = float(np.mean([r["val"] for r in base]))
    for k, rows in res.items():
        d = float(np.mean([r["val"] for r in rows])) - bm
        print(
            "%-16s %+0.4f nats  %d steps  %.0f s"
            % (k, d, int(np.mean([r["steps"] for r in rows])), np.mean([r["sec"] for r in rows]))
        )
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
