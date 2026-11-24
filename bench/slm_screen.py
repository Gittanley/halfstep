"""RHO-1 selective language modeling screen: train only on tokens where the model disagrees
most with a frozen reference.

The premise needs a reference that is good but stale. From scratch, the honest analog is a
two-phase arm: train plain for half the budget, snapshot, then train the second half on the
top-`frac` of tokens by excess loss (model NLL minus reference NLL). The control is plain
training over the SAME total token budget with the same data order and the same cosine
schedule. Paired seeds; the gate at this rung is ~0.10 nats.

    python -m bench.slm_screen --seeds 3 --out logs/slm.json
"""

import argparse
import copy
import json
import pathlib
import statistics
import time

import numpy as np
import torch

from trainer.configs import LADDER
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import TrainCfg, lr_at, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat

RUNGS = {r.name: r for r in LADDER}
WT2_TOKENS = 2_727_674


def slm_loss_fn(ref, x, frac):
    """A train_step loss_fn: top-`frac` of tokens by excess NLL, loss over those only.
    The closure carries the batch because train_step's loss_fn sees (out, y) only."""

    def fn(out, yb):
        with torch.no_grad():
            ref_out = ref(x.to(out.device))
        v = out.shape[-1]
        lm = torch.nn.functional.cross_entropy(out.reshape(-1, v), yb.reshape(-1), reduction="none")
        lr = torch.nn.functional.cross_entropy(ref_out.reshape(-1, v), yb.reshape(-1), reduction="none")
        k = max(1, int(lm.numel() * frac))
        keep = (lm - lr).topk(k).indices
        return lm[keep].mean()

    return fn


def fresh(seed, rung, dev):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TinyLM(rung.model).to(dev)
    apply_qat(model, acts="token")
    opt = torch.optim.AdamW(
        model.parameters(), lr=rung.train.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=rung.train.weight_decay
    )
    return model, opt


def run_arm(seed, rung, dev, cfg, total_steps, half, frac, train_dir, eval_batches):
    """Returns (val, seconds). frac=None is the plain control."""
    model, opt = fresh(seed, rung, dev)
    shards = Shards(train_dir)
    gen = np.random.default_rng(seed)
    ref = None
    t0 = time.perf_counter()
    for step in range(total_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        if frac is not None and step == half:
            ref = copy.deepcopy(model).eval()
            for p in ref.parameters():
                p.requires_grad_(False)
        fn = slm_loss_fn(ref, torch.from_numpy(x), frac) if ref is not None else None
        train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg, loss_fn=fn)
    return eval_loss(model, eval_batches, dev), time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="small")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=3, help="total token budget in wt2 epochs")
    ap.add_argument("--frac", type=float, default=0.6)
    ap.add_argument("--train", default="data/shards_wt2")
    ap.add_argument("--val", default="data/shards_wt2_valid")
    ap.add_argument("--out", default="logs/slm.json")
    a = ap.parse_args()
    rung = RUNGS[a.rung]
    dev = "cuda"
    eval_batches = heldout_batches(a.val, 32, rung.train.batch_size, rung.model.ctx)
    tok_per_step = rung.train.batch_size * rung.train.seq_len
    total_steps = int(WT2_TOKENS * a.epochs // tok_per_step)
    half = total_steps // 2
    cfg = TrainCfg(**{**rung.train.__dict__, "total_steps": total_steps})
    res = {}
    for seed in range(a.seeds):
        cv, cs = run_arm(seed, rung, dev, cfg, total_steps, half, None, a.train, eval_batches)
        sv, ss = run_arm(seed, rung, dev, cfg, total_steps, half, a.frac, a.train, eval_batches)
        res.setdefault("ctrl", []).append({"seed": seed, "val": cv, "sec": cs})
        res.setdefault("slm", []).append({"seed": seed, "val": sv, "sec": ss})
        print("seed %d: ctrl %.4f (%.0f s) | slm %.4f (%.0f s)" % (seed, cv, cs, sv, ss), flush=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for arm, rows in res.items():
        vals = [r["val"] for r in rows]
        print("%s val %.4f (mean of %d)" % (arm, statistics.fmean(vals), len(vals)))
    d = [c["val"] - s["val"] for c, s in zip(res["ctrl"], res["slm"], strict=True)]
    print("paired slm - ctrl %+.4f (se %.4f)" % (statistics.fmean(d), statistics.stdev(d) / np.sqrt(len(d))))


if __name__ == "__main__":
    main()
