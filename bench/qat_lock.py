"""When do ternary codes stop changing, and is the model still learning after that?

The 3-seed screen left code_agreement at exactly 1.000, which means no entry changed code during the
last inspection. If the codes lock early, everything after that point trains only the per-row scales,
and a comparison against fp32 is no longer a comparison of ternary-weight training.

Run: python -u -m bench.qat_lock --steps 1200 --every 100
"""
import argparse

import numpy as np
import torch

from trainer.configs import MICRO
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import lr_at, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat, code_change_rate, code_snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None, help="override the rung peak LR")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rung = MICRO
    model = TinyLM(rung.model).to(dev)
    apply_qat(model)
    cfg = rung.train if args.lr is None else type(rung.train)(**{**rung.train.__dict__, "lr": args.lr})
    opt = make_optimizer(model, cfg)
    shards = Shards("data/shards_probe")
    gen = np.random.default_rng(args.seed)
    ev = heldout_batches("data/shards_valid", 8, cfg.batch_size, cfg.seq_len)
    prev = code_snapshot(model)
    print("peak lr %.1e, %d steps, micro rung" % (cfg.lr, args.steps), flush=True)
    print("  step   val   codes changed per block of steps", flush=True)
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step - 1, cfg)
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        train_step(model, opt, (torch.from_numpy(x), torch.from_numpy(y)), cfg)
        if step % args.every == 0 or step == args.steps:
            cur = code_snapshot(model)
            rate = code_change_rate(prev, cur)
            prev = cur
            print("  %4d  %.3f    %6.2f%%" % (step, eval_loss(model, ev, dev), rate * 100), flush=True)

if __name__ == "__main__":
    main()
