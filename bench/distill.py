"""Can a 13M student learn from a 13M teacher better than from the labels alone?

Distillation is the standard way to spend compute instead of parameters, and it is the only item left in
the plan with a large expected effect that does not need a new kernel. Here the teacher is the same size
as the student, three epochs on the same tokens: if soft targets help at equal size, they will help more
when the teacher is bigger. If they do not help even here, distillation is not a lever on this corpus.

Arms: teacher (trained once), student on hard labels, student on hard + KL to the teacher (T=2). Every
arm sees the same data order and the same seed, so the comparison is paired.

Run: python -m bench.distill --steps 1332 --seeds 1
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from trainer.configs import get
from trainer.data import Shards
from trainer.determinism import enable as enable_determinism
from trainer.eval import eval_loss, heldout_batches
from trainer.loop import TrainCfg, lr_at, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat


def fresh(seed, rung):
    torch.manual_seed(seed)
    model = TinyLM(rung.model).to("cuda")
    apply_qat(model, "token")
    return model


def train(model, steps, rung, seed, teacher=None, temp=2.0, alpha=0.5):
    cfg = TrainCfg(**{**rung.train.__dict__, "total_steps": steps, "device": "cuda"})
    opt = make_optimizer(model, cfg)
    shards = Shards("data/shards_wt2")
    gen = np.random.default_rng(seed)
    losses = []
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        x, y = shards.batch(cfg.batch_size, cfg.seq_len, gen)
        x, y = torch.from_numpy(x).cuda(), torch.from_numpy(y).cuda()
        if teacher is None:
            losses.append(train_step(model, opt, (x, y), cfg)["loss"])
            continue
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        with torch.no_grad():
            t_logits = teacher(x)
        hard = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))
        soft = F.kl_div(F.log_softmax(logits / temp, dim=-1), F.softmax(t_logits / temp, dim=-1),
                        reduction="batchmean") * temp ** 2
        loss = hard + alpha * soft
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
        opt.step()
        losses.append(hard.detach().item())
    return float(np.mean(losses[-50:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="small")
    ap.add_argument("--steps", type=int, default=1332, help="3 epochs of wt2 at the small rung")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--temp", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    enable_determinism()
    rung = get(args.rung)
    ev = heldout_batches("data/shards_wt2_valid", 8, rung.train.batch_size, rung.train.seq_len)
    print("%s, %d steps, temp %.1f alpha %.1f, %d seed(s)"
          % (args.rung, args.steps, args.temp, args.alpha, args.seeds), flush=True)

    results = {"hard": [], "soft": []}
    for seed in range(args.seeds):
        t0 = time.perf_counter()
        teacher = fresh(seed, rung)
        train(teacher, args.steps, rung, seed)
        teacher.eval()
        t_val = eval_loss(teacher, ev, "cuda")
        print("  seed %d teacher    val %.4f  (%3.0fs)" % (seed, t_val, time.perf_counter() - t0),
              flush=True)

        for arm in ("hard", "soft"):
            t = time.perf_counter()
            student = fresh(seed, rung)
            train(student, args.steps, rung, seed, teacher=None if arm == "hard" else teacher,
                  temp=args.temp, alpha=args.alpha)
            student.eval()
            results[arm].append(eval_loss(student, ev, "cuda"))
            print("  seed %d %-9s val %.4f  (%3.0fs)"
                  % (seed, arm, results[arm][-1], time.perf_counter() - t), flush=True)

    print("\nheld-out loss:", flush=True)
    for arm, v in results.items():
        print("  %-5s mean %.4f" % (arm, np.mean(v)), flush=True)
    if args.seeds > 1:
        d = np.array(results["hard"]) - np.array(results["soft"])
        print("  soft - hard: %+.4f (sd %.4f)" % (d.mean(), d.std(ddof=1)), flush=True)
    print("\nHeld-out loss only. Equal-size teacher: this finds whether soft targets help at all.",
          flush=True)


if __name__ == "__main__":
    main()
