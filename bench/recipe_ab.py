"""Task Y7: does the 1.44-loss gap survive the reference recipe?

Task Z measured integer wgrad 1.44 loss behind float wgrad, and that gap justified +90% epoch time.
Task Y6 then found the reference BitNet recipe uses a higher peak LR, warmup, and a mid-run decay -
none of which this loop had. So the gap may be the optimiser, not the quantisation.

Arms differ only in dw_mode and in peak LR. Everything else is shared: same batches, same seed, same
schedule shape, same clipping. Each arm is run at its own best peak LR, because comparing them at one
shared LR would measure tuning.

Run: python -m bench.recipe_ab
"""
import numpy as np

from trainer.data import Shards
from trainer.intmlp import AdamW, IntMLP, clip_grad, lr_schedule

STEPS = 600
DECAY_AT = 400
WARMUP = 40
BATCH, SEQ = 8, 64


def batches(n, seed=0, path="data/shards_probe"):
    shards = Shards(path)
    gen = np.random.default_rng(seed)
    return [(x.astype(np.int64), y.astype(np.int64)) for x, y in
            (shards.batch(BATCH, SEQ, gen) for _ in range(n))]


def run(dw_mode, peak, data, seed=0):
    model = IntMLP(8192, 64, seed=seed, dw_mode=dw_mode)
    opt = AdamW(model.params, lr=peak)
    sched = lr_schedule(peak, warmup=WARMUP, decay_at=DECAY_AT)
    hist = []
    for step, (x, y) in enumerate(data):
        opt.set_lr(sched(step))
        hist.append(model.loss_and_grad(x, y))
        clip_grad(model.params, max_norm=1.0)
        opt.step()
        model.after_step()
    return hist


def main():
    data = batches(STEPS)
    print("%d steps, warmup %d, decay at %d, %d x %d tokens"
          % (STEPS, WARMUP, DECAY_AT, BATCH, SEQ))
    print("%-6s %-8s %-9s %-9s %-9s" % ("dw", "peak lr", "pre-decay", "post-decay", "last-50"))
    rows = {}
    for mode in ("int", "float"):
        for peak in (3e-3, 1e-2, 3e-2):
            hist = run(mode, peak, data)
            pre = float(np.mean(hist[DECAY_AT - 50:DECAY_AT]))
            post = float(np.mean(hist[DECAY_AT:]))
            last = float(np.mean(hist[-50:]))
            rows[(mode, peak)] = last
            print("%-6s %-8.0e %-9.4f %-9.4f %-9.4f" % (mode, peak, pre, post, last))
    best = {m: min(v for (mm, _), v in rows.items() if mm == m) for m in ("int", "float")}
    print("\nbest: int %.4f, float %.4f, gap %+.4f" % (best["int"], best["float"],
                                                       best["int"] - best["float"]))
    print("(previous flat-schedule gap was +1.44)")


if __name__ == "__main__":
    main()
