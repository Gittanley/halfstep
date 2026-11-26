"""Refit the ternary codes themselves, at zero bytes.

`bench/fit_scales.py` moved the 45,568 per-row scales and bought 0.0158 nats for 0 bytes, because a
scale is a number the file already stores. The codes underneath those scales were never refitted: they
are whatever training left them as. A code is stored in 2 bits, so flipping one changes no byte of the
file -- the only question is whether the flips reduce held-out loss rather than memorise the batch they
were found on.

The move is a first-order one. With W_rj = gamma_r * c_rj and c in {-1, 0, 1}, moving one code by delta
changes the loss by g_rj * gamma_r * delta plus a quadratic term that the gradient cannot see. Measured
the hard way: applying the full first-order flip set (5 codes per row) sent the valid loss from 1.4703
to 9.3423 in one step, because gamma is large next to a late-training gradient. So each step is a
backtracking line search in the number of flips per row, and a step that cannot lower the loss on its
own batch is skipped instead of taken.

Control, because this is the same shape of instrument as the low-rank delta that overfitted above rank
8: `--random` flips the same number of codes with random signs. A fit that does not beat its own random
control is the batch showing through.

Gate: improvement against the file it started from on the 512-batch protocol, same as fit_scales,
GATE = -0.0010 nats.
"""

import argparse

import numpy as np
import torch

from bench.fit_scales import scalable
from bench.score import model_cfg
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed
from trainer.model import TinyLM

GATE = -0.0010
BATCH, SEQ = 8, 512


def ternary_codes(w):
    """(codes in {-1,0,1}, gamma per row) for a weight whose rows are gamma * codes.

    gamma is the row's LARGEST magnitude, not its mean: the artifact already folds the row mean,
    zeros included, into gamma, so mean|w| is that gamma times the fill fraction and dividing by it
    would round every code of a sparse row up against the clamp.
    """
    gamma = w.detach().abs().amax(dim=1, keepdim=True)
    code = (w.detach() / gamma.clamp_min(1e-12)).round().clamp_(-1, 1).to(torch.int8)
    return code, gamma


def ranked_flips(g, code):
    """Per row, every entry ordered by its first-order gain, as (delta, rank).

    g is dL/dW for the current weights, so the improving direction for entry j is -sign(g_j); a code
    already sitting at that sign cannot move further. rank is the entry's position in that order, so
    'the best k per row' is `rank < k`.
    """
    want = -torch.sign(g)
    room = (want != code).to(g.dtype)
    order = (g.abs() * room).flatten(1).argsort(dim=1, descending=True)
    delta = torch.zeros_like(code)
    delta.scatter_(1, order, (want * room).gather(1, order).to(code.dtype))
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(order.shape[1], device=order.device).expand_as(order))
    return delta, rank


def random_flips(code, k, gen):
    """The control: k codes per row, random entries, random signs."""
    key = torch.rand(code.shape, generator=gen, device=code.device)
    idx = key.topk(k, dim=1).indices
    sign = torch.randint(1, 3, (code.shape[0], k), generator=gen, device=code.device) * 2 - 3
    delta = torch.zeros_like(code)
    delta.scatter_(1, idx, sign.to(code.dtype))
    rank = torch.full(code.shape, code.shape[1], dtype=torch.long, device=code.device)
    rank.scatter_(1, idx, torch.arange(k, device=idx.device).expand_as(idx))
    return delta, rank


def set_weights(rows, gammas, book):
    for n, p in rows:
        p.data = gammas[n] * book[n].float()


def loss_of(model, xb, yb):
    out = model(xb)
    return model.loss(out, yb)


def batches_of(shard_dir, steps, batch=BATCH, seq=SEQ, seed=99):
    shards = Shards(shard_dir)
    gen = np.random.default_rng(seed)
    for _ in range(steps):
        yield shards.batch(batch, seq, gen)


def refit(model, train_dir, steps, frac, dev, random=False, seed=0, log_every=50, shrink=2):
    """Backtracking code steps; returns nothing, leaves the model holding the refitted codes."""
    rows = scalable(model)
    pairs = {n: ternary_codes(p) for n, p in rows}
    book = {n: c for n, (c, _) in pairs.items()}
    gammas = {n: g for n, (_, g) in pairs.items()}
    gen = torch.Generator(device=rows[0][1].device).manual_seed(seed)
    width = min(code.shape[1] for code in book.values())
    k0 = max(1, round(frac * width))
    kept = 0
    for step, (x, y) in enumerate(batches_of(train_dir, steps), start=1):
        xb = torch.as_tensor(np.asarray(x), device=dev)
        yb = torch.as_tensor(np.asarray(y), device=dev)
        set_weights(rows, gammas, book)
        base = float(loss_of(model, xb, yb).item())
        model.zero_grad(set_to_none=True)
        loss_of(model, xb, yb).backward()
        flips = {n: (random_flips(book[n], k0, gen) if random else ranked_flips(p.grad, book[n])) for n, p in rows}
        k, best, accepted = k0, base, None
        while k >= 1:
            trial = {}
            for n, p in rows:
                delta, rank = flips[n]
                trial[n] = (book[n] + delta * (rank < k).to(book[n].dtype)).clamp_(-1, 1)
                p.data = gammas[n] * trial[n].float()
            now = float(loss_of(model, xb, yb).item())
            if now < best - 1e-6:
                best, accepted = now, trial
                break
            k //= shrink
        if accepted:
            book.update(accepted)
            kept += 1
        else:
            set_weights(rows, gammas, book)
        if log_every and step % log_every == 0:
            print(f"step {step:5d}  batch {best:.4f}  kept {kept}/{step}", flush=True)
    set_weights(rows, gammas, book)


def main(argv=None):
    ap = argparse.ArgumentParser(description="refit ternary codes at zero bytes")
    ap.add_argument("--ckpt", default="model_ref_scales_d0.05_1500.npz")
    ap.add_argument("--train", default="data/shards_full")
    ap.add_argument("--valid", default="data/shards_valid")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--frac", type=float, default=0.004, help="max codes moved per row per step")
    ap.add_argument("--batches", type=int, default=512)
    ap.add_argument("--random", action="store_true", help="control: random flips, same count")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--log-every", type=int, default=25)
    a = ap.parse_args(argv)

    dev = torch.device(a.device if torch.cuda.is_available() else "cpu")
    cfg = model_cfg(a.ckpt, argparse.Namespace(layers=0, depth=0, share_attn=False, n_kv=0))
    model = TinyLM(cfg).to(dev)
    load_compressed(a.ckpt, model)
    valid = heldout_batches(a.valid, a.batches, BATCH, SEQ)
    before = eval_loss(model, valid, dev)

    refit(model, a.train, a.steps, a.frac, dev, random=a.random, log_every=a.log_every)
    after = eval_loss(model, valid, dev)
    tag = "random" if a.random else "grad"
    print(
        f"{tag} frac {a.frac} steps {a.steps}: val {before:.4f} -> {after:.4f} ({after - before:+.4f}) gate {GATE:+.4f}"
    )
    return 0 if after - before <= GATE else 1


if __name__ == "__main__":
    raise SystemExit(main())
