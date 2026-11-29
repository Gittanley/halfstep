"""T11.5: fit the deployed scales with every code held fixed.

The shipped file is ternary codes plus one scale per row for the blocks, and an int8 (or mixed) table
plus one scale per row for the embedding and the positions. Post-hoc *re-quantisation* is closed:
eight independent attempts lost nats. What nobody tried is the narrowest possible repair - keep every
code exactly as shipped and move only the scales:

    45,568 block gammas + 8,704 table row scales = 54,272 numbers of 29.6M parameters.

The gradient of a row scale is exact and costs one dot product per row, because `W = s[:, None] * base`
is linear in `s`:

    dL/ds_r = sum_j (dL/dW_rj) * base_rj

so nothing has to be re-derived and no extra optimiser state is kept. Gate, declared before the run:
the valid loss at the 512-batch protocol must fall by more than 0.0010 nats, else post-hoc repair of
the shipped artifact is closed and the codes are final.

Run: python -u -m bench.fit_scales                    (200 steps, then the 512-batch score)
     python -u -m bench.fit_scales --steps 20 --batches 32   (dry: does it move at all)
"""

import argparse
import time

import numpy as np
import torch

from trainer.configs import get
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM

BATCH, SEQ = 8, 512
TABLES = ("emb.weight", "pos.weight")
GATE = -0.0010


def scalable(model):
    """Every weight the artifact stores as codes x one scale per row: the blocks and the two tables."""
    out = []
    for name, p in model.named_parameters():
        if p.dim() == 2 and (name in TABLES or name.startswith("blocks.")):
            out.append((name, p))
    if not out:
        raise ValueError("no scalable weights found; is this a compressed checkpoint?")
    return out


def rows(model):
    return sum(p.shape[0] for _, p in scalable(model))


def jitter(model, amp, seed=0):
    """A control for the coherence check: perturb every row scale by +-amp and change nothing else.

    Greedy decoding is chaotic, so a decoder-quality metric has to be shown to react to a perturbation
    that cannot possibly improve the model before its reaction to a fitted one is believed.
    """
    gen = np.random.default_rng(seed)
    out = []
    for name, p in scalable(model):
        s = 1.0 + amp * gen.uniform(-1.0, 1.0, p.shape[0])
        out.append((name, s.astype(np.float32)))
    return out


def patch_npz(src, dst, scales_by_name):
    """Write `dst` as `src` with every stored scale multiplied by its fitted value.

    The shipped file stores a table's scale rows in one array per precision (`emb.weight|scale` holds
    the 4-bit rows, `emb.weight.hi|scale` the 8-bit ones), so a table row scale has to be split by
    `meta_emb_hi` rather than written back whole. Byte layout, dtypes and compression are untouched:
    only the numbers move, so a repair that works costs no size.
    """
    z = np.load(src)
    arrays = {k: z[k] for k in z.files}
    hi = (
        np.zeros(arrays["emb.weight|scale"].shape[0] + arrays["emb.weight.hi|scale"].shape[0], dtype=bool)
        if ("emb.weight.hi|scale" in arrays)
        else None
    )
    if hi is not None:
        hi[arrays["meta_emb_hi"].astype(np.int64)] = True
    for name, s in scales_by_name:
        if name.startswith("blocks."):
            key = name + "|gamma"
            if key not in arrays:
                continue
            arrays[key] = (arrays[key] * s).astype(np.float32)
        else:
            key = name + "|scale"
            if key not in arrays:
                continue
            if name == "emb.weight" and hi is not None:
                arrays["emb.weight|scale"] = (arrays["emb.weight|scale"] * s[~hi, None]).astype(np.float32)
                arrays["emb.weight.hi|scale"] = (arrays["emb.weight.hi|scale"] * s[hi, None]).astype(np.float32)
            else:
                arrays[key] = (arrays[key] * s[:, None]).astype(np.float32)
    np.savez_compressed(dst, **arrays)
    return dst


def fit(model, train, steps, lr, dev, log_every=20, batch=BATCH, seq=SEQ, max_drift=0.0):
    """One Adam step per row scale. The codes never move, so `W` stays on the shipped manifold."""
    pairs = [(p, p.data.clone()) for _, p in scalable(model)]
    scales = [torch.ones(base.shape[0], device=dev, requires_grad=True) for _, base in pairs]
    opt = torch.optim.Adam(scales, lr=lr)
    shards = Shards(train)
    gen = np.random.default_rng(0)
    curve = []
    for i in range(steps):
        x, y = shards.batch(batch, seq, gen)
        x = torch.as_tensor(x, device=dev)
        y = torch.as_tensor(y, device=dev)
        with torch.no_grad():  # the weight IS the parameterisation; autograd only sees the scales
            for (p, base), s in zip(pairs, scales, strict=True):
                p.copy_(s[:, None] * base)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(model(x), y)
        loss.backward()
        for (p, base), s in zip(pairs, scales, strict=True):
            s.grad = (p.grad * base).sum(1)
            p.grad = None
        opt.step()
        if max_drift:
            # A free fit sharpens the logits: +0.011 nats and a greedier, loopier decoder. A band round
            # unity keeps the repair honest - it can rebalance rows, not raise the model's confidence.
            with torch.no_grad():
                for s in scales:
                    s.clamp_(1.0 - max_drift, 1.0 + max_drift)
        curve.append(float(loss.detach()))
        if log_every and (i + 1) % log_every == 0:
            gross_so_far = max(float(s.detach().abs().max()) for s in scales)
            print(
                "  step %4d loss %.4f gross %+.5f" % (i + 1, curve[-1], gross_so_far),
                flush=True,
            )
    with torch.no_grad():
        for (p, base), s in zip(pairs, scales, strict=True):
            p.copy_(s[:, None] * base)
    gross = [float(s.detach().abs().max()) for s in scales]
    names = [n for n, _ in scalable(model)]
    return curve, gross, [(n, s.detach().cpu().numpy()) for n, s in zip(names, scales, strict=True)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="model_ref_codes.npz")
    ap.add_argument("--train", default="data/shards_full")
    ap.add_argument("--valid", default="data/shards_valid")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batches", type=int, default=512, help="valid batches; 512 = 2.1M tokens")
    ap.add_argument("--max-drift", type=float, default=0.0, help="clamp every row scale to 1 +- this")
    ap.add_argument("--jitter", type=float, default=0.0, help="control: perturb scales by +-this, no training")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="", help="empty = cuda when it is free; pass cpu to stay off the GPU lane")
    ap.add_argument(
        "--patch",
        action="store_true",
        help="write --out as --ckpt with only the scale arrays replaced, so the file size does not move",
    )
    args = ap.parse_args(argv)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = TinyLM(read_cfg(args.ckpt) or get("reference").model)
    load_compressed(args.ckpt, model)
    model.to(dev).eval()
    valid = heldout_batches(args.valid, args.batches, BATCH, SEQ)
    print("%s  %d row scales over %d parameters" % (args.ckpt, rows(model), sum(p.numel() for p in model.parameters())))
    if args.jitter:
        patch_npz(args.ckpt, args.out, jitter(model, args.jitter))
        print("wrote %s (jitter %.3f control, no training)" % (args.out, args.jitter))
        return 0
    base = eval_loss(model, valid, dev)
    print("before %.4f nats" % base, flush=True)

    t0 = time.perf_counter()
    model.train()
    curve, gross, fitted = fit(model, args.train, args.steps, args.lr, dev, max_drift=args.max_drift)
    dt = time.perf_counter() - t0
    model.eval()
    after = eval_loss(model, valid, dev)
    print(
        "train loss %.4f -> %.4f over %d steps in %.0f s (max |scale| %.4f)"
        % (curve[0], curve[-1], args.steps, dt, max(gross))
    )
    print(
        "VERDICT after %.4f nats  delta %+.4f  gate %+.4f  %s"
        % (after, after - base, GATE, "PASS" if after - base <= GATE else "FAIL")
    )
    if args.out and args.patch:
        patch_npz(args.ckpt, args.out, fitted)
        print("wrote %s (patched in place: same layout, no new bytes)" % args.out)
    elif args.out:
        from trainer.export import save_compressed  # noqa: PLC0415

        save_compressed(model, args.out)
        print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
