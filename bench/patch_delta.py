"""T11.6: the last untried post-hoc repair - a low-rank additive delta on the shipped codes.

Post-hoc *codes* are closed: eight independent attempts lost nats, and a solver on the error-feedback
bound caps at 1.3x PPL. Post-hoc *row scales* are not: refitting the 45,568 block gammas and the table
row steps is measured at -0.0158 nats for zero bytes (bench/fit_scales.py). What nobody tried is adding
a small dense correction the codes cannot express:

    W_eff = gamma_r * code_rj + (A B)_rj        A: rows x r,  B: r x cols

A and B are stored as int8 with one scale per tensor, so the patch costs r*(rows+cols) bytes and is
applied at load time (trainer/export.py::load_compressed). This is the one slot left where bytes can
buy nats, and the gate is the free repair, not the baseline:

    gate: the patched file must beat the fitted-scale file on the 512-batch protocol by > 0.0010 nats

Run: python -u -m bench.patch_delta --rank 8 --steps 400
     python -u -m bench.patch_delta --rank 8 --steps 20 --batches 32 --device cpu   (dry)
"""

import argparse
import dataclasses
import time

import numpy as np
import torch

from tools.mem import check
from trainer.configs import get
from trainer.data import Shards
from trainer.eval import eval_loss, heldout_batches
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM

BATCH, SEQ = 8, 512
GATE = -0.0010


def targets(model, only="blocks"):
    """The 2-D weights a patch is fitted on. The tables are arbitrary precision, so they are a
    different slot from the block codes and are fitted separately."""
    names = ("emb.weight", "pos.weight")
    if only == "tables":
        return [(n, p) for n, p in model.named_parameters() if n in names]
    return [(n, p) for n, p in model.named_parameters() if p.ndim == 2 and n.startswith("blocks.")]


def fit(model, train, steps, lr, rank, dev, log_every=20, batch=BATCH, seq=SEQ, only="blocks"):
    """One Adam step per factor pair. The codes never move; only the correction is trained."""
    pairs = [(n, p, p.data.clone()) for n, p in targets(model, only)]
    gens = {}
    for name, p, _ in pairs:
        rows, cols = p.shape
        a = torch.randn(rows, rank, device=dev) * (1.0 / rows**0.5)
        gens[name] = (a.requires_grad_(), torch.zeros(rank, cols, device=dev, requires_grad=True))
    opt = torch.optim.Adam([t for pair in gens.values() for t in pair], lr=lr)
    shards = Shards(train)
    rng = np.random.default_rng(0)
    curve = []
    for i in range(steps):
        x, y = shards.batch(batch, seq, rng)
        x = torch.as_tensor(x, device=dev)
        y = torch.as_tensor(y, device=dev)
        with torch.no_grad():
            for name, p, base in pairs:
                a, b = gens[name]
                p.copy_(base + a @ b)
        opt.zero_grad(set_to_none=True)
        loss = model.loss(model(x), y)
        loss.backward()
        for name, p, _ in pairs:
            a, b = gens[name]
            g = p.grad
            a.grad = g @ b.detach().T
            b.grad = a.detach().T @ g
            p.grad = None
        opt.step()
        curve.append(float(loss.detach()))
        if log_every and (i + 1) % log_every == 0:
            gross = max(float((a @ b).detach().abs().max()) for a, b in gens.values())
            print("  step %4d loss %.4f max |delta| %.5f" % (i + 1, curve[-1], gross), flush=True)
    out = {}
    with torch.no_grad():
        for name, p, base in pairs:
            a, b = gens[name]
            p.copy_(base + a @ b)
            out[name] = (a.detach().cpu().numpy(), b.detach().cpu().numpy())
    return curve, out


def quantise(factors):
    """int8 per tensor plus a scale. One scale per factor because a shared one loses small tensors."""
    packed = {}
    for name, (a, b) in factors.items():
        sa = float(np.abs(a).max()) / 127.0 or 1.0
        sb = float(np.abs(b).max()) / 127.0 or 1.0
        packed[name] = (
            np.clip(np.round(a / sa), -127, 127).astype(np.int8),
            np.clip(np.round(b / sb), -127, 127).astype(np.int8),
            np.float32(sa * sb),
        )
    return packed


def write(src, dst, packed):
    """Copies the shipped arrays and adds the factors, so nothing else in the file moves."""
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    for name, (a, b, scale) in packed.items():
        arrays[name + "|a"] = a
        arrays[name + "|b"] = b
        arrays[name + "|dscale"] = np.array(scale, dtype=np.float32)
    np.savez_compressed(dst, **arrays)
    return dst


def control_file(src, dst, seed=0):
    """Magnitude-matched null: the same int8 factors with the fit replaced by noise of the same std.

    Same bytes, same shapes, same value scale. Without this, a gain could be the int8 patch acting as a
    random perturbation that happens to help, which the fit then gets credit for.
    """
    with np.load(src, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    rng = np.random.default_rng(seed)
    for k, w in list(arrays.items()):
        if k.endswith("|a") or k.endswith("|b"):
            arrays[k] = np.clip(np.round(rng.normal(0.0, w.std() or 1.0, w.shape)), -127, 127).astype(np.int8)
    np.savez_compressed(dst, **arrays)
    return dst


def nll_at_temps(model, valid, dev, temps, batches=64):
    """Mean NLL with the logits scaled by 1/T, so a gain from global sharpening is separated from a gain."""
    out = []
    with torch.no_grad():
        for t in temps:
            tot, n = 0.0, 0
            for xb, yb in valid[:batches]:
                xi = torch.as_tensor(xb, device=dev)
                yi = torch.as_tensor(yb, device=dev)
                lo = model(xi) / t
                tot += float(
                    torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), yi.reshape(-1), reduction="sum")
                )
                n += yi.numel()
            out.append(tot / n)
    return out


def model_for(path, args, dev):
    cfg = read_cfg(path) or get("reference").model
    if args.layers or args.depth or args.share_attn or args.n_kv:
        cfg = dataclasses.replace(
            cfg,
            layers=args.layers or cfg.layers,
            depth=args.depth or cfg.depth,
            share_attn=args.share_attn or cfg.share_attn,
            n_kv=args.n_kv or cfg.n_kv,
        )
    model = TinyLM(cfg)
    load_compressed(path, model)
    return model.to(dev).eval()


def run_check(args, dev, valid, base, model):
    """The two controls T11.6 was missing: a magnitude-matched null, and a temperature sweep."""
    patched = model_for(args.out, args, dev)
    ctl = control_file(args.out, args.out.replace(".npz", ".ctl.npz"))
    broke = model_for(ctl, args, dev)
    ctl_score = eval_loss(broke, valid, dev)
    del broke
    temps = [float(v) for v in args.temps.split(",")]
    a_t = nll_at_temps(model, valid, dev, temps)
    b_t = nll_at_temps(patched, valid, dev, temps)
    b_score = eval_loss(patched, valid, dev)
    print("temps     " + "  ".join("T=%.2f" % t for t in temps))
    print("base      " + "  ".join("%.4f" % v for v in a_t))
    print("patched   " + "  ".join("%.4f" % v for v in b_t))
    print("base %.4f  patched %.4f  control %.4f nats" % (base, b_score, ctl_score))
    print(
        "VERDICT fitted %+.4f  control %+.4f  %s"
        % (
            b_score - base,
            ctl_score - base,
            "PASS" if ctl_score > base else "FAIL - noise moves it too",
        )
    )
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="model_ref_scales_d0.05_1500.npz")
    ap.add_argument("--train", default="data/shards_full")
    ap.add_argument("--valid", default="data/shards_valid")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batches", type=int, default=512)
    ap.add_argument("--out", default="model_ref_delta.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--share-attn", action="store_true")
    ap.add_argument("--n-kv", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="controls only: no fitting, score banked files")
    ap.add_argument("--temps", default="0.95,1.0,1.05,1.1")
    ap.add_argument("--only", default="blocks", choices=("blocks", "tables"))
    args = ap.parse_args(argv)

    # Measured 3.4 GB of commit for a 400-step rank-2 fit at 32 batches; price it before allocating the batches.
    check(1200.0 + 40.0 * args.batches, "patch_delta --batches %d" % args.batches)
    dev = torch.device(args.device)
    valid = heldout_batches(args.valid, args.batches, BATCH, SEQ)
    model = model_for(args.artifact, args, dev)
    base = eval_loss(model, valid, dev)
    count = sum(p.numel() for _, p in targets(model, args.only))
    mib = args.rank * sum(p.shape[0] + p.shape[1] + 4 for _, p in targets(model, args.only)) / 2**20
    print(
        "%s: before %.4f nats, rank %d on %d block weights (%.1fM parameters, patch <= %.2f MiB)"
        % (
            args.artifact,
            base,
            args.rank,
            len(targets(model, args.only)),
            count / 1e6,
            mib,
        )
    )

    if args.check:
        return run_check(args, dev, valid, base, model)

    t0 = time.perf_counter()
    model.train()
    curve, factors = fit(model, args.train, args.steps, args.lr, args.rank, dev, only=args.only)
    dt = time.perf_counter() - t0
    model.eval()
    packed = quantise(factors)
    write(args.artifact, args.out, packed)
    del model
    back = model_for(args.out, args, dev)
    scored = eval_loss(back, valid, dev)
    used = sum(a.size + b.size + 4 for a, b, _ in packed.values()) / 2**20
    print(
        "fit %.4f -> %.4f nats in %.0f s; packed patch %.3f MiB; reloaded file scores %.4f"
        % (curve[0], curve[-1], dt, used, scored)
    )
    delta = scored - base
    print(
        "VERDICT patched %.4f nats  delta %+.4f  gate %+.4f (must beat the free scale refit)  %s"
        % (scored, delta, GATE, "PASS" if delta <= GATE else "FAIL")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
