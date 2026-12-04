"""A ternary model that generates 9 mm gunshots, trained on the stack we already measured.

The corpus is mu-law samples at 8 kHz, so the model is a token model with a 256-token vocabulary and the
whole existing training path applies unchanged. Currency: bits/sample. To beat: an order-16 linear predictor
on the same samples reads 7.33 bits/sample, the mu-law entropy is 6.65, and raw 8-bit mu-law is 8.00.

    python -m zoo.audio_model --arm ternary --steps 60          # does the path run at all
    python -m zoo.audio_model --arm ternary --steps 4000        # the run worth quoting
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from trainer.data import Shards
from trainer.model import ModelCfg, TinyLM
from trainer.qat import apply_qat

TRAIN = "data/shards_gun9mm"
VALID = "data/shards_gun9mm_valid"
BASELINE_LPC16 = 7.33


def build(d: int = 192, layers: int = 4, ctx: int = 512) -> TinyLM:
    # alibi, so a longer context costs no parameters: text wants context, and the compression lane is
    # scored on total bytes, of which the weights are part.
    cfg = ModelCfg(vocab=256, ctx=ctx, d=d, layers=layers, heads=4, ffn=3 * d // 2, norm="rms", pos_enc="alibi")
    return TinyLM(cfg)


def batches(view: Shards, bs: int, seq: int, gen: np.random.Generator, dev: str):
    x, y = view.batch(bs, seq, gen)
    return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)


def evaluate(model: TinyLM, view: Shards, bs: int, seq: int, steps: int, dev: str, seed: int = 0) -> float:
    """Mean cross-entropy in bits/sample over `steps` batches. Query: a token IS a sample here."""
    gen = np.random.default_rng(seed)
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for _ in range(steps):
            x, y = batches(view, bs, seq, gen, dev)
            total += F.cross_entropy(model(x).reshape(-1, model.cfg.vocab), y.reshape(-1)).item() * y.numel()
            n += y.numel()
    model.train()
    return total / n / math.log(2.0)  # nats/token -> bits/sample


def generate(model: TinyLM, prompt: np.ndarray, n_new: int, dev: str, top_k: int = 8, seed: int = 0) -> np.ndarray:
    """Autoregressive sampling. Must run under no_grad: with grad on, 12k steps of graph held 10 GiB."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = list(int(t) for t in prompt)
    x = torch.tensor([out], dtype=torch.long, device=dev)
    with torch.no_grad():
        logits, past = model.forward_cached(x, None, 0)
        for _ in range(n_new):
            step = logits[0, -1]
            if top_k:
                keep = torch.topk(step, top_k).indices
                p = torch.softmax(step[keep], -1)
                pick = int(keep[torch.multinomial(p, 1, generator=gen)])
            else:
                pick = int(torch.argmax(step))
            out.append(pick)
            logits, past = model.forward_cached(torch.tensor([[pick]], device=dev), past, len(out) - 1)
    return np.array(out, np.int64)


def mu_law_decode(tokens: np.ndarray, bits: int = 8, mu: float = 255.0) -> np.ndarray:
    half = 2 ** (bits - 1) - 1
    y = (tokens.astype(np.float32) - half) / half
    return np.sign(y) * ((1.0 + mu) ** np.abs(y) - 1.0) / mu


def spectrum(x: np.ndarray, n_fft: int = 256) -> np.ndarray:
    """Mean log magnitude spectrum, the shape a listener hears rather than the samples."""
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    win = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[:: n_fft // 2]
    mag = np.abs(np.fft.rfft(frames * win, axis=1))
    return 20 * np.log10(np.maximum(mag.mean(axis=0), 1e-4))


def lsd_db(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((spectrum(a) - spectrum(b)) ** 2)))


def fit(model: TinyLM, train: Shards, args, dev: str) -> None:
    """OneCycle AdamW on mu-law windows. Samples per second is the honest throughput here."""
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr * 3, total_steps=max(2, args.steps), pct_start=0.1)
    gen = np.random.default_rng(args.seed)
    t0 = time.time()
    for i in range(args.steps):
        x, y = batches(train, args.batch, args.seq, gen, dev)
        loss = F.cross_entropy(model(x).reshape(-1, model.cfg.vocab), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if (i + 1) % max(1, args.steps // 10) == 0:
            el = time.time() - t0
            print(
                f"step {i + 1:5d}/{args.steps} loss {loss.item():.4f} "
                f"({loss.item() / math.log(2.0):.2f} bits/sample) {el:5.1f}s "
                f"{args.batch * args.seq * (i + 1) / el / 1000:.1f}k samples/s"
            )



def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ternary gunshot generator")
    ap.add_argument("--arm", choices=("ternary", "fp32"), default="ternary")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--d", type=int, default=192)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0, help="generate this many shots and score them")
    ap.add_argument("--data", default=TRAIN)
    ap.add_argument("--valid", default=VALID)
    ap.add_argument("--out", default="_tmp/gun_gen")
    ap.add_argument("--save", default="", help="checkpoint path; training is skipped when --load is given")
    ap.add_argument("--load", default="")
    args = ap.parse_args(argv)

    dev = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    torch.manual_seed(args.seed)
    model = build(args.d, args.layers, args.ctx).to(dev)
    n_lin = apply_qat(model) if args.arm == "ternary" else 0
    params = sum(p.numel() for p in model.parameters())
    print(f"arm {args.arm}: {params:,} params, {n_lin} ternary layers, d {args.d}, {args.layers} blocks")

    if args.load:  # sampling a trained arm must not pay for the training again
        blob = torch.load(args.load, map_location=dev, weights_only=True)
        model.load_state_dict(blob["state"])
        args.steps = 0
        print(f"loaded {args.load} ({blob['arm']}, {blob['params']:,} params)")
    train, valid = Shards(args.data, cache=True), Shards(args.valid, cache=True)
    fit(model, train, args, dev)

    b_tr = evaluate(model, train, args.batch, args.seq, 8, dev)
    b_va = evaluate(model, valid, args.batch, args.seq, 16, dev)
    print(
        f"held-out {b_va:.3f} bits/sample (train {b_tr:.3f}); "
        f"linear predictability is {b_va - BASELINE_LPC16:+.2f} bits vs order-16 LPC"
    )
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "arm": args.arm, "params": params}, args.save)
        print(f"saved {args.save}")
    if args.sample:
        model.eval()
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        quiet = np.full(32, 128, np.int64)  # mu-law zero: the model starts from silence, as a shot does
        real = Shards(VALID).shard(0)[:12000].astype(np.int64)
        scores = []
        for k in range(args.sample):
            tok = generate(model, quiet, 12000, dev, seed=k)
            wav = mu_law_decode(tok[32:])
            np.save(out / f"gen{k}.npy", wav)
            scores.append(lsd_db(wav, mu_law_decode(real)))
        print(
            f"generated {args.sample} shots into {out}: log-spectral distance to a held-out shot "
            f"{np.mean(scores):.1f} dB (a resampled real shot vs another real shot is the floor)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
