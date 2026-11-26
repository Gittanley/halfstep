"""A10: does output drift under a fixed relative weight perturbation separate a ternary-ready model
from an fp16 one?

Perturb every 2-D weight by `sigma` times its row RMS, run one forward, and measure how far the last
token's logits and NLL move. A model trained on ternary weights is expected to drift less than an fp16
checkpoint at the same relative move; if it does not, the diagnostic is invalid.
"""

from __future__ import annotations

import argparse

import torch

from bench.hfmodel import NeoX
from bench.score import model_cfg
from trainer.export import load_compressed
from trainer.model import TinyLM

SIGMAS = (0.002, 0.005, 0.010, 0.020, 0.050, 0.100, 0.200, 0.400)
GATE_RATIO = 0.3


def perturbable(params: list[torch.Tensor]) -> list[torch.Tensor]:
    return [p for p in params if p.dim() == 2 and min(p.shape) > 1]


def noise_(params: list[torch.Tensor], sigma: float, gen: torch.Generator) -> list[torch.Tensor]:
    """Add sigma * row-RMS * N(0,1) to each matrix row; returns the applied noise for undo."""
    news = []
    for p in params:
        rms = p.detach().float().pow(2).mean(dim=1, keepdim=True).sqrt()
        n = torch.randn(p.shape, generator=gen, device=p.device).to(p.dtype) * rms * sigma
        p.data.add_(n)
        news.append(n)
    return news


def measure(forward, params, idx, sigmas=SIGMAS, seeds=3) -> list[tuple[float, float, float]]:
    """(sigma, rel logit drift, dNLL / base NLL) averaged over seeds, last token only."""
    with torch.no_grad():
        base = forward(idx)[:, -1]
        base_ce = -torch.log_softmax(base, -1).mean()
    rows = []
    for sigma in sigmas:
        d_logit, d_ce = [], []
        for s in range(seeds):
            gen = torch.Generator(device=params[0].device).manual_seed(1000 + s)
            applied = noise_(params, sigma, gen)
            with torch.no_grad():
                out = forward(idx)[:, -1]
                ce = -torch.log_softmax(out, -1).mean()
            for p, n in zip(params, applied, strict=True):
                p.data.sub_(n)
            d_logit.append(float((out - base).norm() / base.norm()))
            d_ce.append(float((ce - base_ce) / base_ce))
        rows.append((sigma, sum(d_logit) / len(d_logit), sum(d_ce) / len(d_ce)))
    return rows


def shipped(dev="cuda", ctx=256, vocab_seed=7):
    art = "model_ref_codes.npz"
    cfg = model_cfg(art, argparse.Namespace(layers=0, depth=0, share_attn=False, n_kv=0))
    model = TinyLM(cfg).to(dev).eval()
    load_compressed(art, model)
    gen = torch.Generator().manual_seed(vocab_seed)
    idx = torch.randint(0, cfg.vocab, (2, ctx), generator=gen).to(dev)
    params = perturbable([p for n, p in model.named_parameters() if "emb" not in n and "pos" not in n])
    return model, params, idx


def pythia(ctx=256, vocab_seed=7):
    model = NeoX("data/hf/pythia-160m", dtype=torch.float32, device="cpu")
    model.grab = None  # the calibration hook is off unless bench/pythia_obs.py sets it
    gen = torch.Generator().manual_seed(vocab_seed)
    idx = torch.randint(0, model.c["vocab_size"], (2, ctx), generator=gen)
    params = perturbable([v for k, v in model.w.items() if "embed" not in k and "layernorm" not in k])
    return model, params, idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sigmas", default="", help="comma list, relative row-RMS noise")
    args = ap.parse_args()

    sigmas = tuple(float(s) for s in args.sigmas.split(",")) if args.sigmas else SIGMAS
    model_s, ps, idx_s = shipped(args.device, args.ctx)
    rows_s = measure(model_s, ps, idx_s, sigmas)
    model_p, pp, idx_p = pythia(args.ctx)
    rows_p = measure(model_p.forward, pp, idx_p, sigmas)

    print(f"{'sigma':>7} {'shipped drift':>14} {'pythia drift':>13} {'ratio':>7}")
    for (s, dl_s, _), (_, dl_p, _) in zip(rows_s, rows_p, strict=True):
        print(f"{s:7.3f} {dl_s:14.5f} {dl_p:13.5f} {dl_s / dl_p:7.3f}")
    print("dNLL / base NLL, last position:")
    for (s, _, ce_s), (_, _, ce_p) in zip(rows_s, rows_p, strict=True):
        print(f"{s:7.3f} {ce_s:14.5f} {ce_p:13.5f} {ce_s / ce_p:7.3f}")
    worst = max(dl_s / dl_p for (_, dl_s, _), (_, dl_p, _) in zip(rows_s, rows_p, strict=True))
    print(f"GATE worst ratio <= {GATE_RATIO}: {'PASS' if worst <= GATE_RATIO else 'FAIL'} ({worst:.3f})")


if __name__ == "__main__":
    main()
