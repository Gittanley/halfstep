"""Is the online-softmax running max removable? Integer scores have a bound you can compute first.

Flash attention keeps a running row max because fp32 scores have no known range: every tile costs a
compare, a select and a rescale of the accumulator. Quantised scores do have a range. With q, k in
int8 and per-token scales, the exact int32 score obeys

    s = sum_i q_i k_i <= ||q||_2 * ||k||_2            (Cauchy-Schwarz, both norms known up front)

so the static shift B = ||q||_2 * max_col ||k||_2 * (scale_q * scale_k) / sqrt(hd) bounds every logit in
the row before the first MAC runs. A static shift is mathematically identical to the max shift; it only
fails if the exponent range needed, D = (B - max) / ln 2, exceeds fp32's ~126 binades, or if rounding in
sum-of-exp loses mass.

This measures D on real activations, and does the same check for the cross-entropy logits, whose bound is
||x|| * max_row ||w||. Output is the admissibility verdict per layer; nothing is trained.
"""

from __future__ import annotations

import numpy as np
import torch

from trainer.configs import get
from trainer.loop import load_ckpt
from trainer.model import TinyLM
from trainer.quant import quantize_acts

CKPT = "ck2.pt"
BLOCKS = (0, 3, 7)
BATCHES = 2
LOG2E = 1.4426950408889634


def _load() -> TinyLM:
    model = TinyLM(get("reference").model)
    load_ckpt(CKPT, model)
    model.eval()
    return model


def _tokens(n: int, seq: int) -> torch.Tensor:
    from trainer.data import Shards  # noqa: PLC0415
    from trainer.sources import ShardSource  # noqa: PLC0415

    return ShardSource(Shards("data/shards_valid"), seed=7).next_batch(n, seq)[0]


def _shift_stats(s_int: np.ndarray, qi: np.ndarray, ki: np.ndarray, sq: np.ndarray, sk: np.ndarray, hd: int):
    """Per-row (bound - max) in log2 binades, and whether a static shift keeps the softmax mass."""
    # (B, H, T, T) int32 exact scores -> logits
    scale = (sq * sk)[..., None] / np.sqrt(hd)  # (B, H, T, 1) broadcast over the key axis
    logits = s_int.astype(np.float64) * scale
    mx = logits.max(axis=-1, keepdims=True)
    qn = np.sqrt((qi.astype(np.float64) ** 2).sum(axis=-1))  # (B, H, T)
    kn = np.sqrt((ki.astype(np.float64) ** 2).sum(axis=-1)) * sk  # (B, H, T)
    kn_max = kn.max(axis=-1)  # (B, H) bound over the keys of the whole batch
    bound = qn * sq * kn_max[:, :, None] / np.sqrt(hd)  # (B, H, T)
    d_bin = (bound - mx[..., 0]) * LOG2E
    # mass kept by the static shift: exact in fp64 unless the denominator underflows
    p_static = np.exp(logits - bound[..., None])
    mass = p_static.sum(axis=-1)
    return d_bin.ravel(), mass


def _report(tag: str, d_bin: np.ndarray, mass: np.ndarray) -> None:
    print(
        f"  {tag:<18} D binades: median {np.median(d_bin):6.2f}  p99 {np.percentile(d_bin, 99):6.2f}"
        f"  max {d_bin.max():7.2f}  rows over 80: {int((d_bin > 80).sum()):6d}"
        f"  over 120: {int((d_bin > 120).sum()):5d}  zero mass: {int((mass == 0).sum())}"
    )


def _attn(model: TinyLM, tok: torch.Tensor) -> None:
    caps: list[torch.Tensor] = []
    hooks = [blk.register_forward_pre_hook(lambda _m, a: caps.append(a[0].detach()))
             for blk in (model.blocks[i] for i in BLOCKS)]
    model(tok)
    for h in hooks:
        h.remove()
    print("attention score bound (exact int32, per-token per-head int8 scales)")
    for i, x in zip(BLOCKS, caps, strict=True):
        blk = model.blocks[i]
        with torch.no_grad():
            q, k, _ = blk._qkv(x)
        b, h, t, hd = q.shape
        qa = q.transpose(1, 2).reshape(-1, hd).float().cpu().numpy()
        ka = k.transpose(1, 2).reshape(-1, hd).float().cpu().numpy()
        qi, sq = quantize_acts(qa)
        ki, sk = quantize_acts(ka)
        qi = qi.reshape(b, h, t, hd)
        ki = ki.reshape(b, h, t, hd)
        s_int = np.einsum("bhtd,bhsd->bhts", qi.astype(np.int32), ki.astype(np.int32))
        d_bin, mass = _shift_stats(s_int, qi, ki, sq.reshape(b, h, t), sk.reshape(b, h, t), hd)
        _report(f"block {i}", d_bin, mass)


def _ce(model: TinyLM, tok: torch.Tensor) -> None:
    caps: list[torch.Tensor] = []
    hook = model.lnf.register_forward_hook(lambda _m, _a, out: caps.append(out.detach()))
    model(tok)
    hook.remove()
    x = caps[0]
    w = model.emb.weight.detach().float().cpu().numpy()  # tied head
    xa = x.reshape(-1, x.shape[-1]).float().cpu().numpy()
    xi, sx = quantize_acts(xa)
    wi, sw = quantize_acts(w)  # per-row absmax, the same rule the int8 head would use
    wn = np.sqrt((wi.astype(np.float64) ** 2).sum(axis=1)) * sw
    xn = np.sqrt((xi.astype(np.float64) ** 2).sum(axis=1)) * sx
    logits = (xi.astype(np.int32) @ wi.astype(np.int32).T).astype(np.float64) * sx[:, None] * sw[None, :]
    mx = logits.max(axis=1)
    bound = xn * wn.max()
    d_bin = (bound - mx) * LOG2E
    p = np.exp(logits - bound[:, None])
    print("cross-entropy logit bound (tied head, per-token int8 activations)")
    _report("logits", d_bin, p.sum(axis=1))


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load().to(dev)
    with torch.no_grad():
        for _ in range(BATCHES):
            tok = _tokens(8, 512).to(dev)
            _attn(model, tok)
            _ce(model, tok)
    print("verdict: a static shift is admissible when D stays well under 120 binades and no row loses")
    print("its mass to underflow; a row at D > 120 cannot be shifted by a constant at all.")


if __name__ == "__main__":
    main()
