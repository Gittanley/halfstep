"""Ternary code soup: weight averaging done in CODE space instead of value space.

Model soup averages the fp32 weights of several checkpoints of one run. After
ternary quantisation that average is no longer representable: a weight lives on a
per-row grid gamma * {-1, 0, +1}, so the mean of three codes is a number between
grid points and re-quantising it picks whichever grid point happens to be nearest.
That is variant MEAN below, and it is the honest baseline.

The discrete analogue is a vote (variant VOTE): each element keeps the code most
of the checkpoints agree on, with the row scale averaged. Ties and all-zero rows
stay zero, so a vote can never invent a code that no run wrote.

Both are free: no training, only checkpoints the run already saved.

    python -m bench.code_soup --ckpts ck.pt-060000.pt ck.pt-072000.pt ck.pt-084000.pt \
        --out artifacts/soup_vote.npz
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from trainer.configs import get as get_rung
from trainer.export import save_compressed
from trainer.loop import load_ckpt
from trainer.model import TinyLM
from trainer.q158 import pack_codes, quantize_ternary
from trainer.qat import apply_qat


def qat_model(path: str):
    """Reference-rung model at `path`, with the deployable ternary wrappers applied."""
    model = TinyLM(get_rung("reference").model)
    step, _ = load_ckpt(path, model)
    apply_qat(model, "token", embed=False, emb_bits=None, boundary=None, thresh=0.5)
    return model, step


def ternary_tensors(model) -> dict[str, np.ndarray]:
    """The 2-D matrices the exporter would ternary-quantise (embedding and pos excluded)."""
    out = {}
    for name, t in model.state_dict().items():
        if t.ndim != 2 or name.endswith("emb.weight") or name.endswith("pos.weight"):
            continue
        if name.startswith("mtp."):
            continue
        out[name] = t.detach().float().cpu().numpy()
    return out


def vote(qs: list[np.ndarray], gs: list[np.ndarray]):
    """Majority code per element, mean row scale. Ties (even splits) become 0."""
    total = np.sum(qs, axis=0, dtype=np.int16)
    codes = np.sign(total).astype(np.int8)
    gamma = np.mean(gs, axis=0).astype(np.float32)
    return codes, gamma


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="vote variant output npz")
    ap.add_argument("--out-mean", default="", help="mean variant output npz (default: <out>_mean)")
    ap.add_argument("--out-base", default="", help="last checkpoint alone (default: <out>_base)")
    args = ap.parse_args(argv)

    out_mean = args.out_mean or args.out.replace(".npz", "_mean.npz")
    out_base = args.out_base or args.out.replace(".npz", "_base.npz")

    qs: dict[str, list[np.ndarray]] = {}
    gs: dict[str, list[np.ndarray]] = {}
    last_model = None
    for path in args.ckpts:
        model, step = qat_model(path)
        for name, w in ternary_tensors(model).items():
            q, g = quantize_ternary(w)
            qs.setdefault(name, []).append(q)
            gs.setdefault(name, []).append(g)
        last_model = model
        print("%s: step %d, %d ternary matrices" % (path, step, len(qs)))

    # MEAN: average the dequantised values, then quantise the average (the fp32-soup rule).
    assert last_model is not None
    sd = last_model.state_dict()
    with torch.no_grad():
        for name, mats in qs.items():
            mean_vals = np.mean([g[:, None] * q for q, g in zip(mats, gs[name], strict=True)], axis=0)
            sd[name].copy_(torch.from_numpy(mean_vals.astype(np.float32)))
    save_compressed(last_model, out_mean, emb_bits=8)
    print("wrote %s (mean-then-requantise)" % out_mean)

    # BASE: the last checkpoint alone, same export path, so the soup has a fair control.
    base_model, _ = qat_model(args.ckpts[-1])
    save_compressed(base_model, out_base, emb_bits=8)
    del base_model
    print("wrote %s (last checkpoint alone)" % out_base)

    # VOTE: overwrite the ternary arrays of the mean file with majority codes.
    with np.load(out_mean) as z:
        arrays = {k: z[k] for k in z.files}
    names = [str(x) for x in arrays["meta_ternary"]]
    flips = 0
    total = 0
    for name in names:
        codes, gamma = vote(qs[name], gs[name])
        mean_codes, _ = quantize_ternary(
            np.mean([g[:, None] * q for q, g in zip(qs[name], gs[name], strict=True)], axis=0)
        )
        ref = arrays[name + "|gamma"].shape[0]
        if gamma.shape[0] != ref:
            raise SystemExit("row count mismatch for %s: %d vs %d" % (name, gamma.shape[0], ref))
        total += codes.size
        flips += int((codes != mean_codes).sum())
        arrays[name] = pack_codes(codes)
        arrays[name + "|gamma"] = gamma
    np.savez_compressed(args.out, **arrays)
    print(
        "wrote %s (code vote over %d matrices, %d codes, %.2f%% differ from the mean rule)"
        % (args.out, len(names), total, 100.0 * flips / max(total, 1))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
