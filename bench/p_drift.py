"""Does the bump mass `p` drift while training? That decides whether a controller is worth anything.

`G = (1+a)/(1+a(2p-1))` is the quantity whose hump was measured (best 11-16, cliff above ~21), and it is
held by moving `a` only if `p` actually moves. `p` is the fraction of a row's weights within `s` of the
ternary threshold `t` in units of the row's mean |w| -- the same radius `trainer/qat.py` uses.

This reads whatever checkpoints exist (local `ck.pt-NNNNNN.pt`, Kaggle `kaggle/out/ck.pt-NNNNNN.pt`) and
prints `p` at three widths, the per-row spread, and the fraction of rows with no weight inside the bump.

    python -m bench.p_drift [glob ...]
"""

import glob
import sys

import numpy as np
import torch

S_LIST = (0.02, 0.05, 0.10)
T = 0.5
SKIP = ("emb.weight", "pos.weight")


def bump_rows(w, s, t=T):
    """Per-row bump fraction for one 2-D master weight (fp32), the same radius the surrogate uses."""
    w = w.detach().float()
    gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    r = w.abs() / gamma
    return ((r - t).abs() < s).float().mean(dim=1)


def p_at(state, s):
    per_row = []
    for name, w in state.items():
        if w.dim() != 2 or name in SKIP or min(w.shape) < 32:
            continue
        per_row.append(bump_rows(w, s).numpy())
    if not per_row:
        return float("nan"), float("nan"), float("nan")
    v = np.concatenate(per_row)
    return float(v.mean()), float(v.std()), float((v == 0).mean())


def report(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    state = d.get("model", d)
    step = d.get("step", -1)
    out = {"step": int(step)}
    for s in S_LIST:
        out["p%.2f" % s] = p_at(state, s)[0]
    _, out["sd"], out["zero"] = p_at(state, 0.05)
    return out


def main(argv):
    paths = argv[1:] or sorted(glob.glob("ck.pt-*.pt"))
    if not paths:
        print("no checkpoints; pass a glob", file=sys.stderr)
        return 1
    print("%9s %7s %7s %7s %7s %7s" % ("step", "p0.02", "p0.05", "p0.10", "sd0.05", "zero"))
    rows = []
    for p in paths:
        r = report(p)
        rows.append(r)
        print("%9d %7.4f %7.4f %7.4f %7.4f %7.4f" % (r["step"], r["p0.02"], r["p0.05"], r["p0.10"], r["sd"], r["zero"]))
    if len(rows) > 1:
        p = np.array([r["p0.05"] for r in rows])
        print(
            "\np0.05 range %.4f .. %.4f (spread %.4f, %.1f%% of its level)"
            % (p.min(), p.max(), p.max() - p.min(), 100.0 * (p.max() - p.min()) / max(p.mean(), 1e-12))
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
