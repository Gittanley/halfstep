"""Dump the update rule a real ternary run actually applies, then fit it symbolically.

Why this exists: any search over update rules has to be judged on data a real run produced. A synthetic
quadratic once scored 0.999 while the tracked update was 61% wrong, so nothing here is generated except
what the model itself computes.

Stage 1 (`dump`): 200 steps of the micro rung with ternary QAT on WikiText-2, AdamW. Every step, a fixed
sample of elements per parameter tensor is written with everything the optimiser saw and produced:

    g     gradient
    w     master weight before the step
    m, v  AdamW first and second moments before the step (zero on step 0)
    code  the deployed ternary code, -1/0/+1, for quantised weights, or 99 for a plain parameter
    dw    the weight change the optimiser actually applied, measured as w_after - w_before
    lr    that step's learning rate, so the fitted target is `dw / lr` (the update direction)

Stage 2 (`fit`): PySR on those rows against `dw / lr`. This is a distillation test, not a quality test:
a good fit means symbolic search can see the update rule at all, and only then is a *modified* rule worth
training with. R^2 of the recovered rule is the gate for that.

    python -m bench.ste_dump dump --steps 200
    python -m bench.ste_dump fit --rows 20000 --iterations 20
"""

import argparse
import json
import pathlib

import numpy as np
import torch
from torch.optim import AdamW

from trainer.configs import get
from trainer.data import Shards
from trainer.loop import TrainCfg, lr_at
from trainer.model import TinyLM
from trainer.q158 import quantize_ternary
from trainer.qat import apply_qat
from trainer.sources import as_source

OUT = pathlib.Path("data/ste_dump.npz")
META = pathlib.Path("logs/ste_dump.json")
K = 128  # elements sampled per tensor per step


def _codes(p):
    """Deployed ternary code per element, or 99 when the parameter is not quantised and has no code."""
    w = p.detach().float().cpu().numpy()
    if w.ndim < 2:
        return np.full(w.size, 99, dtype=np.int8)
    q, _gamma = quantize_ternary(w)
    return q.reshape(-1).astype(np.int8)


def _record(rows, params, opt, step, step_lr):
    """Sample elements per tensor and write everything the optimiser saw before this step."""
    picked, before = [], []
    for ti, p in enumerate(params):
        if p.grad is None or p.numel() < 2:
            continue
        n = p.numel()
        idx = torch.randperm(n, device=p.device)[: min(K, n)]
        st = opt.state.get(p, {})
        m, v = st.get("exp_avg"), st.get("exp_avg_sq")
        code = _codes(p)
        g = p.grad.detach().reshape(-1)[idx].float().cpu().numpy()
        w = p.detach().reshape(-1)[idx].float().cpu().numpy()
        rows["step"].append(np.full(len(idx), step, dtype=np.int16))
        rows["tensor"].append(np.full(len(idx), ti, dtype=np.int16))
        rows["g"].append(g)
        rows["w"].append(w)
        rows["m"].append(m.reshape(-1)[idx].float().cpu().numpy() if m is not None else np.zeros(len(idx), np.float32))
        rows["v"].append(v.reshape(-1)[idx].float().cpu().numpy() if v is not None else np.zeros(len(idx), np.float32))
        rows["code"].append(code[idx.cpu().numpy()])
        rows["lr"].append(np.full(len(idx), step_lr, dtype=np.float32))
        picked.append((p, idx))
        before.append(w)
    return picked, before


def dump(steps=200, batch=8, seq=256, lr=1.5e-3, seed=0, dev="cuda"):
    torch.manual_seed(seed)
    model = TinyLM(get("micro").model).to(dev)
    apply_qat(model, acts="token")
    cfg = TrainCfg(batch_size=batch, seq_len=seq, lr=lr, warmup=50, total_steps=steps, seed=seed, device=dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    src = as_source(Shards("data/shards_wt2"), seed=seed)

    rows = {k: [] for k in ("step", "tensor", "g", "w", "m", "v", "code", "dw", "lr")}
    losses, norms = [], []
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, cfg)
        x, y = src.next_batch(batch, seq)
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = model.loss(model(x.to(dev)), y.to(dev))
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))

        picked, before = _record(rows, params, opt, step, lr_at(step, cfg))
        opt.step()
        for i, (p, idx) in enumerate(picked):  # the applied change, measured rather than re-derived
            after = p.detach().reshape(-1)[idx].float().cpu().numpy()
            rows["dw"].append(after - before[i])

        losses.append(float(loss.item()))
        norms.append(gn)
        if step % 50 == 0:
            print("step %3d loss %.4f grad_norm %.2f" % (step, losses[-1], gn))

    out = {k: np.concatenate(v) for k, v in rows.items()}
    out["loss"] = np.asarray(losses, dtype=np.float32)
    out["grad_norm"] = np.asarray(norms, dtype=np.float32)
    good = np.isfinite(out["dw"]) & np.isfinite(out["g"]) & (out["lr"] > 0)
    for k in ("g", "w", "m", "v", "code", "dw", "lr", "step", "tensor"):
        out[k] = out[k][good]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(
        json.dumps(
            {
                "artifact": str(OUT),
                "rung": "micro",
                "corpus": "data/shards_wt2",
                "steps": steps,
                "rows": len(out["g"]),
                "tensors": len(params),
                "sampled_per_tensor": K,
                "final_loss": float(losses[-1]),
                "rule": "AdamW(betas=(0.9,0.95), wd=0.1, clip=1.0), lr schedule of TrainCfg",
                "target": "dw / lr, where dw = w_after - w_before measured over the same elements",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote %s: %d rows, %d tensors, final loss %.4f" % (OUT, len(out["g"]), len(params), losses[-1]))
    return out


def fit(rows=20000, iterations=60, seed=0, min_step=20):
    """Recover the adaptive part of the rule from the dump.

    The weight-decay term and the first `min_step` steps are removed: warm-up rows carry bias correction
    and clipping, and leaving them in put the analytic rule at R^2 0.77 against 0.82 once they are gone.
    The reported gate is against the analytic `m / sqrt(v)` baseline, so a fit that merely beats noise
    does not pass.
    """
    from pysr import PySRRegressor  # noqa: PLC0415 - julia is only needed by this stage

    d = np.load(OUT)
    step, m, v, w, g = d["step"], d["m"], d["v"], d["w"], d["g"]
    measured = d["dw"] / d["lr"]
    warm = min_step if min_step > 0 else 0
    rows_ok = np.where((step >= warm) & (v > 0))[0]
    take = np.random.default_rng(seed).choice(rows_ok, size=min(rows, len(rows_ok)), replace=False)
    # only the adaptive part is the target: subtract the step's known decay term `wd * w`
    y = -(measured[take] + 0.1 * w[take])
    X = np.stack([m[take], v[take], w[take], g[take]], axis=1)

    def r2(p):
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    baseline = r2(m[take] / (np.sqrt(v[take]) + 1e-8))
    model = PySRRegressor(
        niterations=iterations,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "square", "log", "exp"],
        maxsize=25,
        populations=16,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        temp_equation_file=True,
        verbosity=0,
    )
    model.fit(X, y, variable_names=["m", "v", "w", "g"])
    best = model.get_best()
    got = float(model.score(X, y))
    print(
        "rows %d | analytic m/sqrt(v) R^2 %.4f | PySR R^2 %.4f (complexity %d)"
        % (len(y), baseline, got, best["complexity"])
    )
    print(best["equation"])
    seen = got > 0.9 and got >= baseline
    print("the search can see the update rule" if seen else "the search did not beat the analytic form")
    return {"analytic": baseline, "pysr": got, "equation": str(best["equation"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("dump", "fit"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--min-step", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=60)
    args = ap.parse_args(argv)
    if args.stage == "dump":
        dump(steps=args.steps)
    else:
        fit(rows=args.rows, iterations=args.iterations, min_step=args.min_step)


if __name__ == "__main__":
    main()
