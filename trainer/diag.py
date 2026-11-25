"""Run diagnostics: how undecided are the ternary weights, and how fast are they moving?

The predictor question this answers: a config string carries no information about the loss (measured in
bench/surrogate.py), but the *state* of the weights during training might. These are the quantities that
mechanically decide whether a weight can still flip and therefore whether the boundary surrogate has anything
to work on.

All scalars, cheap enough to sample every 25 steps. The enriched row (per-layer code stats, per-group
gradient/optimizer norms and alignment, token-loss distribution) is the gymnasium observation vector: the
chooser's signal must come from mechanism state, since setting labels measured as uninformative.
"""

from __future__ import annotations

import numpy as np
import torch

from trainer.q158 import quantize_ternary
from trainer.qat import QATLinear


def codes_stats(model, band=0.25):
    """(code array per layer, aggregate + per-layer stats) for the current master weights."""
    codes, near, zero, n, wsq, gam = [], 0.0, 0.0, 0, 0.0, []
    near_l, zero_l = [], []
    for m in model.modules():
        if not isinstance(m, QATLinear):
            continue
        w = m.weight.detach().float().cpu().numpy()
        q, gamma = quantize_ternary(w)
        r = np.abs(w) / np.maximum(gamma[:, None], 1e-12)
        ln = float(np.mean(np.abs(r - 0.5) <= band))
        lz = float(np.mean(q == 0))
        near += ln * w.size
        zero += lz * w.size
        near_l.append(ln)
        zero_l.append(lz)
        n += w.size
        wsq += float(np.sum(w.astype(np.float64) ** 2))
        gam.append(float(np.mean(gamma)))
        codes.append(q)
    if n == 0:
        return [], {
            "near": 0.0,
            "zero": 0.0,
            "w_rms": 0.0,
            "gamma": 0.0,
            "n": 0,
            "near_l": [],
            "zero_l": [],
            "gamma_l": [],
        }
    return codes, {
        "near": near / n,
        "zero": zero / n,
        "w_rms": float(np.sqrt(wsq / n)),
        "gamma": float(np.mean(gam)),
        "n": n,
        "near_l": near_l,
        "zero_l": zero_l,
        "gamma_l": gam,
    }


def _groups(model):
    """named_parameters split by block index; everything outside blocks is one 'core' group."""
    out = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        g = "core"
        if name.startswith("blocks."):
            g = name.split(".")[1]
        out.setdefault(g, []).append(p)
    return out


X_HI = 5.07  # the searched rule's crossover, x = |g|/sqrt(v), measured in bench/rule_math.py
X_LO = 0.25


def _opt_stats(model, opt):
    """Per group: grad norm, Adam m/v norms, cos(grad, m) -- how much signal rides in the gradient.

    Also the trust-ratio census: x = |g|/sqrt(v) per coordinate, its mean and the fractions above the
    rule's crossover and below X_LO, plus the global trust ratio ||m||/||sqrt(v)||. `v` alone cannot
    give that ratio (its stored norm is ||exp_avg_sq||, not ||sqrt(exp_avg_sq)||), so s{g} carries it.
    """
    row = {}
    groups = _groups(model)
    xs = hi = lo = nx = tot_m2 = tot_v = 0.0
    tail = 0.0
    for g, ps in groups.items():
        g2 = m2 = v2 = s2 = gm = gmax = 0.0
        n = 0
        for p in ps:
            if p.grad is None:
                continue
            gr = p.grad.detach().float()
            g2 += float(torch.sum(gr * gr))
            n += gr.numel()
            gmax = max(gmax, float(gr.abs().max()))
            st = opt.state.get(p)
            if st:
                # torch AdamW keys are exp_avg/exp_avg_sq; the STE optimizers here use m/v
                m = st.get("exp_avg", st.get("m"))
                v = st.get("exp_avg_sq", st.get("v"))
                if m is None:
                    continue
                m, v = m.detach().float(), v.detach().float()
                m2 += float(torch.sum(m * m))
                v2 += float(torch.sum(v * v))
                s2 += float(torch.sum(v))  # ||sqrt(v)||^2
                gm += float(torch.sum(gr * m))
                x = gr.abs() / v.sqrt().clamp_min(1e-30)
                xs += float(x.sum())
                hi += float(torch.count_nonzero(x > X_HI))
                lo += float(torch.count_nonzero(x < X_LO))
                nx += x.numel()
        rms = (g2 / n) ** 0.5 if n else 0.0
        row[f"g{g}"] = g2**0.5
        row[f"m{g}"] = m2**0.5
        row[f"v{g}"] = v2**0.5
        row[f"s{g}"] = s2**0.5
        row[f"t{g}"] = gmax / rms if rms else 0.0  # heavy tail: how many rms wide the largest entry is
        row[f"c{g}"] = max(-1.0, min(1.0, gm / max(g2**0.5 * m2**0.5, 1e-30)))
        tail = max(tail, row[f"t{g}"])
        tot_m2 += m2
        tot_v += s2
    if nx:
        row["x_mean"] = xs / nx
        row["x_hi"] = hi / nx
        row["x_lo"] = lo / nx
        row["sr"] = (tot_m2**0.5) / max(tot_v**0.5, 1e-30)
        row["gtail"] = tail
    return row


def _tok_stats(tok_loss):
    """Distribution of the per-token loss: where the loss lives is information about what is left to learn."""
    t = tok_loss.detach().float().reshape(-1)
    k = max(int(t.numel() * 0.1), 1)
    top = torch.topk(t, k).values
    row = {
        "t_p90": float(torch.quantile(t, 0.9)),
        "t_top10": float(top.sum() / t.sum()),
        "t_frac2": float((t > 2 * t.mean()).float().mean()),
    }
    s = tok_loss.shape
    if tok_loss.dim() == 2:
        q = max(s[1] // 4, 1)
        row["t_posq1"] = float(tok_loss[:, :q].mean())
        row["t_posq4"] = float(tok_loss[:, -q:].mean())
    return row


def pred_stats(logits, max_rows=256):
    """Mean top probability and entropy (nats) of the prediction on at most max_rows tokens.

    The head is near one-hot (E[p(1-p)] measured 3.1e-08), which is why closed-form second-order
    pricing of embedding damage failed. Online this number flags confidence collapse as it happens.
    """
    lg = logits.detach().float().reshape(-1, logits.shape[-1])[:max_rows]
    p = torch.softmax(lg, dim=-1)
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
    return {"p_max": float(p.max(-1).values.mean()), "p_ent": float(ent.mean())}


def sample(model, prev=None, band=0.25, opt=None, tok_loss=None, vp=None, resid=None, pred=None):
    """One diagnostic row. `prev` is the previous sample's (codes, weights) or None.

    `vp` is the held-out probe, which the caller measures separately; when it did not run the key
    is still present as NaN, so a row's keys always match feature_names() and a missing
    measurement cannot look like a measured zero.
    """
    codes, st = codes_stats(model, band=band)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    # np.array(copy=True): .numpy() on a float32 CPU tensor is a VIEW of the live weight, so holding
    # it would make every later difference exactly zero.
    flat_now = [
        np.array(p.detach().float().cpu().numpy(), copy=True).ravel() for p in model.parameters() if p.requires_grad
    ]
    row = {k: v for k, v in st.items() if k != "n" and not k.endswith("_l")}
    for i, (a, b, c) in enumerate(zip(st["near_l"], st["zero_l"], st["gamma_l"], strict=True)):
        row[f"near{i}"] = a
        row[f"zero{i}"] = b
        row[f"gamma{i}"] = c
    pcodes = None if prev is None else prev[0]
    for i, code in enumerate(codes):
        row[f"flip{i}"] = 0.0 if pcodes is None else float(np.count_nonzero(code != pcodes[i]) / code.size)
    if opt is not None:
        row.update(_opt_stats(model, opt))
    if tok_loss is not None:
        row.update(_tok_stats(tok_loss))
    if resid is not None:
        row.update(resid)
    else:  # same rule as vp: an unmeasured channel is NaN, never a zero that looks measured
        depth = model.cfg.depth or model.cfg.layers
        row.update({f"{p}{i}": float("nan") for i in range(depth) for p in ("h_std", "h_spike")})
    row.update(pred if pred is not None else {"p_max": float("nan"), "p_ent": float("nan")})
    if prev is None:
        row["flip"] = 0.0
        row["upd"] = 0.0
        row.update({"dw_mean": 0.0, "dw_max": 0.0, "dw_spread": 0.0, "fb": 0.0})
    else:
        pcodes, pflat = prev
        ch = net = tot = 0
        for a, b in zip(codes, pcodes, strict=True):
            ch += int(np.count_nonzero(a != b))
            tot += a.size
            net += int(a.astype(np.int32).sum()) - int(b.astype(np.int32).sum())
        row["flip"] = ch / max(tot, 1)
        # signed movement / total movement: -1 all flipping down, +1 all flipping up, 0 pure churn
        row["fb"] = net / max(ch, 1)
        num = den = 0.0
        rel = {}
        for nm, a, b in zip(names, flat_now, pflat, strict=True):
            d = a.astype(np.float64) - b.astype(np.float64)
            n2 = float(np.dot(d, d))
            w2 = float(np.dot(b.astype(np.float64), b.astype(np.float64)))
            num += n2
            den += w2
            key = nm.split(".")[1] if nm.startswith("blocks.") else "core"
            acc = rel.setdefault(key, [0.0, 0.0])
            acc[0] += n2
            acc[1] += w2
        row["upd"] = float(np.sqrt(num / max(den, 1e-30)))
        vals = [float(np.sqrt(a / max(b, 1e-30))) for a, b in rel.values()]
        row["dw_mean"] = float(np.mean(vals))
        row["dw_max"] = float(np.max(vals))
        row["dw_spread"] = float(np.std(vals))
    row["vp"] = float(vp) if vp is not None else float("nan")
    return row, (codes, flat_now)


def resid_stats(model, idx):
    """Residual-stream health: per-block std of h and its spike ratio max|h|/std.

    Weight and gradient telemetry cannot see an activation shrinking or a single channel spiking -- the
    Pythia ternary collapse damped the stream 0.559x and only post-hoc `hidden_stds` showed it. Hooks on
    the blocks cost one extra forward, which the diag step already pays.
    """
    got = []

    def _keep(*args):  # hook args are (_module, _inputs, output); only the output is wanted
        got.append(args[2].detach())

    hooks = [b.register_forward_hook(_keep) for b in model.blocks]
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(idx)
    finally:
        for h in hooks:
            h.remove()
        model.train(was)
    out = {}
    for i, o in enumerate(got):
        f = o.float()
        sd = float(f.std())
        out[f"h_std{i}"] = sd
        out[f"h_spike{i}"] = float(f.abs().max()) / sd if sd > 0 else 0.0
    return out


def grad_norm(model):
    tot = 0.0
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            tot += float(torch.sum(p.grad.detach().float() ** 2))
    return float(tot**0.5)


def feature_names(model=None):
    """Ordered row keys, matching sample()'s output; pass a model to include per-layer/group names."""
    names = ["near", "zero", "w_rms", "gamma", "flip", "upd"]
    if model is None:
        return names
    n_layers = sum(1 for m in model.modules() if isinstance(m, QATLinear))
    names += [f"near{i}" for i in range(n_layers)] + [f"zero{i}" for i in range(n_layers)]
    names += [f"gamma{i}" for i in range(n_layers)]
    groups = list(_groups(model))
    names += [f"{p}{g}" for g in groups for p in "gmvsc"]
    names += [f"t{g}" for g in groups]
    names += [f"flip{i}" for i in range(n_layers)]
    names += ["t_p90", "t_top10", "t_frac2", "t_posq1", "t_posq4", "vp"]
    names += ["p_max", "p_ent", "dw_mean", "dw_max", "dw_spread", "fb"]
    names += ["x_mean", "x_hi", "x_lo", "sr", "gtail"]
    depth = model.cfg.depth or model.cfg.layers
    names += [f"{p}{i}" for i in range(depth) for p in ("h_std", "h_spike")]
    return names
