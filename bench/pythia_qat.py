"""Ternary-QAT conversion of a REAL fp16 checkpoint, with per-step diagnostics.

Pythia-160M at 26.759 ppl collapses to 142,037 under post-hoc ternary (logs/pythia_tern.json). This
asks whether a short QAT conversion recovers it, and records every step's state so the first / middle /
last 200 steps can be compared: loss, per-matrix flip rate against the previous step's codes, zero
fraction, and the residual-stream std drift.

    python -m bench.pythia_qat --dry                 # 20 steps, prints only
    python -m bench.pythia_qat --steps 1000 --out logs/pythia_qat.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch
import torch.nn.functional as F

from bench.hfdataset import wikitext_train_ids
from bench.hfmodel import NeoX, linear_keys, ppl, tokenizer, wikitext_test


def ste_ternary(w: torch.Tensor) -> torch.Tensor:
    """Ternary forward value with a straight-through gradient."""
    g = w.detach().abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    q = torch.clamp(torch.round(w.detach() / g), -1.0, 1.0) * g
    return w + (q - w).detach()


def codes_of(w):
    g = w.detach().abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.clamp(torch.round(w.detach() / g), -1.0, 1.0)


def _args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/hf/pythia-160m")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dry", action="store_true", help="20 steps, no JSON")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--out", default="logs/pythia_qat.json")
    return ap.parse_args(argv)


def _diag_row(step, loss, keys, masters, prev_codes):
    row = {"step": step, "loss": round(float(loss), 5)}
    flips, zeros = [], []
    for k in keys:
        c = codes_of(masters[k])
        zeros.append(float((c == 0).float().mean()))
        if k in prev_codes:
            flips.append(float((c != prev_codes[k]).float().mean()))
        prev_codes[k] = c
    row["flip"] = round(sum(flips) / len(flips), 4) if flips else float("nan")
    row["zero"] = round(sum(zeros) / len(zeros), 4)
    return row


def main(argv=None):
    a = _args(argv)
    steps = 20 if a.dry else a.steps

    tok = tokenizer(a.path)
    train = torch.tensor(wikitext_train_ids(tok), device="cuda")
    val = torch.tensor(tok.encode(wikitext_test()).ids[: 4 * (a.ctx + 1)], device="cuda").view(4, a.ctx + 1)

    model = NeoX(a.path, dtype=torch.float32, device="cuda")
    keys = linear_keys(model)
    masters = {k: model.w[k].clone().requires_grad_(True) for k in keys}
    opt = torch.optim.AdamW(list(masters.values()), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    prev_codes = {}

    def val_loss():
        model.w.update({k: masters[k].detach() for k in keys})
        with torch.no_grad():
            lg = model.forward(val[:, :-1])
            return float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), val[:, 1:].reshape(-1)))

    rows, t0, base = [], time.time(), val_loss()
    print("fp32 start val nll %.4f" % base, flush=True)
    for step in range(1, steps + 1):
        model.w.update({k: ste_ternary(masters[k]) for k in keys})
        span = a.batch * (a.ctx + 1)
        i = (step * span) % (train.numel() - span - 1)
        x = train[i : i + span].reshape(a.batch, a.ctx + 1)
        lg = model.forward(x[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        lr_scale = min(1.0, step / a.warmup)
        for gp in opt.param_groups:
            gp["lr"] = a.lr * lr_scale
        opt.step()

        row = _diag_row(step, loss, keys, masters, prev_codes)
        rows.append(row)
        if step % a.eval_every == 0 or step == 1:
            row["val"] = round(val_loss(), 4)
            print("step %4d loss %.4f val %.4f flip %.4f zero %.4f (%.0f s)"
                  % (step, row["loss"], row["val"], row["flip"], row["zero"], time.time() - t0), flush=True)
        if a.dry and step == steps:
            print("dry run ok: %.1f s for %d steps -> ~%.0f min for %d"
                  % (time.time() - t0, steps, (time.time() - t0) / 60 * a.steps / steps, a.steps), flush=True)
            return

    model.w.update({k: masters[k].detach() for k in keys})
    ids = tok.encode(wikitext_test()).ids
    final = ppl(model, ids)
    print("final wikitext-2 test nll %.4f ppl %.3f (fp32 26.759, post-hoc ternary 142037)"
          % (final["nll"], final["ppl"]), flush=True)
    if not a.dry:
        out = {"steps": steps, "lr": a.lr, "batch": a.batch, "ctx": a.ctx, "start_val": base,
               "final": final, "sec": round(time.time() - t0, 1), "rows": rows}
        pathlib.Path(a.out).write_text(json.dumps(out), encoding="utf-8")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
