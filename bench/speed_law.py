"""The time identity: step time as a linear function of the work that is counted, not of the rung name.

The memory identity (`bench/vram_law.py`) answered "does it fit". This answers "what will it cost",
with one line through measured steps, so the endpoint's weeks are a prediction rather than a transfer
of one config's throughput.

Counted terms per step:
  M = 6*N*B*S/1e9   G-MAC of the matmuls (2 forward + 4 backward, N = non-embedding params, counted in
                    the model's own arithmetic, which is why the fit can be wrong by an integer factor
                    and still be useful)
  T = B*S/1e3       thousands of tokens, the part that is not matmul (layer norms, softmax, gather)
  1                 launch floor

Run: python -u -m bench.speed_law
"""

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from trainer.configs import get
from trainer.loop import TrainCfg, make_optimizer, train_step
from trainer.model import TinyLM
from trainer.qat import apply_qat

OUT = Path("logs/speed_law.json")


def macs_g(model, batch, seq):
    n = sum(p.numel() for name, p in model.named_parameters() if "emb" not in name and "pos" not in name)
    return 6.0 * n * batch * seq / 1e9


def time_step(cfg, batch, seq, steps=5, dev="cuda", recipe="fp32"):
    """Median milliseconds per step, after two warm-up steps (the first pays allocator growth).

    recipe="int" is the shipped path: dp4a forward, backward and head, with the QAT wrappers and the
    ternary boundary the runs use -- a different arithmetic, and therefore a different line.
    """
    if recipe in ("int", "int_rule"):
        cfg = dataclasses.replace(cfg, int_gemm=True, int_dw=True, int_head=True)
    model = TinyLM(cfg).to(dev)
    if recipe in ("int", "int_rule"):
        apply_qat(model, "token", boundary=(0.5, 0.05))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if recipe == "int_rule":
        # the shipped recipe's optimizer, so its cost is measured rather than assumed
        opt = make_optimizer(model, TrainCfg(batch_size=batch, seq_len=seq, total_steps=steps + 2, opt="rule_grad"))
    gen = torch.Generator(device=dev).manual_seed(0)
    x = torch.randint(0, cfg.vocab, (batch, seq), generator=gen, device=dev)
    y = torch.randint(0, cfg.vocab, (batch, seq), generator=gen, device=dev)
    tcfg = TrainCfg(batch_size=batch, seq_len=seq, total_steps=steps + 2, warmup=1)
    for _ in range(2):
        train_step(model, opt, (x, y), tcfg)
    torch.cuda.synchronize()
    ts = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        train_step(model, opt, (x, y), tcfg)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ms = float(np.median(ts))
    m = macs_g(model, batch, seq)
    del model, opt, x, y
    torch.cuda.empty_cache()
    return ms, m, batch * seq / 1e3


def fit(rows):
    X = np.array([[r["macs_g"], r["tokens_k"], 1.0] for r in rows])
    y = np.array([r["ms"] for r in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def loo(rows):
    out = []
    for i in range(len(rows)):
        coef = fit([r for j, r in enumerate(rows) if j != i])
        t = np.array([rows[i]["macs_g"], rows[i]["tokens_k"], 1.0])
        out.append(float(t @ coef - rows[i]["ms"]))
    return np.array(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)

    base = get("reference").model
    arms = (
        [(f"reference b{b}", base, b) for b in (2, 4, 8)]
        + [(f"small b{b}", get("small").model, b) for b in (2, 4, 8)]
        + [(f"big b{b}", dataclasses.replace(base, d=768, layers=9, heads=12, ffn=3072), b) for b in (4, 8)]
        + [("micro b8", get("micro").model, 8)]
        + [
            ("reference b8 chunked_ce", dataclasses.replace(base, chunked_ce=1024), 8),
            ("reference b8 checkpoint", dataclasses.replace(base, checkpoint=True), 8),
        ]
        + [
            # the shipped recipe: dp4a + QAT wrappers + the ternary boundary. Different arithmetic,
            # so it gets its own line rather than a residual against the fp32 one.
            (f"reference b{b} int", base, b)
            for b in (4, 8)
        ]
        + [(f"small b{b} int", get("small").model, b) for b in (4, 8)]
        + [("big b8 int", dataclasses.replace(base, d=768, layers=9, heads=12, ffn=3072), 8)]
        + [("reference b8 int+rule", base, 8)]
    )
    if a.only:
        arms = [x for x in arms if a.only in x[0]]

    rows = []
    for name, cfg, batch in arms:
        seq = min(512, cfg.ctx)
        recipe = "int_rule" if name.endswith(" int+rule") else ("int" if " int" in name else "fp32")
        ms, m, tk = time_step(cfg, batch, seq, dev=a.device, recipe=recipe)
        rows.append(
            {
                "arm": name,
                "batch": batch,
                "seq": seq,
                "ms": round(ms, 2),
                "macs_g": round(m, 2),
                "tokens_k": round(tk, 3),
                "tok_s": round(batch * seq / (ms / 1e3)),
                "recipe": recipe,
            }
        )
        print(f"{name:26s} {ms:8.2f} ms  {m:7.2f} G-MAC  {rows[-1]['tok_s']:7.0f} tok/s", flush=True)

    plain = [r for r in rows if "chunked" not in r["arm"] and "checkpoint" not in r["arm"] and r["recipe"] == "fp32"]
    coef = fit(plain)
    resid = np.array([[r["macs_g"], r["tokens_k"], 1.0] for r in plain]) @ coef - np.array([r["ms"] for r in plain])
    lo = loo(plain)
    print(f"\nms = {coef[0]:.3f} per G-MAC + {coef[1]:.3f} per k-token + {coef[2]:.2f}")
    print(
        f"in-sample max |resid| {np.abs(resid).max():.2f} ms   leave-one-out max "
        f"{np.abs(lo).max():.2f} ms  rms {np.sqrt((lo**2).mean()):.2f}"
    )
    print(
        f"implied matmul rate at 100% of the fit: {1.0 / coef[0]:.2f} T-MAC/s "
        f"(the card's measured integer ceiling is 13.1)"
    )

    for r in rows:
        if r in plain:
            continue
        t = np.array([r["macs_g"], r["tokens_k"], 1.0]) @ coef
        print(f"  {r['arm']:26s} measured {r['ms']:8.2f} ms  line {t:8.2f} ms  cost {r['ms'] - t:7.2f} ms")

    for r in rows:
        if r["recipe"] != "int_rule":
            continue
        t_line = np.array([r["macs_g"], r["tokens_k"], 1.0])
        ci_all = fit([x for x in rows if x["recipe"] == "int"])
        print(f"  {r['arm']:26s} measured {r['ms']:8.2f} ms  int line {t_line @ ci_all:8.2f} ms  "
              f"cost {r['ms'] - t_line @ ci_all:7.2f} ms")

    ints = [r for r in rows if r["recipe"] == "int"]
    if len(ints) >= 3:
        ci = fit(ints)
        li = loo(ints)
        print(f"\ninteger recipe: ms = {ci[0]:.3f} per G-MAC + {ci[1]:.3f} per k-token + {ci[2]:.2f}")
        pred = np.array([[r["macs_g"], r["tokens_k"], 1.0] for r in ints]) @ ci
        resid_i = pred - np.array([r["ms"] for r in ints])
        print(
            f"  in-sample max |resid| {np.abs(resid_i).max():.2f} ms"
            f"   leave-one-out max {np.abs(li).max():.2f} ms  rms {np.sqrt((li**2).mean()):.2f}"
        )
        print(f"  slope ratio to fp32: {ci[0] / coef[0]:.3f}   (1.0 = same cost per counted MAC)")

    # T13.7 endpoint: 147,372,032 params but only the matmuls are counted; d 1024, 11 layers, ffn 4096.
    body = 147_372_032 - 8192 * 1024  # minus the tied embedding
    ci = fit(ints) if len(ints) >= 3 else coef
    for batch in (4, 8):
        g = 6.0 * body * batch * 512 / 1e9
        for label, c in (("fp32", coef), ("int ", ci)):
            ms = c[0] * g + c[1] * batch * 512 / 1e3 + c[2]
            tok_s = batch * 512 / (ms / 1e3)
            print(
                f"endpoint 147.4M b{batch} {label}: {ms:9.1f} ms/step  {tok_s:7.0f} tok/s  "
                f"3.0B tokens = {3.0e9 / tok_s / 86400:5.1f} days"
            )

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(
        json.dumps({"coef": coef.tolist(), "rows": rows, "loo": lo.tolist()}, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
