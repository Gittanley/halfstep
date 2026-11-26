"""The VRAM identity: peak training memory as a linear function of four counted quantities.

Every capacity decision in this repo (Adam8, chunked CE, activation checkpointing, GQA, the 147M quota
endpoint) was made from a single measured peak at a time. This fits one line through all of them and
then uses it to answer the question the endpoint needs: does a 147M model train on this 4 GB card?

The four terms are counted, not fitted:
  P            parameters held at once (fp32 weight + grad + two Adam moments, 16 B each)
  A = B*S*d*L  the residual stream and its saved tensors, one d-vector per token per layer
  G = B*S*V    the logit tensor, which is what chunked CE removes
  1            the allocator's own overhead

Peak = c_P*P + c_A*A + c_G*G + c_0. A term whose coefficient comes out near zero is a term the step does
not actually pay for; a term that dominates tells you which knob to turn.

Run: python -u -m bench.vram_law
"""

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import torch

from trainer.configs import get
from trainer.loop import TrainCfg, train_step
from trainer.model import TinyLM

OUT = Path("logs/vram_law.json")


def measure(cfg, batch, seq, steps=3, dev="cuda"):
    """Peak allocated bytes for a few real steps of this config, measured from a clean allocator."""
    model = TinyLM(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    tcfg = TrainCfg(batch_size=batch, seq_len=seq, total_steps=steps, warmup=1)
    gen = torch.Generator(device=dev).manual_seed(0)
    x = torch.randint(0, cfg.vocab, (batch, seq), generator=gen, device=dev)
    y = torch.randint(0, cfg.vocab, (batch, seq), generator=gen, device=dev)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(steps):
        train_step(model, opt, (x, y), tcfg)
    peak = torch.cuda.max_memory_allocated()
    params = sum(p.numel() for p in model.parameters())
    del model, opt, x, y
    torch.cuda.empty_cache()
    return peak, params


def terms(cfg, params, batch, seq):
    layers = cfg.depth or cfg.layers
    return [
        params,
        batch * seq * cfg.d / 1e6 * layers,
        batch * seq * cfg.vocab / 1e6,
        1.0,
    ]


def fit(rows):
    X = np.array([r["terms"] for r in rows], dtype=np.float64)
    y = np.array([r["peak_mib"] for r in rows], dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    resid = pred - y
    return coef, pred, resid


def loo(rows):
    """Leave-one-out residuals: a four-term line through ten points can flatter itself."""
    out = []
    for i in range(len(rows)):
        rest = [r for j, r in enumerate(rows) if j != i]
        coef, _, _ = fit(rest)
        t = np.array(rows[i]["terms"], dtype=np.float64)
        out.append(float(t @ coef - rows[i]["peak_mib"]))
    return np.array(out)


def endpoint(coef, params, d, layers, vocab, batch, seq):
    t = np.array([params, batch * seq * d / 1e6 * layers, batch * seq * vocab / 1e6, 1.0])
    return float(t @ coef)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--only", default="", help="substring filter over arm names")
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")

    base = get("reference").model
    # Only plain arms fit the line: chunked CE, checkpointing and GQA change the step's shape, so they
    # are predictions to be checked, not points to be fitted.
    arms = (
        [(f"reference b{b}", base, b, "plain") for b in (2, 4, 8)]
        + [(f"small b{b}", get("small").model, b, "plain") for b in (2, 4, 8)]
        + [
            # 70.4M params (d 768, 9 layers, ffn 3072): makes the endpoint prediction an
            # interpolation through a nearby arm rather than a guess
            (f"big b{b}", dataclasses.replace(base, d=768, layers=9, heads=12, ffn=3072), b, "plain")
            for b in (2, 4, 8)
        ]
        + [
            ("micro b8", get("micro").model, 8, "plain"),
            ("reference b8 chunked_ce", dataclasses.replace(base, chunked_ce=True), 8, "chunked"),
            ("reference b8 checkpoint", dataclasses.replace(base, checkpoint=True), 8, "ckpt"),
            ("reference b8 n_kv2", dataclasses.replace(base, n_kv=2), 8, "gqa"),
            (
                "reference b8 chunked+ckpt",
                dataclasses.replace(base, chunked_ce=True, checkpoint=True),
                8,
                "chunked+ckpt",
            ),
        ]
    )

    if a.only:
        arms = [x for x in arms if a.only in x[0]]
    rows = []
    for name, cfg, batch, kind in arms:
        seq = min(512, cfg.ctx)  # micro's context is 256; a longer window indexes past `pos`
        peak, params = measure(cfg, batch, seq, dev=a.device)
        row = {
            "arm": name,
            "kind": kind,
            "params": params,
            "batch": batch,
            "peak_mib": round(peak / 2**20, 1),
            "seq": seq,
            "terms": [round(v, 3) for v in terms(cfg, params, batch, seq)],
        }
        rows.append(row)
        print(f"{name:28s} params {params:>10,d} seq {seq:3d}  peak {row['peak_mib']:8.1f} MiB", flush=True)

    plain = [r for r in rows if r["kind"] == "plain"]
    coef, _, _ = fit(plain)
    resid = np.array([np.array(r["terms"]) @ coef - r["peak_mib"] for r in plain])
    lo = loo(plain)
    print(f"\npeak_MiB = {coef[0]:.3e}*P + {coef[1]:.3e}*A + {coef[2]:.3e}*G + {coef[3]:.1f}")
    print(
        f"in-sample max |resid| {np.abs(resid).max():.1f} MiB   leave-one-out max |resid| "
        f"{np.abs(lo).max():.1f} MiB  rms {np.sqrt((lo**2).mean()):.1f}"
    )

    print("\nmodified arms: what each knob saves, measured against the plain batch-8 arm")
    base_mib = next(q["peak_mib"] for q in rows if q["arm"] == "reference b8")
    for r in rows:
        if r["kind"] == "plain":
            continue
        print(f"  {r['arm']:28s} measured {r['peak_mib']:8.1f}  {base_mib - r['peak_mib']:7.1f} MiB saved")

    # The T13.7 endpoint: d 1024, 11 layers, ffn 4096, vocab 8192, 147,372,032 params.
    for batch in (2, 4, 8):
        p = endpoint(coef, 147_372_032, 1024, 11, 8192, batch, 512)
        print(
            f"endpoint 147.4M b{batch}: predicted {p:8.1f} MiB "
            f"{'FITS' if p < 3_600 else 'DOES NOT FIT'} (3,600 MiB usable of 4,096)"
        )

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    a.out and Path(a.out).write_text(
        json.dumps({"coef": coef.tolist(), "rows": rows, "loo": lo.tolist()}, indent=1),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
