"""Closed forms for the ternary collapse, tested against the measured damage (P21.5).

Two separable claims:
  1. GAIN: the collapse is a scale error, not noise. For each row, the best multiplier on the codes it
     keeps is g* = <w, q> / <q, q>; the ratio g*/gamma (gamma = mean|w|) is the systematic damping that
     shows up as the residual stream shrinking. Predicted drift = product over layers.
  2. DAMAGE: dL ~ err^2 * output mass, so damage should rank by rel L2 error weighted by row norm.

Both are computed from weights alone (CPU, seconds) and compared with the measured per-layer and
per-module damage in logs/pythia_damage.json.
"""

from __future__ import annotations

import json
import pathlib

import torch

from bench.hfmodel import NeoX, linear_keys

KINDS = ("attention.query_key_value", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h")


def row_fit(w: torch.Tensor) -> dict:
    """Per-row ternary fit: gamma, LS gain, code energy, and the residual after re-fitting the gain."""
    g = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    q = torch.clamp(torch.round(w / g), -1.0, 1.0)
    qq = (q * q).sum(dim=1, keepdim=True).clamp_min(1e-12)
    best = (w * q).sum(dim=1, keepdim=True) / qq
    err = w - best * q
    return {
        "gamma": g.flatten(),
        "gain": (best / g).flatten(),
        "mass": ((best * q).norm(dim=1) / w.norm(dim=1).clamp_min(1e-12)).flatten(),
        "err2": (err.pow(2).sum(dim=1) / w.pow(2).sum(dim=1).clamp_min(1e-12)).flatten(),
    }


def main():
    m = NeoX(dtype=torch.float32)
    keys = linear_keys(m)
    fit = {k: row_fit(m.w[k]) for k in keys}
    d = json.loads(pathlib.Path("logs/pythia_damage.json").read_text(encoding="utf-8"))

    per_layer = []
    for i in range(m.nl):
        ks = [k for k in keys if f"layers.{i}." in k]
        gains = torch.cat([fit[k]["gain"] for k in ks])
        errs = torch.cat([fit[k]["err2"] for k in ks])
        mass = torch.cat([fit[k]["mass"] for k in ks])
        proxy = float((errs * mass.pow(2)).mean())
        per_layer.append({
            "layer": i,
            "gain_mean": round(float(gains.mean()), 4),
            "err_rms": round(float(errs.mean().sqrt()), 4),
            "mass_mean": round(float(mass.mean()), 4),
            "proxy": proxy,
            "measured_ppl": d[f"ternary layers.{i} only"]["ppl"],
        })

    print("layer  gain*  err_rms  mass   proxy      measured")
    for r in per_layer:
        print("%5d %6.4f %8.4f %6.3f %8.5f %11.1f"
              % (r["layer"], r["gain_mean"], r["err_rms"], r["mass_mean"], r["proxy"], r["measured_ppl"]))

    # predicted residual drift: every layer multiplies the stream by the mean LS gain of its matrices
    drift = 1.0
    for r in per_layer:
        drift *= r["gain_mean"] ** 4  # four matrices write into the stream each layer
    h = d["hidden_std_ternary"][-1] / d["hidden_std_fp32"][-1]
    print("\nresidual drift: predicted %.3f vs measured %.3f (last layer std ratio)"
          % (drift, h))

    # damage ranking by module type
    print("\nmodule                                  proxy     measured")
    for kind in KINDS:
        ks = [k for k in keys if kind in k]
        errs = torch.cat([fit[k]["err2"] for k in ks])
        mass = torch.cat([fit[k]["mass"] for k in ks])
        label = kind.replace("attention.", "attn.").replace("mlp.", "")
        key = "ternary " + label
        if key not in d:
            key = "ternary " + kind
        print("%-36s %8.5f %11.1f" % (label, float((errs * mass.pow(2)).mean()), d[key]["ppl"]))

    out = {"per_layer": per_layer, "drift_predicted": round(drift, 4),
           "drift_measured": round(h, 4),
           "gain_by_kind": {k: round(float(fit[k]["gain"].mean()), 4) for k in keys}}
    pathlib.Path("logs/pythia_form.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nwrote logs/pythia_form.json")


if __name__ == "__main__":
    main()
