"""Where the ternary collapse comes from on a REAL fp16 checkpoint (P21.5).

Post-hoc ternary on Pythia-160M costs four orders of magnitude of perplexity. This attributes the
damage: per module type, per depth, and cumulatively by depth, plus the residual-stream drift that
carries it. Quick protocol is the first 16,384 tokens; `--full` scores the whole test set.

    python -m bench.pythia_damage            # ~4 min
    python -m bench.pythia_damage --full     # ~30 min
"""

from __future__ import annotations

import argparse
import json
import pathlib

import torch

from bench.hfmodel import NeoX, linear_keys, ppl, quantise_linears_, tokenizer, wikitext_test


def stats(model: NeoX) -> dict:
    """Per-module damage of a flat ternary fit: zero fraction and relative L2 error."""
    out = {}
    for k in linear_keys(model):
        w = model.w[k]
        g = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        q = torch.clamp(torch.round(w / g), -1.0, 1.0) * g
        out[k] = {
            "rows": int(w.shape[0]),
            "zero_frac": round(float((q == 0).float().mean()), 4),
            "rel_l2": round(float((w - q).norm() / w.norm()), 4),
            "row_rms": round(float(w.pow(2).mean().sqrt()), 5),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/hf/pythia-160m")
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--out", default="logs/pythia_damage.json")
    a = ap.parse_args(argv)

    tok = tokenizer(a.path)
    ids = tok.encode(wikitext_test()).ids[: a.tokens]
    base = NeoX(a.path, dtype=torch.float32, device="cuda")
    keep = {k: v.clone() for k, v in base.w.items()}
    res = {}

    def arm(label, only, mode="ternary"):
        base.w = {k: v.clone() for k, v in keep.items()}
        quantise_linears_(base, mode, only)
        r = ppl(base, ids)
        res[label] = {"nll": round(r["nll"], 4), "ppl": round(r["ppl"], 3)}
        print("%-28s ppl %10.3f" % (label, r["ppl"]), flush=True)

    arm("fp32", None, "none")
    arm("int8 all", None, "int8")
    arm("int4 all", None, "int4")
    for mod in ("attention.query_key_value", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"):
        arm("ternary " + mod.replace("attention.", "attn.").replace("mlp.", ""), mod)
    for i in range(base.nl):
        arm("ternary layers.%d only" % i, "layers.%d." % i)
    for i in range(base.nl):
        base.w = {k: v.clone() for k, v in keep.items()}
        for j in range(i + 1):
            quantise_linears_(base, "ternary", "layers.%d." % j)
        r = ppl(base, ids)
        res["cumulative through layer %d" % i] = {"nll": round(r["nll"], 4), "ppl": round(r["ppl"], 3)}
        print("%-28s ppl %10.3f" % ("cumulative l0..l%d" % i, r["ppl"]), flush=True)

    base.w = {k: v.clone() for k, v in keep.items()}
    probe = torch.tensor([ids[:1024]], device="cuda")
    s_fp32 = base.hidden_stds(probe)
    base.w = {k: v.clone() for k, v in keep.items()}
    quantise_linears_(base, "ternary")
    s_tern = base.hidden_stds(probe)
    res["hidden_std_fp32"] = [round(v, 4) for v in s_fp32]
    res["hidden_std_ternary"] = [round(v, 4) for v in s_tern]
    res["hidden_std_ratio"] = [round(b / m, 3) for m, b in zip(s_fp32, s_tern, strict=True)]
    res["module_stats"] = stats(base)
    res["tokens"] = len(ids)

    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("residual std fp32   ", [round(v, 2) for v in s_fp32])
    print("residual std ternary", [round(v, 2) for v in s_tern])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
