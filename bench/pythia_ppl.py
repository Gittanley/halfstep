"""WikiText-2 perplexity of a real GPT-NeoX checkpoint, scored by `bench.hfmodel`.

The loader is validated against `GPTNeoXForCausalLM` to 1e-5 on identical tokens, so this number is a
reference any quantised variant has to be compared against on the SAME token stream.

    python -m bench.pythia_ppl --device cuda --dtype float32 --out logs/pythia_ppl.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch

from bench.hfmodel import NeoX, ppl, quantise_linears_, tokenizer, wikitext_test


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/hf/pythia-160m")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument(
        "--quant",
        default="none",
        choices=["none", "int8", "int4", "ternary", "ternary-ls", "ternary-gain", "ternary-g134"],
        help="post-hoc ternary on every attention and MLP matrix (T13.5 / P21.5)",
    )
    ap.add_argument("--keep8", default="", help="comma-separated layer indices kept at int8 (rest ternary)")
    ap.add_argument("--out", default="logs/pythia_ppl.json")
    a = ap.parse_args(argv)

    tok = tokenizer(a.path)
    ids = tok.encode(wikitext_test()).ids
    dtype = {"float32": torch.float32, "float64": torch.float64}[a.dtype]
    model = NeoX(a.path, dtype=dtype, device=a.device)
    orig = {k: v.clone() for k, v in model.w.items()}
    n_q = 0
    if a.quant != "none":
        n_q = quantise_linears_(model, a.quant)
    if a.keep8:
        for i in a.keep8.split(","):
            tag = f"layers.{int(i)}."
            model.w.update({k: v for k, v in orig.items() if tag in k})
            n_q += quantise_linears_(model, "int8", tag)
    t0 = time.time()
    r = ppl(model, ids, ctx=a.ctx)
    r.update(model=a.path, dtype=a.dtype, device=a.device, quant=a.quant, quantised=n_q, sec=round(time.time() - t0, 1))
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    print("nll %.4f ppl %.3f over %d tokens in %.1f s -> %s" % (r["nll"], r["ppl"], r["tokens"], r["sec"], a.out))


if __name__ == "__main__":
    main()
