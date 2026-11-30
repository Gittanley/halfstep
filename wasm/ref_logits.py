"""Reference logits for the WASM kernel check: the exact weights the browser sees, in PyTorch.

The binary carries ternary codes + per-row gamma for the block matrices and per-row int8 for the
embedding and the position table, so the reference model is rebuilt from those same numbers and the
kernel is compared against it position by position.

Run: python -m wasm.ref_logits --src model_ref_codes.npz --out _tmp/ref_logits.npz
"""

import argparse

import numpy as np
import torch

from trainer import q158
from trainer.configs import get
from trainer.export import load_compressed, read_cfg
from trainer.model import TinyLM
from wasm.export_model import int_rows, ternary_codes


def quantised_state(path, emb_bits=8):
    cfg = read_cfg(path) or get("reference").model
    model = TinyLM(cfg)
    load_compressed(path, model)
    sd = model.float().state_dict()
    out = {}
    for layer in range(cfg.layers):
        for name in ("qkv", "proj", "w1", "w2"):
            key = "blocks.%d.%s.weight" % (layer, name)
            codes, gamma = ternary_codes(sd[key])
            rows, cols = codes.shape[0], codes.shape[1] * 4
            q = np.empty((rows, cols), np.int8)
            for lane in range(4):
                q[:, lane::4] = q158.DECODE[(codes >> (2 * lane)) & 3]
            out[key] = torch.from_numpy(q.astype(np.float32) * gamma[:, None])
        for ln in ("ln1", "ln2"):
            for p in ("weight", "bias"):
                out["blocks.%d.%s.%s" % (layer, ln, p)] = sd["blocks.%d.%s.%s" % (layer, ln, p)]
    for key in ("emb.weight", "pos.weight"):
        q, scale = int_rows(sd[key], emb_bits if key == "emb.weight" else 8)
        out[key] = torch.from_numpy(q.astype(np.float32) * scale[:, None])
    out["lnf.weight"] = sd["lnf.weight"]
    out["lnf.bias"] = sd["lnf.bias"]
    return cfg, out


@torch.no_grad()
def logits(cfg, sd, tokens):
    model = TinyLM(cfg)
    model.load_state_dict(sd)
    model.eval()
    ids = torch.tensor([tokens], dtype=torch.long)
    out = model(ids)
    return out[0].float().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="model_ref_codes.npz")
    ap.add_argument("--out", default="_tmp/ref_logits.npz")
    ap.add_argument("--tokens", default="1,2,3,4,5,6,7,8")
    ap.add_argument("--emb-bits", type=int, default=8, choices=(8, 4))
    args = ap.parse_args()
    cfg, sd = quantised_state(args.src, args.emb_bits)
    tokens = [int(t) for t in args.tokens.split(",")]
    ref = logits(cfg, sd, tokens)
    np.savez(args.out, tokens=np.array(tokens), logits=ref)
    print(
        "wrote %s: %d positions, %d vocab, last-pos argmax %d"
        % (args.out, ref.shape[0], ref.shape[1], int(ref[-1].argmax()))
    )


if __name__ == "__main__":
    main()
