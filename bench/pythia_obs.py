"""Best-case ternary solver, priced on Pythia-160M without training anything.

Answers the "closed-form minimum-output-error ternary solver" idea: greedy error feedback
(OBS / GPTQ) on the calibration Hessian gives the best output error a 3-level weight set can
reach, and that bounds every solver. Compared against the absmean codes the PTQ ladder used.

Reported per matrix: output relative L2 error of the layer, ||X(W-Q)^T|| / ||XW^T||.
Damage tracks the SQUARE of that error, so a solver that halves it buys at most 4x PPL.
"""

from __future__ import annotations

import json
import sys
import time

import torch

from bench.hfmodel import NeoX, tokenizer, wikitext_test

CTX = 2048
SEQ = 4


def hessian(x: torch.Tensor, lam: float = 1e-2) -> torch.Tensor:
    h = (x.T @ x) / x.shape[0]
    return h + torch.eye(h.shape[0], device=x.device, dtype=x.dtype) * lam * h.diagonal().mean()


def absmean(w: torch.Tensor) -> torch.Tensor:
    g = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.clamp(torch.round(w / g), -1.0, 1.0) * g


def obs(w: torch.Tensor, hinv: torch.Tensor) -> torch.Tensor:
    """Greedy error feedback: quantise a column, push its error into the columns still to come."""
    q = torch.empty_like(w)
    w = w.clone().float()
    g = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    diag = hinv.diagonal().clone().clamp_min(1e-12)
    for j in range(w.shape[1]):
        col = torch.clamp(torch.round(w[:, j : j + 1] / g), -1.0, 1.0) * g
        q[:, j : j + 1] = col
        err = (w[:, j : j + 1] - col) / diag[j]
        w[:, j + 1 :] -= err @ hinv[j : j + 1, j + 1 :]
        w[:, j : j + 1] = col
    return q


def main(argv: list[str]) -> None:
    tags = argv or ["layers.0.mlp.dense_4h_to_h", "layers.0.attention.query_key_value"]
    model = NeoX(device="cuda", dtype=torch.float32)
    tok = tokenizer()
    ids = torch.tensor(tok.encode(wikitext_test()).ids, device="cuda")

    rows = []
    for tag in tags:
        t0 = time.time()
        model.grab_filter, model.grab = tag, {}
        with torch.no_grad():
            for i in range(0, CTX * SEQ, CTX):
                model.forward(ids[i : i + CTX].view(1, CTX))
        acts = {k: torch.cat(v) for k, v in model.grab.items()}
        model.grab = None
        for k, x in acts.items():
            w = model.w[k].float()
            hinv = torch.cholesky_inverse(torch.linalg.cholesky(hessian(x)))
            q0, q1 = absmean(w), obs(w, hinv)
            ref = x @ w.T
            e0 = float((x @ q0.T - ref).pow(2).sum() / ref.pow(2).sum()) ** 0.5
            e1 = float((x @ q1.T - ref).pow(2).sum() / ref.pow(2).sum()) ** 0.5
            rows.append(
                {
                    "key": k,
                    "tokens": int(x.shape[0]),
                    "d_in": int(w.shape[1]),
                    "w_rel_l2": {
                        "absmean": float((q0 - w).pow(2).sum().div(w.pow(2).sum()).sqrt()),
                        "obs": float((q1 - w).pow(2).sum().div(w.pow(2).sum()).sqrt()),
                    },
                    "out_rel_l2": {"absmean": e0, "obs": e1},
                    "zero_frac": {
                        "absmean": float((q0 == 0).float().mean()),
                        "obs": float((q1 == 0).float().mean()),
                    },
                    "out_ratio": e0 / max(e1, 1e-9),
                    "sec": round(time.time() - t0, 1),
                }
            )
            print("%s out_rel_l2 absmean %.4f obs %.4f -> %.2fx" % (k, e0, e1, e0 / max(e1, 1e-9)), flush=True)
    with open("logs/pythia_obs.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    if rows:
        best = max(r["out_ratio"] for r in rows)
        print("best output-error gain %.2fx -> PPL gain at most %.1fx" % (best, best**2))


if __name__ == "__main__":
    main(sys.argv[1:])
