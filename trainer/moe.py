"""trainer/moe.py -- sparse FFN: `n_experts` full-width experts, top-k routing, one shared expert.

Why this exists: the 1B path (docs/superpowers/specs/2026-11-21-1b-bitnet-kaggle-design.md) grows a
dense BitNet into a sparse one by replicating the FFN. Params grow with `n_experts`; compute grows with
`top_k` + the shared expert. That is the only shape that fits 1B parameters inside a T4's compute
budget, because a dense 1B needs ~55 weeks of free Kaggle quota and a 1B-total/180M-active one needs
1-3.

Routing is computed in fp32 regardless of the model dtype: the router is a 64x16-style matrix whose
softmax is the one place where fp16 rounding changes which expert a token reaches.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(d, ffn):
    return nn.Sequential(nn.Linear(d, ffn, bias=False), nn.GELU(), nn.Linear(ffn, d, bias=False))


class MoEFFN(nn.Module):
    """Top-k routed FFN. Caller adds `cfg.moe_aux * aux` to the loss so the router stays balanced.

    `total_params` equals `n_experts` dense FFNs plus the shared one, by construction: experts are full
    width, not slices of one dense FFN. That is the whole point -- a 1B-total model whose *active*
    parameters are ~1/n_experts of its storage.
    """

    def __init__(self, d, ffn, n_experts, top_k=2, shared=True):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError("top_k %d outside 1..%d" % (top_k, n_experts))
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([_mlp(d, ffn) for _ in range(n_experts)])
        self.shared = _mlp(d, ffn) if shared else None

    def forward(self, x):
        """Returns (out, aux). aux is the Switch-style load-balance term, 1.0 when routing is uniform."""
        B, T, D = x.shape
        flat = x.reshape(-1, D)
        logits = F.linear(flat.float(), self.router.weight.float())
        probs = logits.softmax(dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            hit = topi == e                      # (N, top_k)
            w = (topv * hit).sum(dim=-1)         # combined gate for every token that chose e
            sel = w > 0
            if bool(sel.any()):
                out[sel] = out[sel] + expert(flat[sel]) * w[sel].unsqueeze(-1)
        if self.shared is not None:
            out = out + self.shared(flat)

        # load balance over the FIRST choice only: counting both choices would count every token twice
        first = F.one_hot(topi[:, 0], self.n_experts).float()
        assigned = first.mean(dim=0)                       # fraction of tokens per expert
        aux = self.n_experts * (assigned * probs.mean(dim=0)).sum()
        return out.view(B, T, D), aux
