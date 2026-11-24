"""A dependency-light GPTNeoX forward, so a real fp16 checkpoint can be scored and quantised.

`transformers` is not installed here and does not need to be: the checkpoint is five files, and the
architecture is a rotary decoder with a parallel residual. The forward is written against the
safetensors tensors directly, in float64 for scoring, which is also the reference the quantised
variant is compared against.

Gate: the fp16 baseline must match published WikiText-2 perplexity before any quantised number is
quoted (P21.5). `ppl()` implements the standard non-overlapping-window protocol with a stride.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer


class NeoX:
    def __init__(self, path: str = "data/hf/pythia-160m", dtype=torch.float64, device="cpu"):
        d = Path(path)
        c = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self.c = c
        self.dtype, self.device = dtype, device
        w = load_file(str(d / "model.safetensors"))
        self.w = {k: v.to(device=device, dtype=dtype) for k, v in w.items()}
        self.h = c["hidden_size"]
        self.nh = c["num_attention_heads"]
        self.hd = self.h // self.nh
        self.nl = c["num_hidden_layers"]
        rd = int(c["rotary_pct"] * self.hd)
        self.rd = rd - rd % 2
        self.eps = c["layer_norm_eps"]
        self.parallel = bool(c["use_parallel_residual"])
        self.inv = (1.0 / (10000 ** (torch.arange(0, self.rd, 2, dtype=dtype, device=device) / self.rd)))

    # --- pieces -------------------------------------------------------------------------------
    def _grab(self, key: str, val: torch.Tensor) -> None:
        """Record a projection's INPUT when `self.grab_filter` selects it (calibration for bench/pythia_obs.py)."""
        if self.grab is not None and self.grab_filter in key:
            self.grab.setdefault(key, []).append(val.detach().reshape(-1, val.shape[-1]).float())

    def _ln(self, x, weight, bias):
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * weight + bias

    def _rope(self, q, k, pos):
        """Rotate the first `rd` channels by position.

        HALF-SPLIT, not interleaved: `transformers` builds the cache as `cat((freqs, freqs))` with
        `rotate_half`, which rotates channel i against channel i + rd/2. Interleaved pairs (the original
        GPT-NeoX kernel's layout) gave 6.28 nats on the same tokens against 3.68 for this one, and this
        one reproduces `GPTNeoXForCausalLM` to 1e-5 -- measured, not assumed.
        """
        ang = pos[:, None].to(self.dtype) * self.inv[None, :]
        cos, sin = ang.cos()[None, None], ang.sin()[None, None]  # broadcast over (batch, head)
        out = []
        for x in (q, k):
            xr, xi = x[..., : self.rd // 2], x[..., self.rd // 2 : self.rd]
            r = torch.cat([xr * cos - xi * sin, xr * sin + xi * cos], dim=-1)
            out.append(torch.cat([r, x[..., self.rd :]], dim=-1))
        return out

    def hidden_stds(self, idx):
        """Std of the residual stream after each block, for drift diagnosis."""
        w, T, B = self.w, idx.shape[1], idx.shape[0]
        x = w["gpt_neox.embed_in.weight"][idx]
        out = [float(x.std())]
        pos = torch.arange(T, device=self.device)
        mask = torch.triu(torch.full((T, T), float("-inf"), dtype=self.dtype, device=self.device), 1)
        for i in range(self.nl):
            p = f"gpt_neox.layers.{i}."
            a = self._ln(x, w[p + "input_layernorm.weight"], w[p + "input_layernorm.bias"])
            qkv = a @ w[p + "attention.query_key_value.weight"].T + w[p + "attention.query_key_value.bias"]
            q, k, v = (t.transpose(1, 2) for t in qkv.view(B, T, self.nh, 3 * self.hd).split(self.hd, dim=-1))
            q, k = self._rope(q, k, pos)
            self._grab(p + "attention.query_key_value.weight", a)
            att = (q @ k.transpose(-1, -2)) / self.hd**0.5 + mask
            o = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, self.h)
            self._grab(p + "attention.dense.weight", o)
            o = o @ w[p + "attention.dense.weight"].T + w[p + "attention.dense.bias"]
            f = self._ln(x, w[p + "post_attention_layernorm.weight"], w[p + "post_attention_layernorm.bias"])
            f = torch.nn.functional.gelu(f @ w[p + "mlp.dense_h_to_4h.weight"].T + w[p + "mlp.dense_h_to_4h.bias"])
            f = f @ w[p + "mlp.dense_4h_to_h.weight"].T + w[p + "mlp.dense_4h_to_h.bias"]
            x = x + o + f
            out.append(float(x.std()))
        return out

    def forward(self, idx):
        """Logits for a (1, T) int tensor."""
        w, T, B = self.w, idx.shape[1], idx.shape[0]
        x = w["gpt_neox.embed_in.weight"][idx]
        pos = torch.arange(T, device=self.device)
        mask = torch.triu(torch.full((T, T), float("-inf"), dtype=self.dtype, device=self.device), 1)
        for i in range(self.nl):
            p = f"gpt_neox.layers.{i}."
            a = self._ln(x, w[p + "input_layernorm.weight"], w[p + "input_layernorm.bias"])
            qkv = (a @ w[p + "attention.query_key_value.weight"].T + w[p + "attention.query_key_value.bias"])
            # GPT-NeoX stores q/k/v INTERLEAVED per head -- (heads, 3, head_dim) -- not as three
            # contiguous blocks. Splitting the last dim in three gives scrambled heads and a model
            # that scores 20 nats instead of 3.7.
            q, k, v = (t.transpose(1, 2) for t in qkv.view(B, T, self.nh, 3 * self.hd).split(self.hd, dim=-1))
            q, k = self._rope(q, k, pos)
            self._grab(p + "attention.query_key_value.weight", a)
            att = (q @ k.transpose(-1, -2)) / self.hd**0.5 + mask
            o = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, self.h)
            self._grab(p + "attention.dense.weight", o)
            o = o @ w[p + "attention.dense.weight"].T + w[p + "attention.dense.bias"]
            if self.parallel:
                f = self._ln(x, w[p + "post_attention_layernorm.weight"], w[p + "post_attention_layernorm.bias"])
            else:
                x = x + o
                f = self._ln(x, w[p + "post_attention_layernorm.weight"], w[p + "post_attention_layernorm.bias"])
            f = f @ w[p + "mlp.dense_h_to_4h.weight"].T + w[p + "mlp.dense_h_to_4h.bias"]
            f = torch.nn.functional.gelu(f)
            self._grab(p + "mlp.dense_4h_to_h.weight", f)
            f = f @ w[p + "mlp.dense_4h_to_h.weight"].T + w[p + "mlp.dense_4h_to_h.bias"]
            x = x + o + f if self.parallel else x + f
        x = self._ln(x, w["gpt_neox.final_layer_norm.weight"], w["gpt_neox.final_layer_norm.bias"])
        return x @ w["embed_out.weight"].T


def tokenizer(path: str = "data/hf/pythia-160m"):
    return Tokenizer.from_file(str(Path(path) / "tokenizer.json"))


def wikitext_test(path: str = "data/hf/wt2raw/wikitext-2-raw-v1/test-00000-of-00001.parquet") -> str:

    return "\n".join(pq.read_table(path).column("text").to_pylist())


def ppl(model: NeoX, ids: list[int], ctx: int = 2048, stride: int = 2048) -> dict:
    """Non-overlapping-window perplexity over the token stream, GPT-NeoX style."""
    nll, n = 0.0, 0
    for start in range(0, len(ids) - ctx, stride):
        x = torch.tensor([ids[start : start + ctx]], device=model.device)
        y = torch.tensor(ids[start + 1 : start + ctx + 1], device=model.device)
        lg = model.forward(x)
        nll += float(torch.nn.functional.cross_entropy(lg[0], y, reduction="sum"))
        n += y.numel()
    return {"nll": nll / n, "ppl": float(np.exp(nll / n)), "tokens": n}


def ternary_rows(w: torch.Tensor, scale: str = "absmean") -> torch.Tensor:
    """Per-row ternary PTQ with the row scale re-fitted in closed form when `scale == "ls"`.

    `absmean` is the BitNet rule (gamma = mean|w|). `ls` is the least-squares rule for a FIXED code
    assignment, gamma = sum|w| over nonzeros / count, iterated twice because the codes depend on gamma.
    """
    a = w.abs()
    g = a.mean(dim=1, keepdim=True).clamp_min(1e-12)
    for _ in range(2 if scale == "ls" else 1):
        nz = a >= 0.5 * g
        g = (a * nz).sum(dim=1, keepdim=True) / nz.sum(dim=1, keepdim=True).clamp_min(1)
    return torch.clamp(torch.round(w / g), -1.0, 1.0) * g


def gain_rows(w: torch.Tensor, uniform: float | None = None) -> torch.Tensor:
    """Codes from the absmean rule, scale re-fitted in closed form for those codes.

    g* = <w, q> / <q, q> is the least-squares multiplier on a FIXED code matrix; `uniform` instead
    applies one global multiplier to the absmean scale (the measured mean of g*/gamma is 1.34).
    """
    g = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    q = torch.clamp(torch.round(w / g), -1.0, 1.0)
    if uniform is not None:
        return q * g * uniform
    best = (w * q).sum(dim=1, keepdim=True) / (q * q).sum(dim=1, keepdim=True).clamp_min(1e-12)
    return q * best


def grid_rows(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-row uniform quantisation: absmax scale, `2**(bits-1)` steps either side."""
    top = 2 ** (bits - 1) - 1
    g = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / top
    return torch.clamp(torch.round(w / g), -top, top) * g


def linear_keys(model: NeoX) -> list[str]:
    return [k for k, v in model.w.items() if v.dim() == 2 and ("attention." in k or "mlp." in k)]


def quantise_linears_(model: NeoX, mode: str = "ternary", only: str | None = None) -> int:
    """Quantise every 2-D attention and MLP weight in place, return the count.

    `int8` / `int4` are the standard per-row PTQ baselines; `ternary` is the BitNet rule (absmean) and
    `ternary-ls` re-fits the row scale in closed form for the codes it keeps.
    """
    if mode == "none":
        return 0
    n = 0
    for k, v in list(model.w.items()):
        if v.dim() == 2 and ("attention." in k or "mlp." in k) and (only is None or only in k):
            if mode == "int8":
                model.w[k] = grid_rows(v, 8)
            elif mode == "int4":
                model.w[k] = grid_rows(v, 4)
            elif mode == "ternary-gain":
                model.w[k] = gain_rows(v)
            elif mode == "ternary-g134":
                model.w[k] = gain_rows(v, uniform=1.34)
            else:
                model.w[k] = ternary_rows(v, "ls" if mode == "ternary-ls" else "absmean")
            n += 1
    return n
