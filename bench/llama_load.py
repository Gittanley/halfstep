"""bench/llama_load.py -- a HuggingFace Llama checkpoint as the state dict `TinyLM` expects.

P12.5 fine-tunes a borrowed base rather than pretraining one, and the base is SmolLM2-135M, which is a
Llama: RMSNorm, SwiGLU, rope at theta 1e5, 9 query heads over 3 KV heads. `trainer/model.py` already
expresses that geometry (`n_kv`, `swiglu`, `pos_enc="rope"`, `rope_theta`), so the work here is names, one
width convention and one permutation:

- names. `model.layers.L.self_attn.{q,k,v,o}_proj` -> `blocks.L.{q,kv,proj}`, `mlp.{gate,up,down}_proj` ->
  `{wg,w1,w2}`. The grouped block stores k and v in ONE matrix, k first, because `_qkv` splits that way.
- width. TinyLM's swiglu branch keeps `h = 2 * ffn // 3 // 32 * 32` hidden channels, so the base's
  `intermediate_size` of 1536 needs `ffn = 2304`, not 1536.
- rope. Llama rotates (i, i + hd/2) by `theta ** (-2i/hd)`; `TinyLM._rope` rotates the adjacent pair
  (2i, 2i + 1) by the same angle. So q and k rows are interleaved per head, and nothing else moves.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from trainer.model import ModelCfg


def config(path: str | Path) -> ModelCfg:
    """The `ModelCfg` that has the same body as this Llama checkpoint's `config.json`."""
    raw = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    if raw.get("architectures") != ["LlamaForCausalLM"]:
        raise SystemExit("only LlamaForCausalLM maps cleanly, got %r" % (raw.get("architectures"),))
    for key in ("attention_bias", "mlp_bias"):
        if raw.get(key):
            raise SystemExit("the tiny block has no bias terms; this checkpoint sets %s" % key)
    if not raw.get("tie_word_embeddings", False):
        raise SystemExit("this loader does not carry a separate output head yet")
    inter = raw["intermediate_size"]
    ffn = 3 * inter // 2
    if 2 * ffn // 3 // 32 * 32 != inter:
        raise SystemExit("intermediate_size %d does not fit the 2/3-width swiglu convention" % inter)
    return ModelCfg(
        vocab=raw["vocab_size"],
        ctx=raw["max_position_embeddings"],
        d=raw["hidden_size"],
        layers=raw["num_hidden_layers"],
        heads=raw["num_attention_heads"],
        n_kv=raw.get("num_key_value_heads", raw["num_attention_heads"]),
        ffn=ffn,
        tied=True,
        swiglu=True,
        norm="rms",
        pos_enc="rope",
        rope_theta=float(raw.get("rope_theta", 10000.0)),
        norm_eps=float(raw["rms_norm_eps"]),
    )


def interleave_rows(w: torch.Tensor, heads: int, hd: int) -> torch.Tensor:
    """Reorder rows so a half-split rope layout becomes the adjacent-pair layout `_rope` uses."""
    half, hd_rows = hd // 2, torch.arange(hd)
    perm = torch.stack((hd_rows[:half], hd_rows[half:])).T.flatten()
    return w.index_select(0, (perm[None, :] + (torch.arange(heads)[:, None] * hd)).flatten())


def state_from_hf(cfg: ModelCfg, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The checkpoint's tensors under the keys `TinyLM.state_dict()` uses."""
    hd = cfg.d // cfg.heads
    kvd = cfg.n_kv * hd
    out = {"emb.weight": tensors["model.embed_tokens.weight"].float()}
    for layer in range(cfg.layers):
        src = "model.layers.%d." % layer
        q = tensors[src + "self_attn.q_proj.weight"].float()
        k = tensors[src + "self_attn.k_proj.weight"].float()
        v = tensors[src + "self_attn.v_proj.weight"].float()
        assert q.shape == (cfg.d, cfg.d) and k.shape == (kvd, cfg.d) and v.shape == (kvd, cfg.d)
        out["blocks.%d.q.weight" % layer] = interleave_rows(q, cfg.heads, hd)
        out["blocks.%d.kv.weight" % layer] = torch.cat((interleave_rows(k, cfg.n_kv, hd), v), dim=0)
        out["blocks.%d.proj.weight" % layer] = tensors[src + "self_attn.o_proj.weight"].float()
        out["blocks.%d.wg.weight" % layer] = tensors[src + "mlp.gate_proj.weight"].float()
        out["blocks.%d.w1.weight" % layer] = tensors[src + "mlp.up_proj.weight"].float()
        out["blocks.%d.w2.weight" % layer] = tensors[src + "mlp.down_proj.weight"].float()
        out["blocks.%d.ln1.weight" % layer] = tensors[src + "input_layernorm.weight"].float()
        out["blocks.%d.ln2.weight" % layer] = tensors[src + "post_attention_layernorm.weight"].float()
    out["lnf.weight"] = tensors["model.norm.weight"].float()
    return out


def load(path: str | Path) -> tuple[ModelCfg, dict[str, torch.Tensor]]:
    """(cfg, state) for a Llama-family checkpoint directory holding `model.safetensors`."""
    cfg = config(path)
    tensors = load_file(str(Path(path) / "model.safetensors"))
    return cfg, state_from_hf(cfg, tensors)
