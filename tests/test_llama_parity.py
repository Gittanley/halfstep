"""P12.12: the borrowed base -- SmolLM2-135M's tensors, measured against `transformers`.

`bench/llama_load.py` maps a Llama checkpoint onto `TinyLM` with three conversions: names, the 2/3-width
SwiGLU FFN (`ffn = 3 * intermediate / 2`), and a per-head row interleave on q and k because Llama
rotates (i, i + hd/2) while `TinyLM._rope` rotates the adjacent pair (2i, 2i + 1). Each can be wrong
without crashing, so the gate is the loaded model's logits against `transformers`' own on 256 fixed
tokens.

The gate is 1e-4 here, unlike `tests/test_wasm_rope_gqa.py`, because this is the checkpoint's own
weights and not a random init: random init pushes the fp32 reassociation to 4e-3 (2.5e-3 relative) on
small cancelling logits, while a trained model keeps it near 2e-7 of the logit scale. The mutant below
is the tooth: drop the interleave and the diff must leave that floor by a wide margin.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import pathlib

import pytest
import torch

from bench import llama_load
from trainer.model import TinyLM

HF = pathlib.Path("_tmp/smol135")
pytestmark = [
    pytest.mark.skipif(not HF.exists(), reason="SmolLM2-135M checkpoint not on disk"),
    pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="transformers not installed"),
]
GATE = 1e-4
TOKENS = 256


def _ids(n: int = TOKENS, vocab: int = 49152, seed: int = 0) -> torch.Tensor:
    """A fixed prompt: ids drawn once, wide enough to hit many embeddings and offsets."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (1, n), generator=g)


def _tensor_logits(cfg, state, x):
    model = TinyLM(cfg).eval()
    model.load_state_dict(state)
    with torch.no_grad():
        return model(x)


def _hf_logits(x):
    from transformers import LlamaForCausalLM

    model = LlamaForCausalLM.from_pretrained(str(HF), dtype=torch.float32).eval()
    with torch.no_grad():
        return model(x).logits


def _worst(a, b) -> float:
    return (a - b).abs().max().item()


def test_smol135_maps_to_the_flagship_body():
    cfg = llama_load.config(HF)
    assert (cfg.d, cfg.layers, cfg.heads, cfg.n_kv, cfg.ffn) == (576, 30, 9, 3, 2304)
    assert (cfg.vocab, cfg.ctx) == (49152, 8192)
    assert cfg.swiglu and cfg.tied and cfg.norm == "rms" and cfg.pos_enc == "rope"
    assert cfg.rope_theta == 100000.0, "SmolLM2 rotates at theta 1e5, the tiny default is 1e4"
    assert cfg.norm_eps == 1e-5, "SmolLM2 norms at 1e-5; torch's RMSNorm default is 1.19e-7"
    assert sum(p.numel() for p in TinyLM(cfg).parameters()) == 134_515_008


def test_the_borrowed_base_reproduces_transformers():
    cfg, state = llama_load.load(HF)
    x = _ids()
    ref = _hf_logits(x)
    ours = _tensor_logits(cfg, state, x)
    floor = _worst(ours, ref)
    assert ours.shape == ref.shape
    assert floor <= GATE, "smol135 parity %.3e over %d positions" % (floor, x.shape[1])
    assert (ours.argmax(-1) == ref.argmax(-1)).all()
    print("smol135: max |diff| %.3e over %d positions" % (floor, x.shape[1]))


def test_the_tolerated_norm_epsilon_is_load_bearing():
    """1e-5 against torch's 1.19e-7 moves the logits 1.17e-02, 117x the gate: eps is not a detail."""
    cfg, state = llama_load.load(HF)
    x = _ids(64)
    ref = _hf_logits(x)
    right, wrong = _worst(_tensor_logits(cfg, state, x), ref), _worst(
        _tensor_logits(dataclasses.replace(cfg, norm_eps=0.0), state, x), ref
    )
    assert right <= GATE, "the eps from config.json must pass, got %.3e" % right
    assert wrong > 50 * GATE, "eps 1.19e-7 came back %.3e, gate %.0e" % (wrong, GATE)
    print("norm eps: %.3e at 1e-5 vs %.3e at torch's default (%.0fx)" % (right, wrong, wrong / right))


def test_dropping_the_rope_interleave_breaks_the_parity():
    cfg, state = llama_load.load(HF)
    x = _ids(64)
    ref = _hf_logits(x)
    hd, kvd = cfg.d // cfg.heads, cfg.n_kv * (cfg.d // cfg.heads)
    bad = dict(state)
    for layer in range(cfg.layers):
        q, kv = "blocks.%d.q.weight" % layer, "blocks.%d.kv.weight" % layer
        bad[q] = llama_load.interleave_rows(state[q], cfg.heads, hd)  # rows permuted twice: identity
        bad[kv] = torch.cat(
            (
                llama_load.interleave_rows(state[kv][:kvd], cfg.n_kv, hd),
                state[kv][kvd:],
            ),
            dim=0,
        )
    good, wrong = _worst(_tensor_logits(cfg, state, x), ref), _worst(_tensor_logits(cfg, bad, x), ref)
    assert good <= GATE, "the unpermuted load must pass, got %.3e" % good
    assert wrong > 50 * GATE, "un-interleaved rope logits came back %.3e, gate %.0e" % (wrong, GATE)
    print("interleave mutant: %.3e vs %.3e on the straight load (%.0fx)" % (wrong, good, wrong / good))
