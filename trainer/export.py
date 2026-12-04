"""Saving a trained model. fp16 is the default store; ternary is opt-in and carries its measured cost.

Why fp16: measured on a 4.72M-parameter model, stored weight error against the fp32 masters is
0.018% for fp16 and 42.2% for ternary, at 2.00 and 0.258 bytes per parameter. Ternary's error does not
fall as training proceeds (44.7% at step 0, 42.2% at step 200), because it is set by the quantisation
rule rather than by how long the model trains.

What this module can prove: the bytes on disk decode back to exactly what was written, and how far
that is from the fp32 masters. What it cannot prove, and does not claim, is how the difference affects
loss - only a training run answers that.

Two model kinds are exported. The integer device model (`IntMLP`, handle-based layers) carries packed
gamma-scaled codes, which is the only place ternary exists. A torch model has no packed codes, so it
ships as a half-precision state dict and reloads with `TinyLM(cfg).half().load_state_dict(...)`.
"""

import dataclasses
import json
import os

import numpy as np
import torch

from trainer import intops
from trainer.model import ModelCfg
from trainer.q158 import DECODE, pack_bitcos, pack_ternary, unpack_bitcos

FORMATS = ("fp16", "fp32", "ternary")


def _layer_state(layer):
    lib = intops.lib()
    masters = np.zeros((layer.N, layer.K), np.float32)
    rc = lib.chn_copy_d2h(intops._ptr(masters), lib.il_dev_ptr(layer._h, 4), masters.nbytes)
    if rc:
        # an assert here would vanish under python -O and export uninitialised host memory
        raise RuntimeError("chn_copy_d2h of the fp32 masters failed rc=%d" % rc)
    codes = np.zeros((layer.N, layer.K // 4), np.uint8)
    gamma = np.zeros(layer.N, np.float32)
    if _has_ternary(layer):
        assert lib.chn_copy_d2h(intops._ptr(codes), lib.il_dev_ptr(layer._h, 5), codes.nbytes) == 0
        assert lib.chn_copy_d2h(intops._ptr(gamma), lib.il_dev_ptr(layer._h, 7), gamma.nbytes) == 0
    return masters, codes, gamma


def _has_ternary(layer):
    return getattr(layer, "N", 0) and getattr(layer, "K", 0)


def save(model, path, fmt="fp16"):
    """Writes layers in order under a single npz. Returns the file size in bytes."""
    if fmt not in FORMATS:
        raise ValueError("fmt must be one of %r" % (FORMATS,))
    if not hasattr(model, "layers"):
        return _save_torch(model, path, fmt)
    arrays = {}
    for i, layer in enumerate([*model.layers, model.head]):
        masters, codes, gamma = _layer_state(layer)
        if fmt == "fp16":
            arrays["w%d" % i] = masters.astype(np.float16)
        elif fmt == "fp32":
            arrays["w%d" % i] = masters
        else:
            arrays["codes%d" % i] = codes
            arrays["gamma%d" % i] = gamma
    arrays["meta_n_layers"] = np.array([len(model.layers) + 1], np.int32)
    arrays["meta_fmt"] = np.array([fmt])
    np.savez_compressed(path, **arrays)
    return _size(path)


def _save_torch(model, path, fmt):
    """A torch model ships as a state dict. Ternary needs codes the integer model packs, not these."""
    if fmt == "ternary":
        raise ValueError("ternary export needs the integer device model's packed codes")
    cast = (lambda v: v.half()) if fmt == "fp16" else (lambda v: v.float())
    torch.save(
        {
            k: cast(v.detach().cpu()) if v.is_floating_point() else v.detach().cpu()
            for k, v in model.state_dict().items()
        },
        path,
    )
    return _size(path)


def load(path):
    """Returns (fmt, list of (masters_fp32 or None, codes, gamma)) with the layout recorded in the file."""
    with np.load(path, allow_pickle=False) as z:
        fmt = str(z["meta_fmt"][0])
        n = int(z["meta_n_layers"][0])
        out = []
        for i in range(n):
            if fmt == "ternary":
                out.append((None, z["codes%d" % i], z["gamma%d" % i]))
            else:
                out.append((z["w%d" % i].astype(np.float32), None, None))
    return fmt, out


def decode(codes, gamma):
    """Ternary codes plus per-channel scales -> fp32 weights."""
    rows, cols = codes.shape[0], codes.shape[1] * 4
    q = np.empty((rows, cols), np.int8)
    for lane in range(4):
        q[:, lane::4] = DECODE[(codes >> (2 * lane)) & 3]
    return q.astype(np.float32) * gamma[:, None]


def verify(path, model, fmt=None):
    """Round-trip check against the live model. Returns per-layer max abs deviation from the masters.

    fp16/fp32 must reproduce the masters within the format's own rounding; ternary within its
    quantisation. A mismatch here means the file does not describe the model that was trained.
    """
    if not hasattr(model, "layers"):
        return _verify_torch(path, model)
    file_fmt, layers = load(path)
    if fmt is not None and file_fmt != fmt:
        raise AssertionError("file holds %s, not %s" % (file_fmt, fmt))
    deviations = []
    for (masters_f, codes, gamma), layer in zip(layers, [*model.layers, model.head], strict=True):
        live, _, _ = _layer_state(layer)
        got = masters_f if masters_f is not None else decode(codes, gamma)
        if got.shape != live.shape:
            raise AssertionError("shape %r does not match the model's %r" % (got.shape, live.shape))
        deviations.append(float(np.abs(got - live).max()))
    return deviations


def _verify_torch(path, model):
    """Max abs deviation per parameter against the live masters, in state-dict order."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    return [float((sd[k].float() - v.detach().cpu().float()).abs().max()) for k, v in model.state_dict().items()]


def _size(path):
    return os.path.getsize(path)


def _int_table(name, w, bits, arrays, int8_names, scale=None):
    """Integer codes plus one scale per row; 4 bits and below pack two nibbles per byte.

    `scale` overrides the absmax start, which is what a Fisher-weighted scale does: it trades peak error
    for weighted mean-squared error, which is the quantity the loss actually depends on.
    """
    top = 2 ** (bits - 1) - 1
    if scale is None:
        scale = np.abs(w).max(axis=1, keepdims=True) / top
    else:
        scale = np.asarray(scale, dtype=np.float32).reshape(-1, 1)
    scale = scale.copy()
    scale[scale == 0] = 1.0
    codes = np.round(w / scale).clip(-top, top).astype(np.int8)
    if bits <= 4:
        # two 4-bit codes per byte; position within the pair is the low nibble
        flat = codes.astype(np.int16).clip(-top, top) + top
        pair = flat.reshape(-1, 2)
        codes = ((pair[:, 0] | (pair[:, 1] << 4)) & 0xFF).astype(np.uint8).reshape(-1, 1)
        codes = codes.reshape(-1)
    arrays[name] = codes
    arrays[name + "|scale"] = scale.astype(np.float32)
    int8_names.append("%s|%d" % (name, bits))


def save_compressed(model, path, emb_bits=8, emb_hi=None, emb_scale=None, bitcos=False):  # noqa: PLR0912
    """The deployable store for a ternary-trained torch model: packed codes per Linear, fp16 elsewhere.

    A plain state dict of the masters does NOT describe this model. Training ran every Linear through
    `ternary_ste`, whose per-row gamma damps the weight RMS by about a third, and the network learned at
    that scale; loading the un-damped masters scores 7.05 nats against 1.46 for the quantised form.
    The tied embedding is the largest object in the file (66% of it), so it is stored as integer codes
    with one scale per row. Measured on the reference model, post-hoc and without retraining:
    int8 1.4595 -> 1.4596 (9.09 MB), 4 bits -> 1.4723 (7.09 MB), 3 bits -> 1.5356, 2 bits -> 4.3606.
    Those were 16-batch samples (65k tokens); at 2.1M tokens the ratios hold and the absolute loss is
    1.5042 against 1.5169, paired +0.0127 (bench/artifact_bpb.py).
    `bitcos=True` stores ternary blocks as a zero mask plus sign bits instead of 2-bit codes.
    Measured lossless, but worth -0.6% of the block bytes (30 KB of the file) because the block
    bytes already deflate to within 1.2% of the code entropy, so it is off by default.
    bench/pack_price.py is the price of every packing scheme on these codes.
    The knee is 4 bits; `emb_bits` defaults to 8 because a shipped model should not silently lose 0.013
    nats. The positional table also goes to int8, which measured 0.0000 nats.
    `emb_hi` is an array of embedding row indices to keep at 8 bits while the rest go to `emb_bits`:
    ranking rows by diagonal-Fisher energy and keeping the top 15% at int8 measured 7.16 MiB against
    8.86 for uniform int8 at +0.0019 nats, with distinct-3 unchanged (bench/fisher_quant.py). Ranking by
    row norm instead of Fisher does NOT work (+0.0120, back to 4-bit quality), so the mask is computed
    from held-out batches and stored in the file rather than being derivable from the weights.
    """
    # Duck-typed, not isinstance(nn.Linear): a model still wearing its QAT wrappers holds the same
    # Parameters but the wrapper is not a Linear, and every block would be stored as fp16 (42.3 MiB
    # against 5.55 for this model). Embeddings are excluded; they take the integer-table branch.
    # the learned slopes live in an nn.Parameter no Linear owns, so a plain save would drop them silently
    if getattr(getattr(model, "cfg", None), "pos_enc", "table") == "lslope":
        raise SystemExit("pos_enc=lslope has no slot in this exporter; refusing rather than losing the slopes")
    tern = {
        n
        for n, m in model.named_modules()
        if not isinstance(m, torch.nn.Embedding) and isinstance(getattr(m, "weight", None), torch.nn.Parameter)
    }
    arrays, names, int8_names, aliases, bitcos_names = {}, [], [], [], []
    hi_rows = None
    # Depth sharing aliases block weights under several names. Store each storage once and record the
    # alias, or the file carries one full copy per depth (measured: 11.34 MiB against 6.6 MiB).
    first = {}
    for name, p in model.state_dict().items():
        if name.startswith("mtp."):  # training-only auxiliary head; never part of the artifact
            continue
        ptr = p.data_ptr()
        if ptr in first:
            aliases.append(name + "|" + first[ptr])
            continue
        first[ptr] = name
        parent, _, _ = name.rpartition(".")
        w = p.detach().cpu().float().numpy()
        if parent in tern and w.ndim == 2:
            codes, gamma = pack_ternary(w)
            arrays[name] = pack_bitcos(codes) if bitcos else codes
            arrays[name + "|gamma"] = gamma
            names.append(name)
            if bitcos:
                bitcos_names.append(name)
        elif name.endswith(("emb.weight", "pos.weight")):
            if name.endswith("emb.weight") and emb_hi is not None:
                hi = np.zeros(w.shape[0], dtype=bool)
                hi[np.asarray(emb_hi, dtype=np.int64)] = True
                lo_scale = None if emb_scale is None else np.asarray(emb_scale)[~hi]
                _int_table(name, w[~hi], emb_bits, arrays, int8_names, lo_scale)
                _int_table(name + ".hi", w[hi], 8, arrays, int8_names)
                hi_rows = np.flatnonzero(hi).astype(np.int32)
            else:
                _int_table(
                    name,
                    w,
                    8 if name.endswith("pos.weight") else emb_bits,
                    arrays,
                    int8_names,
                    emb_scale if name.endswith("emb.weight") else None,
                )
        else:
            arrays[name] = p.detach().cpu().half().numpy()
    if hi_rows is not None:
        arrays["meta_emb_hi"] = hi_rows
    arrays["meta_ternary"] = np.array(names, dtype="U120")
    if bitcos_names:
        arrays["meta_bitcos"] = np.array(bitcos_names, dtype="U120")
    arrays["meta_int8"] = np.array(int8_names, dtype="U120")
    arrays["meta_alias"] = np.array(aliases, dtype="U120")
    # Shapes do not describe the structure: depth sharing applies one weight at several positions and
    # leaves no trace in the state dict, so a scored artifact must carry its own config.
    cfg = getattr(model, "cfg", None)
    if cfg is not None:
        arrays["meta_cfg"] = np.frombuffer(json.dumps(dataclasses.asdict(cfg), sort_keys=True).encode(), dtype="u1")
    np.savez_compressed(path, **arrays)
    return _size(path)


def read_cfg(path):
    """The ModelCfg a save_compressed file was written from, or None for a file that predates it."""
    with np.load(path, allow_pickle=False) as z:
        if "meta_cfg" not in z.files:
            return None
        return ModelCfg(**json.loads(z["meta_cfg"].tobytes().decode()))


def load_compressed(path, into):
    """Fills `into` (an unquantised torch model of the same config) from a save_compressed file."""
    with np.load(path, allow_pickle=False) as z:
        tern = set(z["meta_ternary"].tolist())
        bitcos = set(z["meta_bitcos"].tolist()) if "meta_bitcos" in z.files else set()
        int8_names = {n.split("|")[0] for n in z["meta_int8"].tolist()} if "meta_int8" in z.files else set()
        aliases = dict(e.split("|") for e in z["meta_alias"].tolist()) if "meta_alias" in z.files else {}
        sd = {}
        for name in z.files:
            if "|" in name or name.startswith("meta_"):
                continue
            if name in tern:
                codes = unpack_bitcos(z[name]) if name in bitcos else z[name]
                sd[name] = torch.from_numpy(decode(codes, z[name + "|gamma"]))
            elif name in int8_names:
                bits = int(dict((n.split("|")[0], n.split("|")[1]) for n in z["meta_int8"].tolist())[name])
                raw = z[name]
                if bits <= 4:
                    top = 2 ** (bits - 1) - 1
                    low = (raw & 0x0F).astype(np.float32) - top
                    high = ((raw >> 4) & 0x0F).astype(np.float32) - top
                    codes = np.empty(low.size + high.size, dtype=np.float32)
                    codes[0::2], codes[1::2] = low, high
                else:
                    codes = raw.astype(np.float32).reshape(-1)
                sd[name] = torch.from_numpy(codes.reshape(z[name + "|scale"].shape[0], -1) * z[name + "|scale"])
            else:
                sd[name] = torch.from_numpy(z[name].astype(np.float32))
        if "meta_emb_hi" in z.files:
            hi_idx = torch.from_numpy(z["meta_emb_hi"].astype(np.int64))
            ref = into.state_dict()["emb.weight"]
            full = torch.zeros(ref.shape, dtype=ref.dtype)  # built on the CPU: the rest of the state dict is
            lo = torch.ones(full.shape[0], dtype=torch.bool)
            lo[hi_idx] = False
            full[hi_idx] = sd["emb.weight.hi"]
            full[lo] = sd["emb.weight"]
            sd["emb.weight"] = full
            del sd["emb.weight.hi"]
        # A low-rank additive patch is stored as two int8 factors and one scale (bench/patch_delta.py):
        # it is applied before the aliases so a depth-shared weight carries it at every depth.
        for name in [n[:-2] for n in z.files if n.endswith("|a")]:
            ab = z[name + "|a"].astype(np.int32) @ z[name + "|b"].astype(np.int32)
            sd[name] = sd[name] + torch.from_numpy(ab.astype(np.float32) * float(z[name + "|dscale"]))
        for name, src in aliases.items():
            sd[name] = sd[src]
    into.load_state_dict(sd)
    return into
