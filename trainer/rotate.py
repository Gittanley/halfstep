"""Exact rotation of the residual stream, so every GEMM input becomes incoherent.

Idea K (QuaRot-style incoherence) is normally described as approximate and applied post hoc. For this
model it is exact: a global orthogonal `H` on the residual basis and a per-head `Hh` on the attention
head basis commute through every operation in the block (mean and variance are rotation invariant, the
LayerNorm gain and bias rotate with the basis, softmax scores are invariant because (qH)(kH)^T = q k^T,
and GELU sits between w1 and w2 where the basis is already dropped). So the rotated model is the SAME function, and
`test_rotation_is_the_same_model` pins the loss for that reason, not as a tolerance.

Why it matters: per-tensor (static) int8 activation scales are only usable if the per-token absmax is
stable. Rotating the residual stream makes each channel a mixture of all channels, which flattens that
distribution. That is the prerequisite for deleting the 98 absmax kernels per training step, and for
`nn.Linear`-level INT8 without dynamic scales.
"""

import torch


def hadamard(n, dtype=torch.float32):
    """Normalised Sylvester Hadamard, n a power of two: H @ H.T == I."""
    if n & (n - 1):
        raise ValueError("hadamard needs a power of two, got %d" % n)
    h = torch.ones(1, 1, dtype=dtype)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / n**0.5


def _blk(h, reps):
    """Block-diagonal 'reps' copies of h."""
    n = h.shape[0]
    out = torch.zeros(n * reps, n * reps, dtype=h.dtype, device=h.device)
    for i in range(reps):
        out[i * n : (i + 1) * n, i * n : (i + 1) * n] = h
    return out


@torch.no_grad()
def fold_ln_gains(model):
    """Multiply each LayerNorm gain into the weight it feeds, then set the gain to 1.

    An elementwise per-channel gain cannot be expressed in a rotated basis: `diag(g) @ H` is not
    `H @ diag(g')` for any g' unless g is constant. Folding the gain forward into the linear is
    exact (it multiplies the same product of terms), so it is the price of an exact rotation.
    """
    seen = set()
    for b in model.blocks:
        if id(b) in seen:
            continue
        seen.add(id(b))
        b.qkv.weight.mul_(b.ln1.weight[None, :])
        b.ln1.weight.fill_(1.0)
        b.w1.weight.mul_(b.ln2.weight[None, :])
        if getattr(b, "wg", None) is not None:
            b.wg.weight.mul_(b.ln2.weight[None, :])
        b.ln2.weight.fill_(1.0)
    return model


def require_exact(cfg):
    """Refuse the configs where the in-place rewrite would crash or stop being a reparameterisation.

    Exactness rests on the plain block: one fused `qkv`, `w1`/`w2`, learned gains only on `ln1`/`ln2`, and
    no per-head position-dependent rotation. Everything else is either an AttributeError at startup (MoE
    builds `moe`, GQA builds `q`/`kv`) or a different model (RoPE's per-head rotation does not commute with
    the head basis, and `subln`'s `sn1`/`sn2` gains are neither folded nor rotated).
    """
    bad = {
        "n_experts > 1": cfg.n_experts > 1,
        "n_kv < heads": bool(cfg.n_kv) and cfg.n_kv < cfg.heads,
        "pos_enc=rope": cfg.pos_enc == "rope",
        "subln": cfg.subln,
    }
    why = [name for name, on in bad.items() if on]
    if why:
        raise ValueError("--rot is only exact on the plain block; unsupported with " + ", ".join(why))


@torch.no_grad()
def rotate_model(model, h=None, hh=None):
    """Rotate the model in place into the basis x' = x @ H. Returns the matrices used."""
    cfg = model.cfg
    if not cfg.rot:
        raise ValueError("rotation needs cfg.rot, else lnf reads the rotated basis and the tied head changes")
    require_exact(cfg)
    fold_ln_gains(model)
    dev, dt = model.emb.weight.device, model.emb.weight.dtype
    h = hadamard(cfg.d).to(dev, dt) if h is None else h
    hh = hadamard(cfg.d // cfg.heads).to(dev, dt) if hh is None else hh
    ht = h.t()
    heads = cfg.heads
    hb_heads = _blk(hh, heads)
    hb3 = _blk(hh, 3 * heads)

    # emb and pos stay in the original basis: they are the basis boundary, and the tied head reads
    # the same matrix. The token stream is rotated on entry to the blocks instead.
    model.rot_in.copy_(h)
    model.rot_back.copy_(ht)
    for ln in (m for b in model.blocks for m in (b.ln1, b.ln2)):
        if getattr(ln, "bias", None) is not None:
            ln.bias.copy_(ht @ ln.bias)
    seen = set()
    for b in model.blocks:
        if id(b) in seen:
            continue
        seen.add(id(b))
        b.qkv.weight.copy_(hb3.t() @ b.qkv.weight @ h)
        b.proj.weight.copy_(ht @ b.proj.weight @ hb_heads)
        b.w1.weight.copy_(b.w1.weight @ h)
        b.w2.weight.copy_(ht @ b.w2.weight)
        if getattr(b, "wg", None) is not None:
            b.wg.weight.copy_(b.wg.weight @ h)
    if getattr(model, "head", None) is not None:
        model.head.weight.copy_(ht @ model.head.weight)
    if getattr(model, "page_w", None) is not None:
        model.page_w.copy_(model.page_w @ h)
    return h, hh


@torch.no_grad()
def residual_stats(model, batches, device=None):
    """Per-token absmax of the residual stream, and the error of one static per-tensor int8 scale."""
    dev = device or next(model.parameters()).device
    caught = []

    def hook(_mod, inp, _out):
        caught.append(inp[0].detach())

    handles = [b.ln1.register_forward_hook(hook) for b in model.blocks]
    try:
        for x, _y in batches:
            model(x.to(dev))
    finally:
        for hd in handles:
            hd.remove()
    absmax, sq_err, sq_x, n = [], 0.0, 0.0, 0
    for a in caught:
        rows = a.reshape(-1, a.shape[-1])
        absmax.append(rows.abs().amax(1))
        scale = (rows.abs().amax() / 127).clamp_min(1e-8)
        q = torch.clamp(torch.round(rows / scale), -127, 127) * scale
        sq_err += (q - rows).pow(2).sum().item()
        sq_x += rows.pow(2).sum().item()
        n += rows.numel()
    am = torch.cat(absmax)
    return {"absmax_mean": am.mean().item(),
            "absmax_cv": (am.std() / am.mean()).item(),
            "absmax_max_ratio": (am.max() / am.median()).item(),
            "static_int8_rel_l2": (sq_err / sq_x) ** 0.5,
            "tokens": n // a.shape[-1] if caught else 0}
