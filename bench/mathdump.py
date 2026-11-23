"""Dump one real training step as executable numpy math, straight from an execution trace.

`torch.fx.experimental.proxy_tensor.make_fx` records every aten op the step actually runs, forward and
backward, with real shapes. This module walks that graph and emits a self-contained numpy program:
`forward_math.py` (parameters in, loss out) and `backward_math.py` (the same graph tail that produces
gradients). The emitted code is verified against torch's own loss and gradients before it is written.

Why the trace needs the math SDPA backend: the fused attention kernel is one opaque node. Under
`SDPBackend.MATH` it lowers to bmm + softmax + where, which is the arithmetic we want to read.

    python -m bench.mathdump                # micro rung, emit + verify
    python -m bench.mathdump --rung small   # any LADDER rung
"""

import argparse
import math
import pathlib
import re

import numpy as np
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.attention import SDPBackend, sdpa_kernel

from trainer.configs import get
from trainer.model import TinyLM

OUT = pathlib.Path("_tmp/mathdump")

LIB = """
import numpy as np

def ln(x, shape, w, b, eps):
    m = x.mean(-1, keepdims=True)
    r = 1.0 / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + eps)
    y = (x - m) * r
    return y * w + b, m[..., 0], r[..., 0]

def lnb(g, x, shape, mean, rstd, w, b, mask):
    xh = (x - mean[..., None]) * rstd[..., None]
    dx = g * w if w is not None else g
    dxh = dx - dx.mean(-1, keepdims=True) - xh * (dx * xh).mean(-1, keepdims=True)
    flat = x.shape[-1]
    dw = (g * xh).reshape(-1, flat).sum(0) if mask[0] else None
    db = g.reshape(-1, flat).sum(0) if mask[1] else None
    return dxh * rstd[..., None], dw, db

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))

def gelu_bwd(g, x):
    t = np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3))
    return g * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * np.sqrt(2.0 / np.pi) * (1.0 + 3 * 0.044715 * x ** 2))

def softmax(x, dim=-1):
    e = np.exp(x - x.max(dim, keepdims=True))
    return e / e.sum(dim, keepdims=True)

def softmax_bwd(g, out, dim):
    return out * (g - (g * out).sum(dim, keepdims=True))

def log_softmax(x, dim):
    s = x - x.max(dim, keepdims=True)
    return s - np.log(np.exp(s).sum(dim, keepdims=True))

def log_softmax_bwd(g, out, dim):
    return g - np.exp(out) * g.sum(dim, keepdims=True)

def nll_fwd(x, target, reduction, ignore):
    sel = np.arange(len(target))
    if reduction == 1:
        return -x[sel, target].mean(), np.float32(1.0)
    return -x[sel, target], np.float32(1.0)

def nll_bwd(g, x, target, reduction, ignore, total):
    out = np.zeros_like(x)
    sel = np.arange(len(target))
    out[sel, target] = -1.0 / len(target) if reduction == 1 else -1.0
    return out * g

def emb_bwd(g, idx, n, pad, scale):
    out = np.zeros((n, g.shape[-1]), dtype=g.dtype)
    np.add.at(out, idx.reshape(-1), g.reshape(-1, g.shape[-1]))
    return out

def split(x, sizes, dim):
    if isinstance(sizes, int):
        n = x.shape[dim] // sizes
        sizes = [sizes] * n
    return tuple(np.split(x, np.cumsum(sizes)[:-1], axis=dim))

import types
L = types.SimpleNamespace(ln=ln, lnb=lnb, gelu=gelu, gelu_bwd=gelu_bwd, softmax=softmax,
                          softmax_bwd=softmax_bwd, log_softmax=log_softmax,
                          log_softmax_bwd=log_softmax_bwd, nll_fwd=nll_fwd, nll_bwd=nll_bwd,
                          emb_bwd=emb_bwd, split=split)
"""

EMIT = {}


def op(name):
    def wrap(fn):
        EMIT[name] = fn
        return fn

    return wrap


@op("getitem")
def _(a, _kw):
    return "%s[%s]" % (a[0], a[1])


@op("view.default")
@op("_unsafe_view.default")
def _(a, _kw):
    return "np.reshape(%s, %s)" % (a[0], a[1])


@op("t.default")
def _(a, _kw):
    return "%s.T" % a[0]


@op("transpose.int")
def _(a, _kw):
    return "np.swapaxes(%s, %s, %s)" % (a[0], a[1], a[2])


@op("mm.default")
@op("bmm.default")
def _(a, _kw):
    return "(%s @ %s)" % (a[0], a[1])


@op("add.Tensor")
def _(a, _kw):
    return "(%s + %s)" % (a[0], a[1])


@op("mul.Scalar")
def _(a, _kw):
    return "(%s * %s)" % (a[0], a[1])


@op("expand.default")
def _(a, _kw):
    return "np.broadcast_to(%s, %s).copy()" % (a[0], a[1])


@op("clone.default")
@op("alias.default")
@op("detach.default")
@op("contiguous.default")
def _(a, _kw):
    return a[0]


@op("native_layer_norm.default")
def _(a, _kw):
    return "L.ln(%s, %s, %s, %s, %s)" % tuple(a)


@op("native_layer_norm_backward.default")
def _(a, _kw):
    return "L.lnb(%s, %s, %s, %s, %s, %s, %s, %s)" % tuple(a)


@op("split.Tensor")
def _(a, _kw):
    return "L.split(%s, %s, %s)" % tuple(a)


@op("cat.default")
def _(a, _kw):
    return "np.concatenate(%s, axis=%s)" % (a[0], a[1])


@op("gelu.default")
def _(a, _kw):
    return "L.gelu(%s)" % a[0]


@op("gelu_backward.default")
def _(a, _kw):
    return "L.gelu_bwd(%s, %s)" % tuple(a)


@op("embedding.default")
def _(a, _kw):
    return "%s[%s]" % tuple(a)


@op("embedding_dense_backward.default")
def _(a, _kw):
    return "L.emb_bwd(%s, %s, %s, %s, %s)" % tuple(a)


@op("arange.start")
def _(a, _kw):
    return "np.arange(%s)" % ", ".join(a)


@op("unsqueeze.default")
def _(a, _kw):
    return "np.expand_dims(%s, %s)" % tuple(a)


@op("_log_softmax.default")
def _(a, _kw):
    return "L.log_softmax(%s, %s)" % (a[0], a[1])


@op("_log_softmax_backward_data.default")
def _(a, _kw):
    return "L.log_softmax_bwd(%s, %s, %s)" % (a[0], a[1], a[2])


@op("nll_loss_forward.default")
def _(a, _kw):
    return "L.nll_fwd(%s, %s, %s, %s)" % (a[0], a[1], a[3], a[4])


@op("nll_loss_backward.default")
def _(a, _kw):
    return "L.nll_bwd(%s, %s, %s, %s, %s, %s)" % (a[0], a[1], a[2], a[4], a[5], a[6])


@op("sum.dim_IntList")
def _(a, _kw):
    ax = "tuple(%s)" % a[1] if a[1].startswith("[") else a[1]
    return "%s.sum(axis=%s, keepdims=%s)" % (a[0], ax, a[2])


@op("squeeze.dim")
def _(a, _kw):
    return "np.squeeze(%s, axis=%s)" % (a[0], a[1])


@op("ones_like.default")
def _(a, _kw):
    return "np.ones_like(%s)" % a[0]


@op("scalar_tensor.default")
def _(a, _kw):
    return "np.float32(%s)" % a[0]


@op("ones.default")
def _(a, _kw):
    return "np.ones(%s, dtype=bool)" % a[0]


@op("tril.default")
def _(a, _kw):
    return "np.tril(%s)" % a[0]


@op("where.self")
def _(a, _kw):
    return "np.where(%s, %s, %s)" % tuple(a)


@op("_safe_softmax.default")
def _(a, _kw):
    return "L.softmax(%s, %s)" % (a[0], a[1])


@op("_softmax_backward_data.default")
def _(a, _kw):
    return "L.softmax_bwd(%s, %s, %s)" % (a[0], a[1], a[2])


def _num(v):
    return "float('%s')" % v if math.isnan(v) or math.isinf(v) else repr(v)


def _const(v):
    if isinstance(v, (torch.dtype, torch.device)):
        return {torch.float32: "np.float32", torch.bool: "np.bool_"}.get(v)
    if isinstance(v, torch.Tensor) and v.numel() == 1:
        return "np.float32(%s)" % _num(float(v))
    if isinstance(v, torch.Tensor):
        return "np.array(%r, dtype=np.float32)" % v.tolist()
    if isinstance(v, (list, tuple)):
        return "[%s]" % ", ".join(_const(x) or "None" for x in v)
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return _num(v)
    return repr(v)


def ref(x):
    if isinstance(x, torch.fx.Node):
        return "v_" + x.name.replace(".", "_")
    if isinstance(x, (list, tuple)) and any(isinstance(i, torch.fx.Node) for i in x):
        return "[%s]" % ", ".join(ref(i) for i in x)
    s = _const(x)
    return "0" if s is None else s


def emit(gm, path, title, fname="step"):
    lines = [
        '"""%s' % title,
        "",
        "Generated by `python -m bench.mathdump` from a real execution trace.",
        "Every line is one aten op that ran, reshaped into numpy. Do not edit by hand.",
        '"""',
        LIB,
        "",
    ]
    argnames = [n.name.replace(".", "_") for n in gm.graph.nodes if n.op == "placeholder"]
    args = [a for a in argnames if not a.startswith("mod")]
    lines.append("def %s(P, %s):" % (fname, ", ".join(args)))
    used = set()
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            if not n.name.startswith("mod"):
                lines.append("    v_%s = %s" % (n.name, n.name))
            continue
        if n.op == "get_attr":
            t = getattr(gm, n.target)
            lines.append(
                '    v_%s = P["%s"]  # (%s)' % (n.name, n.target, ", ".join(str(s) for s in t.shape))
            )
            used.add(n.target)
            continue
        if n.op == "output":
            out = n.args[0]
            parts = [ref(out)] if isinstance(out, torch.fx.Node) else [ref(x) for x in out]
            lines.append("    return %s" % ", ".join(parts))
            continue
        tgt = str(n.target)
        key = tgt.replace("aten.", "").replace("<built-in function ", "").replace(">", "")
        fn = EMIT.get(key)
        if fn is None:
            raise SystemExit("no emission rule for %s (node %s)" % (tgt, n.name))
        a = [ref(x) for x in n.args]
        expr = fn(a, n.kwargs)
        shape = getattr(n.meta.get("tensor_meta", None), "shape", None)
        comment = "  # (%s)" % ", ".join(str(s) for s in shape) if shape else ""
        if key in ("mm.default", "bmm.default"):
            a0 = getattr(n.args[0].meta.get("tensor_meta", None), "shape", None)
            if shape and a0:
                comment += " %.3fM-MAC" % (int(np.prod(shape)) * int(a0[-1]) / 1e6)
        lines.append("    v_%s = %s%s" % (n.name, expr, comment))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return used, args


def trace(rung="micro", batch=2, seq=32, dev="cpu", model=None):
    model = TinyLM(get(rung).model).to(dev) if model is None else model
    x = torch.randint(0, model.cfg.vocab, (batch, seq), device=dev)
    y = torch.randint(0, model.cfg.vocab, (batch, seq), device=dev)

    def step(mod, xa, ya):
        loss = mod.loss(mod(xa), ya)
        grads = torch.autograd.grad(loss, [p for p in mod.parameters() if p.requires_grad])
        return loss, grads

    with sdpa_kernel([SDPBackend.MATH]):
        gm = make_fx(step, tracing_mode="real")(model, x, y)
    ref_out = step(model, x, y)
    return gm, model, x, y, ref_out


def trace_fwd(rung="micro", batch=2, seq=32, model=None):
    model = TinyLM(get(rung).model) if model is None else model
    x = torch.randint(0, model.cfg.vocab, (batch, seq))
    with sdpa_kernel([SDPBackend.MATH]):
        gm = make_fx(lambda mod, xa: mod(xa), tracing_mode="real")(model, x)
        ref = model(x)
    return gm, x, ref


CSE_LINE = re.compile(r"^(\s+)v_(\S+) = (.+?)(\s+#.*)?$")


def cse(path, out_path):
    """Common-subexpression elimination on the dumped SSA, with the MAC count it removes.

    The trace is an execution record, not optimised code: if the backward re-derives a value the forward
    already had (or two gradient paths share a product), the same expression appears twice. Anything
    removed here is arithmetic the step does not need; the rewrite is written out and re-verified.
    """
    seen = {}
    removed = 0
    saved = 0
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        m = CSE_LINE.match(line)
        if m is None:
            out.append(line)
            continue
        indent, name, expr, comment = m.groups()
        key = " ".join(expr.split())
        if key in seen:
            out.append("%sv_%s = v_%s%s" % (indent, name, seen[key], comment or ""))
            removed += 1
            saved += _macs(expr, comment)
            continue
        seen[key] = name
        out.append(line)
    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return removed, saved


def assoc(path):
    """Search chained matmuls for a cheaper association, using the shapes the trace recorded.

    (A@B)@C and A@(B@C) are the same matrix; they are not the same amount of arithmetic. This is the one
    rewrite that changes MACs without changing the function, so it is worth checking mechanically.
    """
    shape = {}
    prod = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = CSE_LINE.match(line)
        if m is None or not m.group(4) or " @ " not in m.group(3):
            continue
        dims = tuple(int(v) for v in re.findall(r"\d+", m.group(4).split("#")[1]))
        if not dims:
            continue
        shape[m.group(2)] = dims
        ops = [o.replace("v_", "") for o in m.group(3).strip("()").split(" @ ")]
        if len(ops) == 2:
            prod[m.group(2)] = (ops[0], ops[1])
    wins = []
    for name, (left, right) in prod.items():
        if left not in prod or right not in shape or left not in shape:
            continue
        a, b = prod[left]
        if a not in shape or b not in shape:
            continue
        m_, k_ = shape[a]
        n_ = shape[b][-1]
        p_ = shape[right][-1]
        now = m_ * k_ * n_ + m_ * n_ * p_
        alt = k_ * n_ * p_ + m_ * k_ * p_
        if alt < now:
            wins.append((now - alt, name, (tuple(shape[a]), tuple(shape[b]), tuple(shape[right]))))
    wins.sort(reverse=True)
    return wins


def _macs(_expr, comment):
    """MACs of a matmul line, read from the count emit() wrote into its comment."""
    if not comment or "M-MAC" not in comment:
        return 0
    return float(comment.split("M-MAC")[0].split()[-1]) * 1e6


def check_fwd(path, x, ref, params):
    ns = {"np": np}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), ns)
    got = np.asarray(ns["forward"](params, x.numpy()), dtype=np.float64)
    want = ref.detach().numpy().astype(np.float64)
    return float(np.abs(got - want).max()), float(np.abs(want).max())


def check(path, x, y, ref_out, params):
    ns = {"np": np}
    src = path.read_text(encoding="utf-8")
    exec(compile(src, str(path), "exec"), ns)
    out = ns["backward"](params, x.numpy(), y.numpy())
    loss_np = float(np.asarray(out[0]).reshape(-1)[0])
    grads_np = out[1]
    loss_ref = float(ref_out[0].detach())
    rows = [("loss", abs(loss_np - loss_ref), abs(loss_ref))]
    for g_np, g_ref in zip(grads_np, ref_out[1], strict=False):
        a = np.asarray(g_np, dtype=np.float64)
        b = g_ref.detach().numpy().astype(np.float64)
        rows.append(("grad", float(np.abs(a - b).max()), float(np.abs(b).max())))
    return loss_np, max(r[1] for r in rows), max(r[1] / max(r[2], 1e-12) for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rung", default="micro")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fgm, fx, fref = trace_fwd(args.rung, args.batch, args.seq)
    fpath = out / "forward_math.py"
    fused, _ = emit(fgm, fpath, "forward pass of TinyLM(%s), aten graph as numpy" % args.rung, "forward")
    fparams = {t: getattr(fgm, t).detach().numpy().copy() for t in fused}
    f_abs, f_scale = check_fwd(fpath, fx, fref, fparams)
    print("forward: %d nodes -> %s" % (len(fgm.graph.nodes), fpath))
    print(
        "  logits max |diff| %.3e (scale %.1f), %d param tensors %.2f MB"
        % (f_abs, f_scale, len(fparams), sum(p.nbytes for p in fparams.values()) / 2**20)
    )

    gm, _model, x, y, ref_out = trace(args.rung, args.batch, args.seq)
    path = out / "backward_math.py"
    used, _ = emit(
        gm, path, "one training step of TinyLM(%s): forward, loss and every gradient" % args.rung, "backward"
    )
    params = {t: getattr(gm, t).detach().numpy().copy() for t in used}
    loss_np, max_abs, max_rel = check(path, x, y, ref_out, params)
    targets = {str(n.target) for n in gm.graph.nodes}
    print("step: %d nodes (%d distinct aten targets) -> %s" % (len(gm.graph.nodes), len(targets), path))
    print("  loss numpy %.8f vs torch %.8f" % (loss_np, float(ref_out[0].detach())))
    print("  max |grad diff| %.3e (worst relative %.3e) over %d tensors" % (max_abs, max_rel, len(ref_out[1])))
    total, n_mm = _census(gm)
    print("  matmul MACs in the step: %.3e over %d matmul nodes (%.2f G-MAC)" % (total, n_mm, total / 1e9))
    cpath = out / "backward_math_cse.py"
    removed, saved = cse(path, cpath)
    c_loss, c_abs, _ = check(cpath, x, y, ref_out, params)
    print(
        "  rewrite: %d duplicate expressions, %.3f M-MAC removable; rewritten step loss %.8f, grads %.3e"
        % (removed, saved / 1e6, c_loss, c_abs)
    )
    ok = f_abs < 1e-3 and max_abs < 1e-3
    wins = assoc(path)
    if wins:
        for delta, name, shapes in wins[:5]:
            print("  reassociation candidate %s: %s saves %.3f M-MAC" % (name, shapes, delta / 1e6))
    else:
        print("  reassociation: no chained matmul in the graph where the other order is cheaper")
    print("  VERIFIED" if ok else "  FAILED: the emitted math is not the model")
    return 0 if ok else 1


def _census(gm, rows=8):
    """Count matmul MACs straight from the traced shapes: this is where the step's arithmetic is."""
    out = []
    for n in gm.graph.nodes:
        if str(n.target) not in ("aten.mm.default", "aten.bmm.default"):
            continue
        m = n.meta.get("tensor_meta", None)
        a = n.args[0].meta.get("tensor_meta", None)
        b = n.args[1].meta.get("tensor_meta", None)
        if m is None or a is None or b is None:
            continue
        out.append((int(np.prod(m.shape)) * int(a.shape[-1]), tuple(a.shape), tuple(b.shape), tuple(m.shape)))
    out.sort(reverse=True)
    total = sum(r[0] for r in out)
    for macs, sa, sb, so in out[:rows]:
        print("  %10.3f M-MAC  (%s) @ (%s) -> %s" % (macs / 1e6, sa, sb, so))
    return total, len(out)


if __name__ == "__main__":
    raise SystemExit(main())
