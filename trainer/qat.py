"""Ternary weights with a straight-through estimator, for quality screening on the torch ladder.

The integer device loop can express ternary weights but cannot answer whether they cost quality: that
needs a real corpus and a long-enough run. This module puts the same quantiser into the torch model so
the two can be compared on identical data.

The quantiser is `trainer.q158.quantize_ternary`, not a copy of it: a second implementation would let
the screen disagree with the format the exporter ships. LayerNorms and biases stay in fp32 (BitNet keeps
them out of the ternary set), so only nn.Linear weights are quantised by default. `embed=True` also
ternarises the token embedding, which in a tied model is the output projection as well: it was fp32 in
every forward pass, and post-hoc quantisation of it scores 2.38 against 1.4595 (bench/repair_masters.py).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainer.q158 import quantize_ternary
from trainer.quant import ACT_MAX


def quantize_ste(w, levels=3):
    """Uniform symmetric quantiser with straight-through gradients, `levels` distinct weights.

    At L=3 this is exactly the ternary rule: grid step = mean|w| per output row, codes in {-1, 0, 1}.
    Higher levels need a wider grid, and where that grid is anchored decides whether the format works:
    anchored at the row mean it clips everything past one mean-absolute-value (measured: an int8 table
    scored WORSE than ternary, 5.4514 against 5.0040, purely from clipping), and anchored at the row max
    it lets one outlier stretch the step (measured: a 4-level grid scored worse than ternary). The grid
    spans +-3 row standard deviations, and L=2 is sign times the row mean instead of a two-point grid.
    Even level counts sit on half-integers, which is what makes 2 bits carry four values instead of three.
    """
    if levels == 3:
        return ternary_ste(w)
    return _GridSTE.apply(w, levels)


class _GridSTE(torch.autograd.Function):
    """`quantize_ste` at levels != 3. Values and gradient identical to the plain body: the only change is
    that the straight-through is the Function's identity backward instead of `qd.detach() + (w - w.detach())`,
    which saves two full-tensor passes over every wrapped matrix (see `_TernarySTE`)."""

    @staticmethod
    def forward(ctx, w, levels):  # noqa: ARG004
        if levels == 2:
            # one bit: sign times the row's mean magnitude. A two-point grid wide enough to cover an
            # outlier row-max would put both points past the bulk of the weights.
            gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
            return torch.sign(w) * gamma
        # Grid half-width in row standard deviations. Optimal clipping narrows as levels fall: a 4-level
        # grid that spans 3 sigma puts its outer points far past the bulk and wastes them. Anchoring at
        # row max is worse at every level, because one outlier stretches the step for the whole row.
        k = min(4.0, 1.0 + 0.4 * math.log2(levels))
        gamma = k * w.pow(2).mean(dim=1, keepdim=True).sqrt().clamp_min(1e-12)
        top = (levels - 1) / 2
        step = gamma / top
        scaled = w / step
        codes = torch.clamp(
            torch.round(scaled - 0.5) + 0.5 if levels % 2 == 0 else torch.round(scaled), -top, top
        )
        return codes * step

    @staticmethod
    def backward(ctx, g):  # noqa: ARG004
        return g, None


def ternary_ste(w, t=0.5):
    """gamma * round(w / gamma) on the forward pass, identity on the backward pass.

    Everything runs on the weight's own device: an earlier version pushed the matrix through numpy
    every forward pass, which halved the screen's throughput and would make a reference-scale run
    dominated by PCIe. gamma is `mean|w|` per output row, the rule the packed format uses, and a test
    pins the codes and scales to trainer.q158.quantize_ternary (codes identical; the row mean
    can differ in its last bits because torch accumulates it in float32 and numpy in float64).
    """
    return _TernarySTE.apply(w, t)


class _TernarySTE(torch.autograd.Function):
    """`ternary_ste` as an autograd Function: value EXACTLY qd, gradient exactly d/dw.

    Same arithmetic as the plain body, so codes and scales stay identical to trainer.q158; the win is
    that the straight-through no longer costs two extra full-tensor passes over every wrapped matrix
    (`qd.detach() + (w - w.detach())`), which on the `small` step is a measured 1.4 ms of 6.3 ms.
    """

    @staticmethod
    def forward(ctx, w, t):  # noqa: ARG004
        gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        r = w / gamma
        # `t` is the dead zone in units of gamma. 0.5 is the BitNet rule and the exporter's rule; larger
        # values zero more of the row, which is what an MSE-fitted dead zone asks for on heavy-tailed rows.
        codes = torch.where(r.abs() < t, torch.zeros_like(r), torch.sign(r))
        return codes * gamma

    @staticmethod
    def backward(ctx, g):  # noqa: ARG004
        return g, None


def ternary_boundary(w, a=0.5, s=0.25, shape="gauss", t=0.5, dampen=0.0):
    """Ternary forward, boundary-aware straight-through gradient.

    Flat STE hands a weight sitting near a switching threshold (`|w|/gamma` about 0.5) the same gradient
    as one deep inside its cell, so a flip needs a gradient excursion rather than a nudge. This scales the
    backward pass by `k = 1 + a*(2g - 1)`, `g = exp(-((|w|/gamma - 0.5)/s)^2)`: up to `1 + a` at the
    threshold and down to `1 - a` far from it. The forward value is EXACTLY `ternary_ste`'s, so codes and
    the exporter stay untouched and only the search direction changes.
    """
    if not 0.0 <= a <= 1.0:
        raise ValueError(
            "boundary amplitude must be in [0, 1], got %r: above 1 the multiplier can turn "
            "negative and the row normalisation flips its sign" % (a,)
        )
    if shape not in ("gauss", "tri"):
        raise ValueError("unknown boundary shape %r: 'gauss' or 'tri'" % (shape,))
    return _BoundarySTE.apply(w, a, s, shape, t, dampen)


class _BoundarySTE(torch.autograd.Function):
    """`ternary_boundary` as an autograd Function: the bump is built in the forward, so the backward is
    one multiply instead of the three full-tensor passes `(w - w.detach()) * k` costs. Values are exactly
    the ternary grid, the gradient is `g * k`, the row-mean-1 normalisation sits inside k."""

    @staticmethod
    def forward(ctx, w, a, s, shape, t, dampen):
        gamma = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
        rr = w / gamma
        # the bump radius IS |rr| (one division, not two: bench/exact_simplify.py E3 measures it exact)
        r = rr.abs()
        qd = torch.where(r < t, torch.zeros_like(rr), torch.sign(rr)) * gamma
        u = ((r - t) / s).abs()
        # tri is exp-free: same bump, one subtract and one clamp. Costs 2.5x less than the Gaussian here.
        g = (1.0 - u).clamp_min(0.0) if shape == "tri" else torch.exp(-(u**2))
        k = 1.0 + a * (2.0 * g - 1.0)
        # Normalise each row so the MEAN gradient scale is 1: otherwise most weights sit far from the
        # threshold and the arm is a learning-rate cut in disguise, which is a different experiment.
        k = k / k.mean(dim=1, keepdim=True).clamp_min(1e-6)
        if dampen:
            # Nagel et al. 2022 (arXiv:2203.11086) oscillation dampening: add a pull toward the master's
            # own grid point, so a weight that sits between two codes stops flapping. The residual is in
            # gamma units so one `dampen` means the same thing on every row.
            k = k + dampen * ((w.detach() - qd) / gamma)
        ctx.save_for_backward(k)
        return qd

    @staticmethod
    def backward(ctx, g):
        (k,) = ctx.saved_tensors
        return g * k, None, None, None, None, None


def ternary_ef(w, err):
    """Ternary grid with first-order error feedback (a 1-bit sigma-delta modulator).

    BitNet's recipe quantises `w`, discards the residual, and re-quantises the same master next step,
    so the part of the master the grid cannot express is never summed. Feeding that residual forward
    makes the grid's TIME AVERAGE track the master at zero extra bytes and zero extra FLOPs: the codes
    flip at a rate proportional to how far the master sits between two grid points. Divergence is a
    known failure mode of error feedback (Stich, Cordonnier & Jaggi 2018) so the residual is clipped to
    one grid step, which keeps it bounded without changing which side of the threshold the weight is on.

    Returns (dequantised grid weights, next residual). Both are detached; the caller builds the
    straight-through path itself.
    """
    v = w.detach() + err
    gamma = v.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    qd = torch.clamp(torch.round(v / gamma), -1.0, 1.0) * gamma
    return qd, (v - qd).clamp(-gamma, gamma)


def absmax_ste(w, bits=4):
    """Per-row absmax symmetric grid with straight-through gradients: exactly what export stores.

    `quantize_ste` spans a fixed number of row sigmas, but `trainer/export.py::_int_table` stores absmax
    codes, so training at the shipped width has to use the exporting quantiser or the file is not the
    function that was trained. Measured need: post-hoc 4-bit embedding costs +0.0127 nats, which is the
    price of never having practised the rounding, not of the format.
    """
    return _AbsmaxSTE.apply(w, bits)


class _AbsmaxSTE(torch.autograd.Function):
    """`absmax_ste` with the grid built in the forward and an identity backward."""

    @staticmethod
    def forward(ctx, w, bits):  # noqa: ARG004
        top = 2 ** (bits - 1) - 1
        step = (w.abs().amax(dim=1, keepdim=True) / top).clamp_min(1e-12)
        return torch.clamp(torch.round(w / step), -top, top) * step

    @staticmethod
    def backward(ctx, g):  # noqa: ARG004
        return g, None


class QATEmbedding(nn.Module):
    """nn.Embedding whose table is ternarised each forward pass, gamma per vocabulary row.

    In a tied model the same table is the output projection, so `quantised()` is what the head must use;
    leaving the head on the fp32 master would train two different models at once.
    """

    def __init__(self, emb, levels=3, bits=None):
        super().__init__()
        self.levels = levels
        self.bits = bits
        self.weight = emb.weight
        self.padding_idx = emb.padding_idx
        self.max_norm = emb.max_norm
        self.norm_type = emb.norm_type
        self.scale_grad_by_freq = emb.scale_grad_by_freq
        self.sparse = emb.sparse

    def quantised(self):
        if self.bits:
            return absmax_ste(self.weight, self.bits)
        return quantize_ste(self.weight, self.levels)

    def forward(self, idx):
        return F.embedding(
            idx, self.quantised(), self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
        )


class FactorEmbedding(nn.Module):
    """nn.Embedding stored as U (vocab x rank) times V (rank x d), so the table is never materialised.

    The tied output projection uses the same product, which is what keeps the head consistent with the
    input table. Initialised from the SVD of the table it replaces, so it starts as the best rank-r
    approximation of the original embedding rather than as noise.
    """

    def __init__(self, emb, rank):
        super().__init__()
        u, s, vh = torch.linalg.svd(emb.weight.detach().float(), full_matrices=False)
        self.u = nn.Parameter((u[:, :rank] * s[:rank]).contiguous())
        self.v = nn.Parameter(vh[:rank].contiguous())
        self.padding_idx = emb.padding_idx
        self.rank = rank

    def quantised(self):
        return self.u @ self.v

    def forward(self, idx):
        return F.embedding(idx, self.u) @ self.v


class QATLinear(nn.Module):
    """nn.Linear whose weight is ternarised each forward pass.

    Takes over the original nn.Parameter object rather than copying it, so an optimiser built before
    the swap still updates the master weights, and state_dict names stay usable.
    """

    def __init__(self, lin, levels=3, ef=False, boundary=None, thresh=0.5, dampen=0.0):
        super().__init__()
        if boundary is not None and levels != 3:
            raise ValueError("the boundary surrogate is defined for the ternary grid only, got levels=%d" % levels)
        if ef and levels != 3:
            raise ValueError("error feedback is defined for the ternary grid only, got levels=%d" % levels)
        self.levels = levels
        self.ef = ef
        self.boundary = boundary
        self.thresh = thresh
        self.dampen = dampen
        self.weight = lin.weight
        self.bias = lin.bias
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.err = None
        self._qd = None
        self._qd_ver = None

    def quantised(self):
        """The weights this layer uses. With `ef` the residual carries between steps."""
        w = self.weight
        if not torch.is_grad_enabled():
            # Inference: nothing can change the weights, and recomputing the grid was 81% of the
            # decoder's 69 ms/byte (torch.where + abs over every matrix, once per byte). Key on the
            # version so a load_state_dict or an optimiser step still invalidates it.
            if self._qd is None or self._qd_ver != w._version:
                if self.boundary is not None:
                    self._qd = ternary_boundary(w, *self.boundary, t=self.thresh, dampen=self.dampen)
                elif self.levels == 3:
                    self._qd = ternary_ste(w, self.thresh)
                else:
                    self._qd = quantize_ste(w, self.levels)
                self._qd_ver = w._version
            return self._qd
        if self.boundary is not None and not self.ef:
            return ternary_boundary(w, *self.boundary, t=self.thresh, dampen=self.dampen)
        if not self.ef:
            return ternary_ste(w, self.thresh) if self.levels == 3 else quantize_ste(w, self.levels)
        # Key the cache on the master's version so a gradient-checkpoint recompute reuses the same
        # grid, and the residual advances once per optimiser step rather than once per forward.
        if self._qd is None or self._qd_ver != w._version:
            if self.err is None or self.err.shape != w.shape or self.err.device != w.device:
                self.err = torch.zeros_like(w.detach())
            qd, self.err = ternary_ef(w, self.err)
            self._qd, self._qd_ver = qd, w._version
        return self._qd + (w - w.detach())

    def forward(self, x):
        return F.linear(x, self.quantised(), self.bias)


class ActQuant:
    """int8 activation quantisation with an STE, matching trainer.quant.quantize_acts.

    Per-token absmax is the rule the integer kernels use, so the screen must use it too. Applied to a
    tensor of any shape whose LAST dimension is the channel dimension: for (batch, seq, d) that is one
    scale per token, which is what the device path computes in q_acts_kernel.
    """

    def __init__(self, granularity="token"):
        if granularity not in ("token", "tensor"):
            raise ValueError("granularity must be 'token' or 'tensor'")
        self.granularity = granularity

    def __call__(self, x):
        return _ActQuantSTE.apply(x, self.granularity)


class _ActQuantSTE(torch.autograd.Function):
    """The per-token absmax int8 quantiser, identity backward.

    Two changes from the straightforward body, both measured on one `small` step (91 ms forward):
    the clamp to +-ACT_MAX is provably dead (|x| <= absmax, and scale is absmax/127 or the 1e-8 floor,
    so |x/scale| <= 127 either way), and writing the straight-through as an autograd Function instead
    of `q.detach() + (x - x.detach())` removes two full-tensor passes. Values are bit-identical to
    trainer.quant.quantize_acts and the gradient is exactly the identity; the pair is 3.0 + 7.3 ms of
    the step, i.e. 11% of the forward, and this runs once per Linear, 25 times a step.
    """

    @staticmethod
    def forward(ctx, x, granularity):  # noqa: ARG004
        absmax = x.abs().amax(dim=-1, keepdim=True)
        if granularity == "tensor":
            absmax = absmax.max()
        scale = (absmax / ACT_MAX).clamp_min(1e-8)
        return torch.round(x / scale) * scale

    @staticmethod
    def backward(ctx, g):  # noqa: ARG004
        return g, None


class QATActLinear(QATLinear):
    """Ternary weight, int8 activation, both straight-through."""

    def __init__(self, lin, act="token", levels=3, ef=False, boundary=None, thresh=0.5, dampen=0.0):
        super().__init__(lin, levels, ef, boundary, thresh, dampen)
        self.act = ActQuant(act)

    def forward(self, x):
        return F.linear(self.act(x), self.quantised(), self.bias)


def factorise_embedding(model, rank):
    """Replace the tied token embedding with a rank-`rank` factorisation of the same table."""
    for module in model.modules():
        for name, child in list(module.named_children()):
            if name == "emb" and isinstance(child, nn.Embedding):
                setattr(module, name, FactorEmbedding(child, rank))
                return True
    return False


def apply_qat(
    model,
    acts=None,
    embed=False,
    levels=3,
    emb_levels=None,
    ef=False,
    emb_bits=None,
    boundary=None,
    thresh=0.5,
    dampen=0.0,
):
    """Replace every nn.Linear in place. `acts` in {None, 'token', 'tensor'} adds int8 activations.

    `embed=True` also ternarises the token embedding (nn.Embedding named `emb`), which a tied model uses
    as its output projection. The positional table is left alone: 262k params, and quantising the
    position signal costs quality for nothing.
    """
    n = 0
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(
                    module,
                    name,
                    QATLinear(child, levels, ef, boundary, thresh, dampen)
                    if acts is None
                    else QATActLinear(child, acts, levels, ef, boundary, thresh, dampen),
                )
                n += 1
            elif embed and name == "emb" and isinstance(child, nn.Embedding):
                setattr(module, name, QATEmbedding(child, emb_levels or levels, emb_bits))
                n += 1
    return n


def code_snapshot(model):
    """Per-layer ternary codes, so a caller can tell how many entries actually change per step."""

    return [quantize_ternary(m.weight.detach().cpu().numpy())[0] for m in model.modules() if isinstance(m, QATLinear)]


def code_change_rate(before, after):
    """Fraction of ternary entries whose code differs between two snapshots."""
    changed = total = 0
    for a, b in zip(before, after, strict=True):
        changed += int((a != b).sum())
        total += a.size
    return changed / max(1, total)
