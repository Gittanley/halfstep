"""trainer/model.py -- the reference 29M config as a plain torch model.

Deliberately boring: pre-LN blocks, learned positions, GELU MLP, tied embedding. It exists to
give the step loop something exact to train and to give the param/MAC arithmetic in
cost_model.py a real object to agree with. The integer GEMM path is separate; this is the
torch reference the integer path is checked against.

Optional factorized ("three page") head:

    P(token) = P(page) * P(offset | page)

That is a PRODUCT of two conditionals, not the softmax of summed logits. Summing page and
offset logits and then taking one softmax gives a different distribution, because the
offset normaliser would not be page-conditional. The test file pins this distinction.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainer.moe import MoEFFN


@dataclass(frozen=True)
class ModelCfg:
    vocab: int = 8192
    ctx: int = 512
    d: int = 512
    layers: int = 8
    heads: int = 8
    ffn: int = 2048
    tied: bool = True
    share_mlp: bool = False  # every block reads one shared FFN; attention and norms stay distinct
    share_attn: bool = False  # every block reads one shared attention; the FFNs stay distinct
    n_pages: int = 0  # 0 = flat head; 64 = two-level with 128 offsets
    checkpoint: bool = False  # recompute block activations in backward: less VRAM, more compute
    norm: str = "layer"  # layer | rms; RMSNorm drops the mean subtraction and its bias
    norm_eps: float = (
        0.0  # 0 keeps torch's default; llama-family bases carry 1e-5, and 1e-5 vs 1.19e-7 is 1.2e-2 on the logits
    )
    depth: int = 0  # 0 = layers; > layers reuses blocks cyclically at equal compute
    qk_norm: bool = False  # RMS-normalise q and k per head; bounds logits so a higher LR is safe
    n_kv: int = 0  # key/value heads; 0 or heads = plain MHA, < heads = grouped-query attention
    n_experts: int = 0  # 0 = dense MLP; >1 replaces it with top-k routed full-width experts
    top_k: int = 2  # experts used per token (active params = top_k / n_experts of the FFN)
    moe_aux: float = 0.01  # load-balance loss weight; 0 disables the router term
    swiglu: bool = False  # gate*up FFN at 2/3 width, so the parameter count stays level
    pos_enc: str = "table"  # table | rope | alibi | lslope; only `table` stores a position table
    rope_theta: float = 10000.0  # rope base; llama-family bases carry 100000, not the classic 10000
    int_gemm: bool = False  # block projections through the dp4a kernels instead of fp32 cuBLAS
    int_dw: bool = False  # weight gradients integer too (per-tensor int8 scales)
    int_head: bool = False  # the tied head GEMM through the dp4a kernels (ternary, not int8)
    rot: bool = False  # Hadamard rotation of the residual stream; needs norm="rms" to be exact
    mtp: float = 0.0  # weight of an extra block's t+2 loss; 0 disables it (training only, never exported)
    chunked_ce: int = 0  # vocabulary chunk size for a logit-free loss; 0 keeps the flat logits
    chunked_ce8: bool = False  # run each chunk's head matmuls on the int8 dp4a kernels (T9.2)
    init_std: float = 0.02  # weight init std; muP asks for 1/sqrt(d) here, so this is a tunable rung knob
    subln: bool = False  # extra RMSNorm before `proj` and before `w2` (SubLN); fresh runs only
    # Train on every k-th position only. The head GEMM is 3.15 of 13.77 M-MAC/token at `small`, so
    # k=2 deletes 11% of the whole step's arithmetic; every kept position still sees full context.
    ce_stride: int = 1
    # FFN as two rank-`lowrank` factors each way: w1 = ub @ ua, w2 = db @ da. MACs 2r(d+ffn) against a
    # dense 2*d*ffn, so r = ffn/2 buys the same MACs as a dense ffn/2 FFN but keeps the activation at
    # full width. Same parameter count, different function class; that is the comparison, not a saving.
    lowrank: int = 0
    # Attention projections as rank-`lowrank_attn` factors: qkv = qb @ qa, proj = pb @ pa. MACs 6rd
    # against a dense 4d^2, so r = 2d/3 buys the same arithmetic as the dense block with the same
    # parameter count. Same comparison as `lowrank`, on the other third of the body's MACs.
    lowrank_attn: int = 0

    def __post_init__(self):
        if self.d % self.heads:
            raise ValueError("d_model must divide by heads")
        if self.n_pages and self.vocab % self.n_pages:
            raise ValueError("vocab must divide by n_pages")
        if self.subln and self.n_experts > 1:
            raise ValueError("subln has no routed form here: the MoE path returns before the MLP norm")
        if self.swiglu and self.n_experts > 1:
            raise ValueError("swiglu has no routed form here; use one or the other")
        if self.chunked_ce and self.mtp:
            raise ValueError("chunked_ce and mtp cannot share a forward: mtp needs the logits")
        _check_factors(self)


def _check_factors(cfg):
    """Refuse the flag combinations that would silently train the dense matrix instead of the factors."""
    if cfg.lowrank:
        for flag, name in ((cfg.subln, "subln"), (cfg.swiglu, "swiglu"), (cfg.share_mlp, "share_mlp")):
            if flag:
                raise ValueError(f"lowrank has no {name} form: the factors would be ignored")
        if cfg.n_experts > 1:
            raise ValueError("lowrank has no routed form; use one or the other")
        if cfg.int_gemm:
            raise ValueError("lowrank has no integer kernel: the dp4a path packs dense w1/w2")
        if cfg.lowrank % 2 or cfg.lowrank < 2:
            raise ValueError("lowrank must be an even rank >= 2: the SIMD kernels pack two lanes")
    if cfg.lowrank_attn:
        if (cfg.n_kv and cfg.n_kv != cfg.heads) or cfg.share_attn:
            raise ValueError("lowrank_attn has no GQA or shared form: the factors would be ignored")
        if cfg.int_gemm:
            raise ValueError("lowrank_attn has no integer kernel: the dp4a path packs dense qkv")
        if cfg.lowrank_attn % 2 or cfg.lowrank_attn < 2:
            raise ValueError("lowrank_attn must be an even rank >= 2")


class Block(nn.Module):
    def __init__(self, cfg, share_from=None):  # noqa: PLR0912, PLR0915 -- one branch per knob
        super().__init__()
        d, hd = cfg.d, cfg.d // cfg.heads
        self.heads, self.hd = cfg.heads, hd
        # 0 k/v heads means plain multi-head attention: every head has its own keys and values
        self.n_kv = cfg.n_kv or cfg.heads
        if cfg.n_kv and cfg.d % cfg.n_kv:
            raise ValueError("d_model must divide by n_kv")
        self.checkpoint = cfg.checkpoint
        norm = nn.RMSNorm if cfg.norm == "rms" else nn.LayerNorm
        eps = {} if not cfg.norm_eps else {"eps": cfg.norm_eps}
        self.ln1, self.ln2 = norm(d, **eps), norm(d, **eps)
        self._attn(cfg, d, hd, share_from)
        if share_from is not None and cfg.share_mlp:
            # One FFN for every depth: 2/3 of a block's parameters with the attention left distinct.
            self.w1, self.w2 = share_from.w1, share_from.w2
            if cfg.swiglu:
                self.wg = share_from.wg
        elif cfg.n_experts > 1:
            self.moe = MoEFFN(d, cfg.ffn, cfg.n_experts, cfg.top_k)
        elif cfg.swiglu:
            h = cfg.ffn * 2 // 3 // 32 * 32
            self.wg = nn.Linear(d, h, bias=False)
            self.w1 = nn.Linear(d, h, bias=False)
            self.w2 = nn.Linear(h, d, bias=False)
        elif cfg.lowrank:
            r = cfg.lowrank
            self.ua, self.ub = nn.Linear(d, r, bias=False), nn.Linear(r, cfg.ffn, bias=False)
            self.da, self.db = nn.Linear(cfg.ffn, r, bias=False), nn.Linear(r, d, bias=False)
        else:
            self.w1 = nn.Linear(d, cfg.ffn, bias=False)
            self.w2 = nn.Linear(cfg.ffn, d, bias=False)
        self.subln = cfg.subln
        if self.subln:
            # SubLN: normalise each sublayer's OUTPUT before its projection, so the projection sees a
            # unit-scale input instead of whatever the residual stream happens to carry at that depth.
            self.sn1 = norm(d)
            self.sn2 = norm(self.w1.out_features)
        self.swiglu = cfg.swiglu
        self.int_gemm = cfg.int_gemm
        self.int_dw = cfg.int_dw
        self.qk_norm = cfg.qk_norm
        self.pos_enc = cfg.pos_enc
        if cfg.pos_enc == "rope":
            if hd % 2:
                raise ValueError("rope needs an even head_dim")
            self.register_buffer(
                "inv_freq",
                1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd)),
                persistent=False,
            )
        elif cfg.pos_enc == "alibi":
            # ALiBi's own slope sequence: 2^(-8h/H), one per head, so head h has its own distance decay.
            h = torch.arange(1, self.heads + 1, dtype=torch.float32)
            self.register_buffer("slope", 2.0 ** (-8.0 * h / self.heads), persistent=False)
        elif cfg.pos_enc == "lslope":
            # our own: ALiBi's slope sequence made LEARNABLE, one parameter per head, still table-free
            h = torch.arange(1, self.heads + 1, dtype=torch.float32)
            self.log_slope = nn.Parameter(torch.log(2.0 ** (-8.0 * h / self.heads)))
        elif cfg.pos_enc != "table":
            raise ValueError("pos_enc must be table, rope, alibi or lslope, got %r" % (cfg.pos_enc,))
        self._aux = None  # router load-balance term, reset by every forward
        if cfg.qk_norm:
            shared = cfg.share_attn and share_from is not None and hasattr(share_from, "qn")
            self.qn, self.kn = (
                (share_from.qn, share_from.kn)
                if shared
                else (nn.RMSNorm(hd, eps=cfg.norm_eps or 1e-6), nn.RMSNorm(hd, eps=cfg.norm_eps or 1e-6))
            )

    def _attn(self, cfg, d, hd, share_from):
        """Build q/k/v projections: one fused `qkv`, or `q` plus a narrower `kv` under GQA."""
        shared = cfg.share_attn and share_from is not None
        if self.n_kv != self.heads:
            kvd = self.n_kv * hd
            if shared:
                self.q, self.kv = share_from.q, share_from.kv
            else:
                self.q = nn.Linear(d, d, bias=False)
                self.kv = nn.Linear(d, 2 * kvd, bias=False)
            self.gqa = True
        elif shared:
            self.qkv = share_from.qkv
            self.gqa = False
        elif cfg.lowrank_attn:
            r = cfg.lowrank_attn
            self.qa = nn.Linear(d, r, bias=False)
            self.qb = nn.Linear(r, 3 * d, bias=False)
            self.gqa = False
        else:
            self.qkv = nn.Linear(d, 3 * d, bias=False)
            self.gqa = False
        if cfg.lowrank_attn:
            self.pa = nn.Linear(d, cfg.lowrank_attn, bias=False)
            self.pb = nn.Linear(cfg.lowrank_attn, d, bias=False)
            self.lr_attn = True
        else:
            self.proj = share_from.proj if shared else nn.Linear(d, d, bias=False)
            self.lr_attn = False

    def forward(self, x, offset=0):
        if self.checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(self._fwd, x, offset, use_reentrant=False)
        return self._fwd(x, offset)

    def _lin(self, x, m):
        """One block projection: fp32 Linear, or the integer GEMM when `cfg.int_gemm`.

        The integer path is a torch.autograd.Function over the same dp4a kernels the benches use, so
        AdamW keeps running on the fp32 masters and no optimizer path changes.
        """
        if not self.int_gemm:
            return m(x)
        from trainer import rulestep  # noqa: PLC0415
        from trainer.inttorch import int_linear, pack_all  # noqa: PLC0415  (no DLL on CPU)

        # packing costs 2.1 ms per layer, so it happens once per weight version, not once per call;
        # a torch in-place update by the optimizer bumps _version and repacks on the next forward, and a
        # kernel-side write (trainer/rulestep.py) bumps the epoch instead because _version stays put
        key = (m.weight._version, rulestep.WEIGHT_EPOCH[0])
        cache = getattr(m, "_intp", None)
        if cache is None or cache[0] != key:
            cache = (key, *pack_all(m.weight))
            m._intp = cache
        return int_linear(x, m.weight, self.int_dw, cache[1:])

    def _mlp(self, x):
        """Dense GELU FFN, or the routed experts when `n_experts > 1`.

        The aux term accumulates on the model because the router's gradient has to reach the loss and
        the block has one return value. Only training accumulates it, and every forward resets it.
        """
        if getattr(self, "ua", None) is not None:
            # Exactly a dense FFN whose w1 and w2 are rank-`r`: the activation sits at width `ffn`, so
            # this isolates structure from width at matched MACs and matched parameters.
            h = self._lin(self._lin(x, self.ua), self.ub)
            return self._lin(self._lin(F.gelu(h), self.da), self.db)
        if getattr(self, "moe", None) is None:
            if self.swiglu:
                return self._lin(F.silu(self._lin(x, self.wg)) * self._lin(x, self.w1), self.w2)
            h = F.gelu(self._lin(x, self.w1))
            return self._lin(self.sn2(h) if self.subln else h, self.w2)
        out, aux = self.moe(x)
        if self.training:
            self._aux = aux if self._aux is None else self._aux + aux
        return out

    def _rope(self, t, offset):
        """Rotate each (even, odd) pair of a (B, heads, T, hd) tensor by its absolute position."""
        T = t.shape[2]
        pos = torch.arange(offset, offset + T, device=t.device, dtype=torch.float32)
        ang = pos[:, None] * self.inv_freq[None, :]
        cos, sin = ang.cos().to(t.dtype)[None, None], ang.sin().to(t.dtype)[None, None]
        a, b = t[..., 0::2], t[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)

    def _slopes(self):
        """Per-head distance decay: the fixed ALiBi buffer, or exp(log_slope) when the slopes are learned."""
        return torch.exp(self.log_slope) if self.pos_enc == "lslope" else self.slope

    def _alibi(self, T, offset, device, dtype):
        """Additive (query, key) attention bias: -slope_h * distance, -inf above the diagonal."""
        qpos = torch.arange(offset, offset + T, device=device)
        kpos = torch.arange(offset + T, device=device)
        dist = (qpos[:, None] - kpos[None, :]).clamp(min=0)
        allow = kpos[None, :] <= qpos[:, None]
        bias = -self._slopes()[:, None, None].to(torch.float32) * dist.to(torch.float32)[None]
        return bias.masked_fill(~allow[None], float("-inf")).to(dtype)

    def _qkv(self, x, offset=0):
        """(q, k, v) shaped (B, heads, T, hd), with the optional per-head norms applied."""
        B, T, D = x.shape
        if self.lr_attn:
            h = self.ln1(x)
            q, k, v = self._lin(self._lin(h, self.qa), self.qb).split(D, dim=2)
        elif self.n_kv == self.heads:
            q, k, v = self._lin(self.ln1(x), self.qkv).split(D, dim=2)
        else:
            q = self._lin(self.ln1(x), self.q)
            k, v = self._lin(self.ln1(x), self.kv).split(self.n_kv * self.hd, dim=2)
        q = q.view(B, T, self.heads, self.hd).transpose(1, 2)
        k = k.view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = v.view(B, T, self.n_kv, self.hd).transpose(1, 2)
        if self.pos_enc == "rope":
            q, k = self._rope(q, offset), self._rope(k, offset)
        if self.qk_norm:
            q, k = self.qn(q), self.kn(k)
        return q, k, v

    def _finish(self, x, y):
        """Attention output (B, heads, T, hd) plus the block input -> the block output."""
        B, T, D = x.shape
        y = y.transpose(1, 2).reshape(B, T, D)
        y = self.sn1(y) if self.subln else y
        x = x + (self._lin(self._lin(y, self.pa), self.pb) if self.lr_attn else self._lin(y, self.proj))
        return x + self._mlp(self.ln2(x))

    def cached(self, x, past=None):
        """Same math as `_fwd`, but returns (k, v) so generation can reuse the past.

        A cache makes each new token one position of work instead of re-running the whole prefix.
        A cached step takes exactly one new position: with more, the causal mask inside the chunk
        would have to be built by hand, and generation never needs that.
        """
        off = 0 if past is None else past[0].shape[2]
        q, k, v = self._qkv(x, off)
        if past is None:
            if self.pos_enc in ("alibi", "lslope"):
                mask = self._alibi(x.shape[1], 0, x.device, q.dtype)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.gqa)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.gqa)
        else:
            if x.shape[1] != 1:
                raise ValueError("cached attention takes one new position at a time")
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
            # every cached key is at or before the new position, so no causal mask is needed; alibi
            # still needs its distance term, which the mask below carries
            if self.pos_enc in ("alibi", "lslope"):
                mask = self._alibi(x.shape[1], off, x.device, q.dtype)[..., : k.shape[2]]
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.gqa)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=self.gqa)
        return self._finish(x, y), (k, v)

    def cached_static(self, x, kb, vb, offset):
        """Cached step against pre-allocated K/V buffers, so every shape is fixed for CUDA graphs.

        `cached` concatenates and changes shape each step, which forces a graph re-capture per token.
        Here the new position is written into a fixed buffer and masked, so one captured graph serves
        the whole generation. Measured on the shipped artifact: 9.37 ms per eager step against 1.02 ms
        per compiled step, and the compiled step needs these static shapes to be captured at all.
        """
        if x.shape[1] != 1:
            raise ValueError("static cached attention takes one new position at a time")
        # offset may be an int or a 0-dim tensor. A tensor keeps torch from specializing the graph on
        # one position per value, which was re-capturing a CUDA graph per token.
        off = torch.as_tensor(offset, device=x.device).reshape(1)
        q, k, v = self._qkv(x, int(off.item()))
        kb.index_copy_(2, off, k)
        vb.index_copy_(2, off, v)
        allow = torch.arange(kb.shape[2], device=x.device)[None, :] <= off
        # alibi needs its distance term here too: `_fwd` and `cached` add it, a bare causal mask does not
        if self.pos_enc in ("alibi", "lslope"):
            dist = (off - torch.arange(kb.shape[2], device=x.device)).clamp(min=0)
            bias = -self._slopes()[:, None, None].to(torch.float32) * dist.to(torch.float32)[None, None]
            attn = bias.masked_fill(~allow[None], float("-inf")).to(q.dtype)
        else:
            attn = allow
        y = F.scaled_dot_product_attention(q, kb, vb, attn_mask=attn, enable_gqa=self.gqa)
        return self._finish(x, y)

    def cached_chunk(self, x, kb, vb, offset):
        """`cached_static` for T > 1 new positions: what speculative decoding verifies a draft with.

        A draft of T tokens is checked by ONE pass instead of T, so the cost of a rejected draft is the
        cost of a single forward. The mask is (T, ctx): row i may see every position up to off + i.
        """
        t = x.shape[1]
        off = torch.as_tensor(offset, device=x.device).reshape(1)
        q, k, v = self._qkv(x, int(off.item()))
        kb.index_copy_(2, off + torch.arange(t, device=x.device), k)
        vb.index_copy_(2, off + torch.arange(t, device=x.device), v)
        pos = torch.arange(kb.shape[2], device=x.device)[None, :]
        qpos = off + torch.arange(t, device=x.device)
        allow = pos <= qpos[:, None]
        if self.pos_enc in ("alibi", "lslope"):
            dist = (qpos[:, None] - pos).clamp(min=0)
            bias = -self._slopes()[:, None, None].to(torch.float32) * dist.to(torch.float32)[None]
            attn = bias.masked_fill(~allow[None], float("-inf")).to(q.dtype)
        else:
            attn = allow
        y = F.scaled_dot_product_attention(q, kb, vb, attn_mask=attn, enable_gqa=self.gqa)
        return self._finish(x, y)

    def _fwd(self, x, offset=0):
        q, k, v = self._qkv(x, offset)
        if self.pos_enc in ("alibi", "lslope"):
            mask = self._alibi(x.shape[1], offset, x.device, q.dtype)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.gqa)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.gqa)
        return self._finish(x, y)


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelCfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        # rope and alibi carry position inside attention, so a learned table would be dead weight
        # (ctx*d = 262,144 parameters, 0.9% of the reference model)
        self.pos = nn.Embedding(cfg.ctx, cfg.d) if cfg.pos_enc == "table" else None
        self.blocks = nn.ModuleList()
        for _ in range(cfg.layers):
            src = self.blocks[0] if ((cfg.share_mlp or cfg.share_attn) and len(self.blocks)) else None
            self.blocks.append(Block(cfg, src))
        self.depth = cfg.depth or cfg.layers
        if cfg.rot:
            # The rotation lives strictly between the embedding and the final norm: the tables and the
            # tied head stay in the original basis, which is the only way the head matrix stays tied.
            # Both are identity until trainer.rotate.rotate_model installs H and H^T, so the flag alone
            # never changes the function the model computes.
            self.rot_in = nn.Parameter(torch.eye(cfg.d), requires_grad=False)
            self.rot_back = nn.Parameter(torch.eye(cfg.d), requires_grad=False)
        self.lnf = (nn.RMSNorm if cfg.norm == "rms" else nn.LayerNorm)(
            cfg.d, **({} if not cfg.norm_eps else {"eps": cfg.norm_eps})
        )
        if cfg.n_pages:
            self.off_size = cfg.vocab // cfg.n_pages
            self.page_w = nn.Parameter(torch.empty(cfg.n_pages, cfg.d))
            if not cfg.tied:
                # Fresh offset tables cost pages*off*d parameters: +14.3% on the reference
                # config. The 42.7x MAC saving is real; a parameter saving is not.
                self.off_w = nn.Parameter(torch.empty(cfg.n_pages, self.off_size, cfg.d))
        elif not cfg.tied:
            self.head = nn.Linear(cfg.d, cfg.vocab, bias=False)
        self._aux = None
        # Multi-token prediction: one extra block predicts t+2 through the same head. It adds
        # supervision, not capacity at inference, so export drops it.
        self.mtp = Block(cfg) if cfg.mtp else None
        self._mtp_h = None
        self._ce_stride = 1
        self.apply(self._init)
        if cfg.n_pages:
            nn.init.normal_(self.page_w, std=0.02)
            if not cfg.tied:
                nn.init.normal_(self.off_w, std=0.02)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=self.cfg.init_std)

    def _embed(self, idx, offset=0):
        """Token plus learned position, for training (offset 0) and generation (offset = past length)."""
        x = self.emb(idx)
        if self.pos is not None:
            pos = torch.arange(offset, offset + idx.shape[1], device=idx.device)
            x = x + self.pos(pos)[None]
        return x @ self.rot_in if self.cfg.rot else x

    def body(self, idx):
        self._aux = None  # one forward, one aux term: a stale value would double-count the router loss
        x = self._embed(idx)
        # depth sharing: fewer unique blocks applied more times. Compute is set by depth, parameters by
        # layers, so this is the only knob that moves params-per-quality at fixed FLOPs.
        for i in range(self.depth):
            x = self.blocks[i % self.cfg.layers](x)
        return self._lnf(x)

    def _lnf(self, x):
        """Final norm. Under `cfg.rot` the blocks work in the rotated basis and this layer works in
        the original one, so the tied head needs no second copy of the embedding."""
        if self.cfg.rot:
            x = x @ self.rot_back
        return self.lnf(x)

    def head_weights(self):
        """The weight matrix the flat head uses. Tied mode shares the embedding storage,
        so training the head is training the embedding and vice versa."""
        if self.cfg.tied:
            quantised = getattr(self.emb, "quantised", None)
            return quantised() if quantised is not None else self.emb.weight
        return self.head.weight

    def _flat(self, x):
        """lnf plus the flat head. Generation refuses the factorised head rather than half-supporting it."""
        h = self._lnf(x)
        if self.cfg.n_pages:
            raise NotImplementedError("cached generation supports the flat head only")
        return h

    def forward_cached(self, idx, past=None, offset=0):
        """One generation step with a KV cache. Returns (logits, per-depth cache for the next step)."""
        x = self._embed(idx, offset)
        new = []
        for i in range(self.depth):
            x, kv = self.blocks[i % self.cfg.layers].cached(x, None if past is None else past[i])
            new.append(kv)
        return F.linear(self._flat(x), self.head_weights()), new

    def new_cache(self, batch=1, ctx=None):
        """Fixed-size K/V buffers for `forward_cached_static`, one per depth step."""
        ctx = ctx or self.cfg.ctx
        kv_heads = self.cfg.n_kv or self.cfg.heads
        shape = (batch, kv_heads, ctx, self.cfg.d // self.cfg.heads)
        return [
            (
                torch.zeros(shape, device=self.emb.weight.device, dtype=self.emb.weight.dtype),
                torch.zeros(shape, device=self.emb.weight.device, dtype=self.emb.weight.dtype),
            )
            for _ in range(self.depth)
        ]

    def forward_cached_static(self, idx, cache, offset):
        """One generation step into fixed buffers. Returns logits for the given positions."""
        x = self._embed(idx, int(torch.as_tensor(offset).reshape(())))
        for i in range(self.depth):
            x = self.blocks[i % self.cfg.layers].cached_static(x, cache[i][0], cache[i][1], offset)
        return F.linear(self._flat(x), self.head_weights())

    def forward_cached_chunk(self, idx, cache, offset):
        """Cached pass over T new positions at once. Returns logits for all of them."""
        x = self._embed(idx, int(torch.as_tensor(offset).reshape(())))
        for i in range(self.depth):
            x = self.blocks[i % self.cfg.layers].cached_chunk(x, cache[i][0], cache[i][1], offset)
        return F.linear(self._flat(x), self.head_weights())

    def forward_cached_graph(self, idx, cache, offset):
        """`forward_cached_static`, but `offset` stays a device tensor so a CUDA graph can be captured.

        `forward_cached_static` turns the offset into a Python int (`int(torch.as_tensor(...))`), which is a
        device-to-host sync and makes the position lookup a host-dependent slice. Here the position index is
        the tensor itself, so every op is capturable and the graph replays for any position.
        """
        off = torch.as_tensor(offset, device=idx.device).reshape(1)
        x = self.emb(idx) + self.pos(off)[None]
        if self.cfg.rot:
            x = x @ self.rot_in
        for i in range(self.depth):
            x = self.blocks[i % self.cfg.layers].cached_static(x, cache[i][0], cache[i][1], off)
        return F.linear(self._flat(x), self.head_weights())

    def loss(self, out, targets):
        """The single loss path. Callers must not choose a loss for the head type themselves:
        pairing a flat cross entropy with a factorized head trains a different distribution
        and raises nothing.

        The MoE load-balance term is added here, and only here, so a routed model cannot be trained
        while silently skipping the router's own gradient.
        """
        if self._ce_stride > 1:
            targets = targets[:, :: self._ce_stride]
            self._ce_stride = 1
        if self.cfg.chunked_ce and self.cfg.chunked_ce8:
            from trainer.loss import chunked_ce8_loss  # noqa: PLC0415

            nll = chunked_ce8_loss(out, targets, self.head_weights(), self.cfg)
        elif self.cfg.chunked_ce:
            from trainer.loss import chunked_ce_loss  # noqa: PLC0415  (keeps the import graph small)

            nll = chunked_ce_loss(out, targets, self.head_weights(), self.cfg)
        else:
            nll = head_nll(out, targets, self.cfg)
        if self._aux is not None and self.cfg.moe_aux:
            nll = nll + self.cfg.moe_aux * self._aux
        if self.mtp is not None and self._mtp_h is not None and targets.shape[1] > 1:
            h2 = self._lnf(self.mtp(self._mtp_h))
            out2 = self._head(h2, self.head_weights())
            # position t of the second block predicts the target two steps ahead of t
            nll = nll + self.cfg.mtp * head_nll(out2[:, :-1], targets[:, 1:], self.cfg)
            self._mtp_h = None  # do not hold the graph past the loss
        return nll

    def _head(self, h, m):
        """Flat head: fp32 Linear, or the integer GEMM when `cfg.int_gemm` and `cfg.int_head`."""
        if not (self.cfg.int_gemm and self.cfg.int_head) or not h.is_cuda:
            return F.linear(h, m)
        from trainer import rulestep  # noqa: PLC0415
        from trainer.inttorch import int8_t, int_linear8  # noqa: PLC0415  (no DLL on CPU)

        # the epoch is in the key for the same reason as `Block._lin`: a fused kernel write leaves
        # `_version` alone, and a head frozen at its step-0 int8 scale cannot correct for it
        key = (m._version, rulestep.WEIGHT_EPOCH[0])
        cache = getattr(self, "_head_pack", None)
        if cache is None or cache[0] is not m or cache[1] != key:
            cache = (m, key, int8_t(m))
            self._head_pack = cache
        return int_linear8(h, m, cache[2])

    def forward(self, idx):
        h = self.body(idx)
        if self.cfg.ce_stride > 1 and self.training and self.cfg.mtp == 0.0:
            # slice BEFORE the head: the head is the point, not the memory
            self._ce_stride = self.cfg.ce_stride
            h = h[:, :: self._ce_stride]
        self._mtp_h = h if self.mtp is not None else None
        if self.cfg.n_pages:
            page = F.linear(h, self.page_w)
            # TIED: the offset rows for page p ARE that page's embedding rows, so the head
            # costs only n_pages*d. This computes every page, which is what torch must do;
            # the integer kernel needs only the true page at train time, and that is where
            # the 42.7x comes from.
            w = self.emb.weight.view(self.cfg.n_pages, self.off_size, self.cfg.d) if self.cfg.tied else self.off_w
            off = torch.einsum("btd,pod->btpo", h, w)
            return page, off
        if self.cfg.chunked_ce:
            return h  # the loss consumes the hidden state and never builds the logits
        return self._head(h, self.head_weights())


def head_nll(out, targets, cfg: ModelCfg):
    """Cross entropy of the model output against targets, for either head.

    Two-level: -log P(page) - log P(offset | page), with each softmax taken over its own
    conditional support. This equals the flat cross entropy on the implied product
    distribution, which is a DIFFERENT object from softmax(page_logit + offset_logit)."""
    if not cfg.n_pages:
        return F.cross_entropy(out.reshape(-1, cfg.vocab), targets.reshape(-1))
    page_logits, off_logits = out
    off_size = cfg.vocab // cfg.n_pages
    tp = (targets // off_size).reshape(-1)
    to = (targets % off_size).reshape(-1)
    lp = F.cross_entropy(page_logits.reshape(-1, cfg.n_pages), tp)
    # gather the true page offset logits per position, then one softmax over off_size
    flat_off = off_logits.reshape(-1, cfg.n_pages, off_size)
    idx = tp.view(-1, 1, 1).expand(-1, 1, off_size)
    chosen = flat_off.gather(1, idx).squeeze(1)
    lo = F.cross_entropy(chosen, to)
    return lp + lo


def n_params(model: TinyLM) -> int:
    return sum(p.numel() for p in model.parameters())
