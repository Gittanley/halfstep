"""trainer/loop.py -- the training step loop: batches, LR schedule, optimiser, checkpoints.

Scope: this is the torch reference loop. It exists so that learning-rate, accumulation,
resume and determinism behaviour are pinned by tests before the integer GEMMs are swapped in
underneath. The integer path replaces the GEMMs inside forward/backward; the loop around them
does not change, which is why it is worth testing in isolation.

Deliberate choices:
  * AdamW with weight decay applied only to matrices, never to 1-D parameters (norms,
    biases). Decaying a LayerNorm gain toward zero is a slow way to break a model.
  * Gradient accumulation averages the micro-batch losses of ONE drawn batch, so accum=2 with
    half the batch is the same step as accum=1 and only saves memory. It does not enlarge the
    effective batch. A test asserts the equivalence for an accum that does not divide the batch.
  * Every source of randomness takes an explicit Generator, so a resumed run and a fresh run
    with the same seed produce identical trajectories.
"""

import contextlib
import math
import os
import warnings
from dataclasses import asdict, dataclass

import torch

from trainer.opt8 import Adam8
from trainer.sources import as_source  # batch sampling lives with the data, not the loop
from trainer.steopt import RuleAdamW

# Opt-in numerical guard: a diverged arm otherwise trains for hours and writes NaN checkpoints, which
# costs the run twice (the wall clock and the artifact). One bool test per step when on, none when off.
STRICT = os.environ.get("FLOAT_OPS_STRICT") == "1"


@dataclass
class TrainCfg:
    batch_size: int = 8
    seq_len: int = 256
    lr: float = 3e-3
    warmup: int = 100
    total_steps: int = 1000
    min_lr_frac: float = 0.1
    weight_decay: float = 0.1
    clip: float = 1.0
    accum: int = 1
    seed: int = 0
    device: str = "cpu"
    opt: str = "adamw"  # adamw | adamw_fused | lion | sgd | opt8 | rule_<name> (trainer/steopt.py)
    amp: str = "none"  # none | fp16: autocast matmuls. fp16 only, see _amp_context
    int_gemm: bool = False  # mirrors ModelCfg: which kernels the forward ran, and so which gradients`
    ns_steps: int = 5  # Newton-Schulz iterations per Muon update (law 1.30: r = 1 + NS_macs/step_macs)


def lr_at(step, cfg: TrainCfg) -> float:
    """Linear warmup, then cosine to min_lr_frac. Step 0 is not a zero-LR step."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = min(1.0, (step - cfg.warmup) / max(1, cfg.total_steps - cfg.warmup))
    cos = 0.5 * (1.0 + math.cos(math.pi * p))
    return cfg.lr * (cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * cos)


# NS coefficient families (`bench/ns_poly.py`): stock is the reference implementation's quintic, REFIT4 is
# minimax-refit for four iterations, where its worst-case band is 0.1206 against stock-5's 0.3182 - a more
# accurate orthonormalisation for 12 matmuls instead of 15 (MEASURED 2026-11-27 00:55).
NS_STOCK = (3.4445, -4.7750, 2.0315)
NS_REFIT4 = (3.187437, -4.434959, 2.13789)


def newton_schulz5(g, steps=5, coefs=NS_STOCK):
    """Orthogonalise a 2D tensor with the quintic Newton-Schulz iteration (Muon's core).

    `steps` iterations of X <- aX + (bA + cA^2)X with A = XX^T drive the singular values to ~1 without ever
    forming an SVD. Runs in float32: this card has no bf16 speedup and fp16 would lose the iteration.
    """
    a, b, c = coefs
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        x = a * x + (b * aa + c * (aa @ aa)) @ x
    return (x.T if transposed else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Orthogonalised momentum for 2D weights, AdamW for everything else (biases, norms, embeddings).

    AdamW scales each coordinate by its own history, which feeds small singular directions slowly in a
    matrix update. Muon orthogonalises the momentum instead, so every direction moves at the same rate.
    """

    def __init__(
        self,
        params,
        lr=0.02,
        momentum=0.95,
        betas=(0.9, 0.999),
        exclude=(),
        batch_ns=False,
        ns_steps=5,
        ns_coefs=NS_STOCK,
    ):
        super().__init__(params, {"lr": lr, "momentum": momentum, "betas": betas, "weight_decay": 0.0})
        # `exclude`: matrices that take the Adam path (the tied embedding is 36% of NS flops and the
        # reference Muon never orthogonalises it). `batch_ns`: one bmm per shape instead of 3 kernels
        # per matrix (MATH 1.23: 0.45 -> 1.72 TFLOP/s, bit-comparable iterates).
        self._dense_skip = {id(p) for p in exclude}
        self.batch_ns = batch_ns
        self.ns_steps = ns_steps
        self.ns_coefs = ns_coefs

    @torch.no_grad()
    def step(self):
        if self.batch_ns:
            return self._step_batched()
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if p.dim() >= 2 and id(p) not in self._dense_skip:
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                    m = st["m"].mul_(g["momentum"]).add_(p.grad)
                    upd = newton_schulz5(p.grad.add(m, alpha=g["momentum"]), self.ns_steps, self.ns_coefs)
                    # scale by the aspect ratio, as the reference implementation does
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.add_(upd, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)
                else:
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                        st["v"] = torch.zeros_like(p)
                    b1, b2 = g["betas"]
                    st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                    p.addcdiv_(st["m"], st["v"].sqrt().add_(1e-8), value=-g["lr"])

    @torch.no_grad()
    def _step_batched(self):
        """Two passes over the dense matrices so every shape group is orthogonalised in one bmm."""
        from trainer.nsbatch import batched  # noqa: PLC0415  (keeps the plain path free of the import)

        for g in self.param_groups:
            dense, scaled = [], []
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if p.dim() >= 2 and id(p) not in self._dense_skip:
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                    m = st["m"].mul_(g["momentum"]).add_(p.grad)
                    dense.append(p.grad.add(m, alpha=g["momentum"]))
                    scaled.append(p)
            for p, upd in zip(scaled, batched(dense, self.ns_steps, self.ns_coefs), strict=True):
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)
            for p in g["params"]:
                if p.grad is None or (p.dim() >= 2 and id(p) not in self._dense_skip):
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                b1, b2 = g["betas"]
                st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.addcdiv_(st["m"], st["v"].sqrt().add_(1e-8), value=-g["lr"])


class Lion(torch.optim.Optimizer):
    """Sign-based update with decoupled weight decay (Chen et al. 2023). One state tensor, not two."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99)):
        super().__init__(params, {"lr": lr, "betas": betas, "weight_decay": 0.0})

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["m"] = torch.zeros_like(p)
                m = state["m"]
                update = m.mul(b1).add_(p.grad, alpha=1 - b1).sign_()
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(update, alpha=-g["lr"])


# shortcut: Adam8's state does not round-trip through load_ckpt, screening only,
# upgrade with an encode/decode pair in save_ckpt if an opt8 run ever needs resume
_OPTS = {
    "muon": lambda g, c: Muon(g, lr=c.lr),
    "adamw_fused": lambda g, c: torch.optim.AdamW(g, lr=c.lr, fused=True),
    "lion": lambda g, c: Lion(g, lr=c.lr),
    "sgd": lambda g, c: torch.optim.SGD(g, lr=c.lr, momentum=0.9, nesterov=True),
    "opt8": lambda g, c: Adam8(g, lr=c.lr),
}


def make_optimizer(model, cfg: TrainCfg):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    if cfg.opt.startswith("rule_"):
        return RuleAdamW(groups, rule=cfg.opt.removeprefix("rule_"), lr=cfg.lr)
    if cfg.opt.startswith("muon"):
        # `muon_batch`: one bmm per shape group; `_noemb`: the tied embedding and the position table take
        # the Adam path (36% of NS flops on the micro rung, and no reference Muon orthogonalises them).
        name, ns_steps, ns_coefs = cfg.opt, cfg.ns_steps, NS_STOCK
        if name.endswith("_ns4"):
            # four refit iterations: fewer matmuls AND a tighter band than the stock five (`bench/ns_poly.py`)
            name, ns_steps, ns_coefs = name.removesuffix("_ns4"), 4, NS_REFIT4
        exclude = []
        if name.endswith("_noemb"):
            exclude = [m.weight for m in (getattr(model, "emb", None), getattr(model, "pos", None)) if m is not None]
        return Muon(groups, lr=cfg.lr, batch_ns=name != "muon", exclude=exclude, ns_steps=ns_steps, ns_coefs=ns_coefs)
    make = _OPTS.get(cfg.opt)
    return make(groups, cfg) if make else torch.optim.AdamW(groups, lr=cfg.lr)


def _amp_context(cfg: TrainCfg, dev):
    """Autocast context for mixed precision.

    fp16 only, deliberately. This card is Turing (sm_75): it has fp16 tensor cores and no bf16
    support at all, so torch's bf16 autocast would fall back to fp32 maths with extra casts.
    """
    if cfg.amp == "none":
        return contextlib.nullcontext()
    if cfg.amp != "fp16":
        raise ValueError("amp must be 'none' or 'fp16', got %r" % (cfg.amp,))
    if dev.type != "cuda":
        raise ValueError("amp='fp16' needs CUDA; keep amp='none' on CPU")
    return torch.amp.autocast("cuda", dtype=torch.float16)


class StepMask:
    """Apply the boundary's bump to the optimiser STEP instead of to the gradient.

    Law 1.39 says why this exists: under Muon a per-weight mask on the GRADIENT is rotated away by the
    orthogonaliser and the two levers anti-compose (+0.1048 measured at the reference rung, kappa 3.17 vs
    0.96 under AdamW). Masking the step instead leaves the direction Muon chose intact and raises only the
    magnitude of weights sitting near the ternary threshold -- which is the effect the boundary lever is
    for. Nothing is masked forward, so the deployed artifact is unchanged by construction.

    Cost: one clone of the masked weights per step (40 MB at the reference rung) plus one elementwise
    kernel, i.e. the same price class as the boundary surrogate itself and no weight read.
    """

    def __init__(
        self,
        opt,
        model,
        a=0.5,
        s=0.05,
        t=0.5,
        target_g=None,
        anneal=0.0,
        reach=0.0,
        follow=0.0,
        cfg=None,
        shape="full",
        reach_cap=9.0,
    ):
        wrapped = [m for m in model.modules() if getattr(m, "levels", None)]
        if not wrapped:
            raise RuntimeError(
                "StepMask found no QAT-wrapped weight (no module carries `levels`): pass --qat, otherwise "
                "the mask has nothing to act on and the run is bit-identical to the plain arm."
            )
        self.opt = opt
        self.model = model
        self.a, self.s, self.t = float(a), float(s), float(t)
        # `target_g`: re-solve the amplitude every step from the LIVE bump mass, so the mask does not keep
        # pumping at full strength after the mass collapses (the controller's fixed point, MATH 1.40c).
        # `anneal`: multiply the amplitude by max(0, 1 - step/anneal) so it fades out over that many steps.
        self.target_g = None if target_g is None else float(target_g)
        self._ctrl = None
        self.anneal = float(anneal)
        # `reach`: hold eps_r*(1+a) constant instead of holding `a` constant. eps_r = lr/gamma falls with the
        # cosine, so a fixed `a` loses reach exactly when the schedule decays (bench/stepmask_sim.py); this
        # mode buys the lost reach back by raising the amplitude, which is the opposite schedule to `anneal`.
        self.reach = float(reach)
        # `reach_cap` bounds what `reach` may raise the amplitude to. The uncapped solver keeps eps_r*(1+a)
        # constant by letting a grow as 1/eps_r, which reaches a mean above 2 late in a cosine run; capping it
        # says the mask should give up reach rather than multiply the step by more than this.
        self.reach_cap = float(reach_cap)
        # `follow`: the parameter-free schedule the reach arithmetic prescribes (MATH 1.44). The mask can only
        # move a weight it already reaches, and reach = eps_r*(1+a) = (lr/gamma)(1+a), so the amplitude worth
        # paying is proportional to the LR: full at the peak, fading with the cosine, and ZERO once the step's
        # reach is smaller than the spacing of settled codes. No horizon, no target, one number: the peak.
        self.follow = float(follow)
        # `shape`: what the mask multiplies the step by.
        #   "amp"  -- k = 1 + a*bump, k in [1, 1+a]: the SHIPPED shape since the lever was built (this is the
        #             code as written, k never falls below 1, so nothing is ever damped);
        #   "supp" -- k = 1 - a*(1-bump), k in [1-a, 1]: the mirror image, which damps settled weights and
        #             leaves the threshold alone, so it cannot rotate Muon's orthogonalised direction (1.34).
        # The synthetic sandbox (bench/flip_law.py) prices the two apart and the shipped amplifier scores the
        # same as no mask at all there while the suppressor carries the whole gain, so "supp" is the shape
        # the arithmetic proposes to test -- it is NOT a variant of a shipped win, it is a new arm.
        if shape == "full":
            shape = "amp"
        if shape not in ("amp", "supp"):
            raise ValueError("StepMask shape %r is unknown: pass one of amp (the shipped amplifier) or supp" % (shape,))
        self.shape = shape
        self.cfg = cfg
        self.step_n = 0

    def __getattr__(self, name):  # param_groups, lr and every other optimizer attribute stay visible
        return getattr(self.opt, name)

    def zero_grad(self, *args, **kwargs):
        return self.opt.zero_grad(*args, **kwargs)

    def state_dict(self):
        # `step_n` drives anneal/reach/follow, so it belongs in the state: without it a resumed arm
        # restarts the anneal and reads the warmup LR again (finding 17)
        return {"opt": self.opt.state_dict(), "step_n": self.step_n}

    def load_state_dict(self, state):
        if "opt" not in state:  # a checkpoint written before the counter was saved
            self.opt.load_state_dict(state)
            return
        self.opt.load_state_dict(state["opt"])
        self.step_n = int(state["step_n"])

    def step(self, *args, **kwargs):
        masked = [
            (m.weight, m.weight.detach().clone())
            for m in self.model.modules()
            if getattr(m, "levels", None) and getattr(m, "weight", None) is not None and m.weight.dim() == 2
        ]
        self.opt.step(*args, **kwargs)
        amp = self.a
        if self.anneal > 0.0:
            amp *= max(0.0, 1.0 - self.step_n / self.anneal)
        if self.reach > 0.0 and self.cfg is not None:
            from trainer.loop import lr_at  # noqa: PLC0415  (same module: keeps the schedule in one place)

            g = sum(float(b.abs().mean(dim=1).mean()) for _w, b in masked) / max(1, len(masked))
            eps_r = lr_at(self.step_n, self.cfg) / max(1e-12, g)
            amp = min(max(self.reach / max(1e-12, eps_r) - 1.0, 0.0), self.reach_cap)
        if self.follow > 0.0 and self.cfg is not None:
            from trainer.loop import lr_at  # noqa: PLC0415  (same module: keeps the schedule in one place)

            amp = self.follow * min(1.0, lr_at(self.step_n, self.cfg) / max(1e-12, self.cfg.lr))
        if self.target_g is not None:
            from trainer import gctrl  # noqa: PLC0415  (kept lazy: gctrl imports qat, not needed otherwise)

            if self._ctrl is None:
                self._ctrl = gctrl.GCtrl(s=self.s, target=self.target_g)
            amp = float(self._ctrl.amplitude(gctrl.live_mass(self.model, s=self.s, t=self.t)))
        self.last_amp = amp  # logged so a controller's realised amplitude can be read back, not inferred
        self.step_n += 1
        with torch.no_grad():
            for w, before in masked:
                gamma = before.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
                r = before.abs() / gamma
                band = torch.exp(-(((r - self.t) / self.s) ** 2))
                k = 1.0 - amp * (1.0 - band) if self.shape == "supp" else 1.0 + amp * band
                w.copy_(before - k * (before - w))  # re-apply the same step, masked by shape


def train_step(model, opt, batch, cfg: TrainCfg, loss_fn=None, scaler=None):
    """One optimiser step with optional micro-batch accumulation."""
    if loss_fn is None:  # a DistributedDataParallel wrapper has no .loss
        loss_fn = model.loss if hasattr(model, "loss") else model.module.loss
    x, y = batch
    model.train()
    opt.zero_grad(set_to_none=True)
    # chunk count is what the loss is divided by, NOT cfg.accum: when accum does not divide the
    # batch the two differ, and dividing by cfg.accum scaled the gradient by chunks/accum (measured:
    # batch 4 with accum 3 reported 1.333x the true mean loss). accum splits one drawn batch, so it
    # is a memory lever; it does not enlarge the effective batch (drawn once, below).
    chunk = max(1, x.shape[0] // max(1, cfg.accum))
    offsets = range(0, x.shape[0], chunk)
    total = None
    # Take the device from the parameters, never from cfg: a cfg that disagrees with where
    # the model actually lives is the one bug the CPU-only tests cannot see.
    dev = next(model.parameters()).device
    scaled = scaler is not None and scaler.is_enabled()
    for i in offsets:
        xb, yb = x[i : i + chunk].to(dev), y[i : i + chunk].to(dev)
        with _amp_context(cfg, dev):
            out = model(xb)
            loss = loss_fn(out, yb) / len(offsets)
        if scaled:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        # one host sync per step, not one per chunk: .item() here stalled the device on every chunk
        total = loss.detach() if total is None else total + loss.detach()
    if scaled:
        scaler.unscale_(opt)  # clipping must see true magnitudes, not the scaled ones
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
    if STRICT and not math.isfinite(float(total.item()) if total is not None else 0.0):
        raise FloatingPointError(
            "loss is not finite at this step (loss=%r, grad_norm=%r): the run has diverged, so the "
            "checkpoint it would write is poison. FLOAT_OPS_STRICT=1 made that fail instead of continue." % (total, gn)
        )
    if scaled:
        scaler.step(opt)
        scaler.update()
    else:
        opt.step()
    return {"loss": float(total.item()) if total is not None else 0.0, "grad_norm": float(gn)}


def save_ckpt(path, model, opt, step, cfg: TrainCfg, source=None):
    """The RNG state is part of the checkpoint. Without it a resumed run re-seeds its data
    order and is no longer the same run."""
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "cfg": asdict(cfg),
            "source": source.state() if source is not None else None,
        },
        path,
    )


def load_ckpt(path, model, opt=None, source=None):
    # weights_only=True: the blob holds tensors, ints, strings and plain dicts, so nothing here
    # needs pickle's arbitrary-code path
    blob = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(blob["model"])
    if opt is not None:
        opt.load_state_dict(blob["opt"])
    if source is not None and blob.get("source") is not None:
        source.set_state(blob["source"])
    return blob["step"], blob["cfg"]


def run(
    model,
    data,
    cfg: TrainCfg,
    loss_fn=None,
    log_every=10,
    on_step=None,
    source=None,
    start_step=0,
    steps=None,
    opt=None,
):
    """Train for cfg.total_steps. data is a flat tensor, a Shards set, or a BatchSource.

    cfg.total_steps is the ABSOLUTE schedule horizon: the LR curve is defined against it, so
    a resumed run must pass the same value and advance start_step, not shrink the horizon.
    `steps` limits how many steps this call performs (default: the rest of the horizon).

    Returns (history, optimizer, source) so a caller can checkpoint the data position."""
    dev = next(model.parameters()).device
    if dev.type == "cuda" and not torch.are_deterministic_algorithms_enabled():
        warnings.warn(
            "training on GPU without deterministic algorithms: repeated runs of this "
            "code differ (measured 0.038-0.066 in 60-200 step micro losses). Call "
            "trainer.determinism.enable() before comparing two arms.",
            stacklevel=2,
        )

    opt = opt or make_optimizer(model, cfg)  # a resumed run must keep its AdamW moments
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp == "fp16" and dev.type == "cuda")
    src = source or as_source(data, seed=cfg.seed)
    hist = []
    end = cfg.total_steps if steps is None else min(cfg.total_steps, start_step + steps)
    for step in range(start_step, end):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        batch = src.next_batch(cfg.batch_size, cfg.seq_len)
        rec = train_step(model, opt, batch, cfg, loss_fn, scaler=scaler)
        rec["step"] = step
        rec["lr"] = lr_at(step, cfg)
        hist.append(rec)
        if on_step and step % log_every == 0:
            on_step(rec)
    return hist, opt, src
