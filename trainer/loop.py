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
import warnings
from dataclasses import asdict, dataclass

import torch

from trainer.opt8 import Adam8
from trainer.sources import as_source  # batch sampling lives with the data, not the loop
from trainer.steopt import RuleAdamW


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


def lr_at(step, cfg: TrainCfg) -> float:
    """Linear warmup, then cosine to min_lr_frac. Step 0 is not a zero-LR step."""
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = min(1.0, (step - cfg.warmup) / max(1, cfg.total_steps - cfg.warmup))
    cos = 0.5 * (1.0 + math.cos(math.pi * p))
    return cfg.lr * (cfg.min_lr_frac + (1.0 - cfg.min_lr_frac) * cos)


def newton_schulz5(g, steps=5):
    """Orthogonalise a 2D tensor with the quintic Newton-Schulz iteration (Muon's core).

    Five iterations of X <- aX + (bA + cA^2)X with A = XX^T drive the singular values to ~1 without ever
    forming an SVD. Runs in float32: this card has no bf16 speedup and fp16 would lose the iteration.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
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

    def __init__(self, params, lr=0.02, momentum=0.95, betas=(0.9, 0.999)):
        super().__init__(params, {"lr": lr, "momentum": momentum, "betas": betas, "weight_decay": 0.0})

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if p.dim() >= 2:
                    if "m" not in st:
                        st["m"] = torch.zeros_like(p)
                    m = st["m"].mul_(g["momentum"]).add_(p.grad)
                    upd = newton_schulz5(p.grad.add(m, alpha=g["momentum"]))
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
        opt = RuleAdamW(groups, rule=cfg.opt.removeprefix("rule_"), lr=cfg.lr)
        # shortcut: the fused rule kernel stalls when the gradient comes from the int path (7.87 vs 4.06 nats
        # at step 150); upgrade when the interaction is explained, not merely measured
        if cfg.int_gemm:
            opt.mode = None
        return opt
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
