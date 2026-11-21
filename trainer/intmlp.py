"""trainer/intmlp.py -- a stacked integer model trained on real tokens.

Scope, stated so the result is not over-read: four integer linear layers (input projection, two
hidden, output) around a float embedding table and a float softmax. Attention is not here. What it
tests is what one layer could not: gradients flowing through several integer GEMMs, STE at depth,
AdamW over latent weights, and a loss curve on real shard data.

Every projection is IntLinear, so forward, dX and dW are all dp4a. The only float arithmetic is at
the edges: the embedding gather, the ReLU, the softmax and the loss.

The reference is the same architecture in torch float32, so comparing the two loss curves compares
quantisation, not architecture.
"""
import numpy as np
import torch

from trainer.intlayer import IntLinear


class Param:
    """A float32 array plus its gradient. Shared buffer, so in-place updates reach the layer."""

    def __init__(self, array):
        self.array = np.asarray(array, dtype=np.float32)
        self.grad = np.zeros_like(self.array)

    @property
    def ndim(self):
        return self.array.ndim

    def zero_grad(self):
        self.grad[...] = 0.0


def lr_schedule(peak, warmup, decay_at=None, decay_factor=0.1):
    """Warmup, then a two-stage decay. The BitNet authors report that 1-bit models take a HIGHER
    peak learning rate than full precision and gain from decaying it midway, so a flat schedule
    measures the absence of this function rather than the quantisation."""
    def at(step):
        if warmup and step < warmup:
            return peak * (step + 1) / warmup
        if decay_at is not None and step >= decay_at:
            return peak * decay_factor
        return peak
    return at


def clip_grad(params, max_norm=1.0):
    """Global-norm clip over every parameter gradient. Returns the norm before clipping."""
    if isinstance(params, dict):
        params = list(params.values())
    total = 0.0
    for par in params:
        total += float((par.grad.astype(np.float64) ** 2).sum())
    norm = float(np.sqrt(total))
    if norm > max_norm > 0:
        scale = max_norm / (norm + 1e-12)
        for par in params:
            par.grad *= scale
    return norm


class AdamW:
    """Decay applies only to matrices, never to 1-D parameters."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, wd=0.1):
        self.p = params
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, betas[0], betas[1], eps, wd
        self.m = {k: np.zeros_like(v.array) for k, v in params.items()}
        self.v = {k: np.zeros_like(v.array) for k, v in params.items()}
        self.t = 0

    def set_lr(self, lr):
        self.lr = lr

    def step(self):
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t
        for k, par in self.p.items():
            g = par.grad
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * (g * g)
            update = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)
            if par.ndim >= 2 and self.wd:
                par.array -= self.lr * self.wd * par.array
            par.array -= self.lr * update


class IntMLP:
    """embedding -> IntLinear -> ReLU -> ... -> IntLinear -> softmax."""

    def __init__(self, vocab, d, seed=0, n_hidden=2, dw_mode="float"):
        rng = np.random.default_rng(seed)
        self.vocab, self.d, self.dw_mode = vocab, d, dw_mode
        self.emb = Param(rng.normal(0.0, 1.0, (vocab, d)))
        scale = 1.0 / np.sqrt(d)
        self.linears = [IntLinear(rng.normal(0.0, scale, (d, d)).astype(np.float32),
                                  dw_mode=dw_mode) for _ in range(n_hidden)]
        self.out = IntLinear(rng.normal(0.0, scale, (vocab, d)).astype(np.float32),
                             dw_mode=dw_mode)

        self.params = {"emb": self.emb}
        for i, lin in enumerate(self.linears):
            self.params["l%d" % i] = Param(lin.w)       # shares lin.w's buffer
        self.params["out"] = Param(self.out.w)          # shares self.out.w's buffer

    # ------------------------------------------------------------------ forward / backward
    def forward(self, tokens):
        x = self.emb.array[tokens]                      # (B, T, d) float
        B, T, _ = x.shape
        h = x.reshape(B * T, self.d)
        self._acts = [h]
        for lin in self.linears:
            h = np.maximum(lin.forward(h), 0.0)
            self._acts.append(h)
        logits = self.out.forward(h)
        return logits.reshape(B, T, self.vocab)

    def loss_and_grad(self, tokens, targets):
        logits = self.forward(tokens)
        B, T, V = logits.shape
        flat = logits.reshape(-1, V)
        tgt = targets.reshape(-1)
        n = flat.shape[0]

        e = np.exp(flat - flat.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        loss = float(-np.log(np.clip(p[np.arange(n), tgt], 1e-12, None)).mean())

        for par in self.params.values():
            par.zero_grad()
        d = p
        d[np.arange(n), tgt] -= 1.0
        d /= n

        g = self.out.backward(d)
        self.params["out"].grad[...] = self.out._dw
        for i in reversed(range(len(self.linears))):
            g = g * (self._acts[i + 1] > 0.0)           # same mask the forward applied
            g = self.linears[i].backward(g)
            self.params["l%d" % i].grad[...] = self.linears[i]._dw
        np.add.at(self.emb.grad, tokens.reshape(-1), g.reshape(-1, self.d))
        return loss

    def after_step(self):
        """AdamW wrote into the shared buffers; the ternary codes must be rebuilt."""
        for lin in [*self.linears, self.out]:
            lin.refresh()


def model_torch(vocab, d, seed=0, n_hidden=2):
    """The identical architecture in float32, so a loss comparison isolates quantisation."""
    torch.manual_seed(seed)
    layers = []
    for _ in range(n_hidden):
        layers.append(torch.nn.Linear(d, d))
        layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(torch.nn.Embedding(vocab, d), *layers,
                               torch.nn.ReLU(), torch.nn.Linear(d, vocab))


def torch_step(model, opt, tokens, targets):
    B, T = tokens.shape
    h = model[0](torch.from_numpy(tokens)).reshape(B * T, -1)
    for m in model[1:]:
        h = m(h)
    logits = h.reshape(B, T, -1)
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), torch.from_numpy(targets).reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    return float(loss.item())
