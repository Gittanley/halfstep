"""A whole MLP training step that never leaves the device.

The handle API alone still stopped at the host between every layer (float round trip), at the loss
(host softmax over a 16 MB logits matrix) and at the optimiser (numpy AdamW plus a full ternary
re-pack, 60.5 ms). Measured, that capped the step at 0.48 T-MAC/s against 4.13 in the kernels.

Here the only things that cross the bus are the batch of activations going in and one float loss
coming out. Weights, codes, moments, activations and gradients stay resident.

Usage:
    m = DeviceMLP(vocab=8192, d=512, hidden=2, tokens=512)
    loss = m.step(x, targets, lr=3e-3, step=1)
"""
import contextlib

import numpy as np

from trainer import intops
from trainer.intdev import DeviceLayer

F32 = np.float32


class DeviceMLP:
    """Multi-layer perceptron: hidden x (Linear + ReLU) then a Linear head, all integer internals."""

    def __init__(self, vocab, d, hidden, tokens, seed=0, wgrad="float", learn_gamma=False):
        if wgrad not in ("float", "int"):
            raise ValueError("wgrad must be 'float' or 'int'")
        self.wgrad = wgrad
        self.learn_gamma = learn_gamma
        self.vocab, self.d, self.hidden, self.tokens = vocab, d, hidden, tokens
        rng = np.random.default_rng(seed)
        self.layers = [DeviceLayer(d, d, tokens) for _ in range(hidden)]
        self.head = DeviceLayer(vocab, d, tokens)
        for layer in self.layers:
            layer.load_f32(rng.normal(0, 1.0 / np.sqrt(d), (d, d)).astype(F32))
        self.head.load_f32(rng.normal(0, 1.0 / np.sqrt(d), (vocab, d)).astype(F32))

        lib = intops.lib()
        self._lib = lib
        n_x = tokens * d
        n_logits = tokens * vocab
        self.d_x = lib.chn_scratch(n_x * 4)
        # one pre-activation buffer PER hidden layer: a single buffer would be overwritten by the
        # next layer's forward and the backward pass would mask dX with the wrong layer's mask
        self.d_z = [lib.chn_scratch(n_x * 4) for _ in range(hidden)]
        self.d_loss = lib.chn_scratch(4)
        self.d_logits = lib.chn_scratch(n_logits * 4)
        self.d_targets = lib.chn_scratch(tokens * 4)
        if not all((self.d_x, self.d_loss, self.d_logits, self.d_targets, *self.d_z)):
            raise RuntimeError("device scratch allocation failed")
        self._host_targets = np.zeros(tokens, np.int32)

    # -- device-side primitives, each returning a checked status ---------------------------------
    def _check(self, rc, what):
        if rc:
            raise RuntimeError("%s rc=%d: %s"
                               % (what, rc, self._lib.intgemm_last_error().decode()))

    def forward(self, x, targets):
        """Uploads the batch, runs every layer forward and the softmax, returns the mean loss."""
        x = np.ascontiguousarray(x, dtype=F32)
        self._check(self._lib.chn_copy_h2d(self.d_x, intops._ptr(x), x.nbytes), "copy x")
        self._host_targets[:] = np.asarray(targets, dtype=np.int32)
        self._check(self._lib.chn_copy_h2d(self.d_targets, intops._ptr(self._host_targets),
                                          self._host_targets.nbytes), "copy targets")
        cur = self.d_x
        self._acts = []                              # the float activation each layer consumed
        n = self.tokens * self.d
        for i, layer in enumerate(self.layers):
            self._acts.append(cur)
            self._check(self._lib.il_fwd_dev(layer._h, cur, self.tokens), "il_fwd_dev")
            out = self._lib.il_dev_ptr(layer._h, 0)
            # keep the pre-activation for the ReLU mask, then activate in place
            self._check(self._lib.chn_copy_d2d(self.d_z[i], out, n * 4), "save z")
            self._check(self._lib.chn_relu_fwd(out, n), "chn_relu_fwd")
            cur = out
        self._acts.append(cur)
        self._check(self._lib.il_fwd_dev(self.head._h, cur, self.tokens), "il_fwd_dev (head)")
        logits = self._lib.il_dev_ptr(self.head._h, 0)
        self._check(self._lib.chn_zero(self.d_loss, 4), "zero loss")
        self._check(self._lib.chn_ce(logits, self.d_targets, self.tokens, self.vocab,
                                     self.d_loss, self.d_logits), "chn_ce")
        loss = np.zeros(1, F32)
        self._check(self._lib.chn_copy_d2h(intops._ptr(loss), self.d_loss, 4), "read loss")
        return float(loss[0]) / self.tokens

    def backward(self):
        """Runs backward from dLogits, leaving each layer's dW on the device."""
        n = self.tokens * self.d
        cur = self.d_logits
        # d(a_H) -> d(z_{H-1}) needs the LAST hidden layer's own mask, so mask index == layer index
        self._bwd(self.head, len(self.layers), cur)
        cur = self._lib.il_dev_ptr(self.head._h, 1)
        for i in range(len(self.layers) - 1, -1, -1):
            self._check(self._lib.chn_relu_bwd(cur, self.d_z[i], n), "chn_relu_bwd")
            self._bwd(self.layers[i], i, cur)
            cur = self._lib.il_dev_ptr(self.layers[i]._h, 1)

    def _bwd(self, layer, act_index, d_dyf):
        if self.wgrad == "float":
            self._check(self._lib.il_bwd_dev_f32w(layer._h, d_dyf, self._acts[act_index],
                                                  self.tokens), "il_bwd_dev_f32w")
        else:
            self._check(self._lib.il_bwd_dev(layer._h, d_dyf, self.tokens), "il_bwd_dev")

    def apply(self, lr, step, wd=0.01, b1=0.9, b2=0.999, eps=1e-8):
        for layer in [*self.layers, self.head]:
            if self.learn_gamma:
                self._check(self._lib.il_apply_gamma(layer._h, lr, wd, b1, b2, eps, step),
                            "il_apply_gamma")
            else:
                self._check(self._lib.il_apply(layer._h, lr, wd, b1, b2, eps, step), "il_apply")

    def step(self, x, targets, lr, step):
        loss = self.forward(x, targets)
        self.backward()
        self.apply(lr, step)
        return loss

    def close(self):
        for layer in [*self.layers, self.head]:
            layer.close()
        # idempotent: __del__ calls close() after an explicit close(), and freeing a device
        # pointer twice leaves a CUDA error that makes later transfers fail with "invalid argument"
        for name in ("d_x", "d_loss", "d_logits", "d_targets"):
            ptr = getattr(self, name, None)
            if ptr:
                self._lib.chn_free(ptr)
                setattr(self, name, None)
        for i, ptr in enumerate(self.d_z):
            if ptr:
                self._lib.chn_free(ptr)
                self.d_z[i] = None

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()
