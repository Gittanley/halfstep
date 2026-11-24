"""Offline test for the SLM (RHO-1) masked loss: tokens where the model already beats the
reference get dropped, and the loss is the mean over the kept ones."""

import torch

from bench.slm_screen import slm_loss_fn


def test_slm_drops_tokens_the_model_already_beats_the_reference_on():
    v, t = 4, 4
    yb = torch.tensor([[0, 1, 2, 3]])
    out = torch.zeros(1, t, v)
    out[0, 2, 2] = 5.0  # model is nearly perfect on token 2
    def ref(xb):
        return torch.zeros(1, t, v)
    x = torch.zeros(1, t, dtype=torch.long)
    log4 = torch.log(torch.tensor(4.0))

    # frac 1.0 keeps everything: mean of (log4, log4, ~0.0446, log4)
    full = slm_loss_fn(ref, x, 1.0)(out, yb)
    lm = torch.nn.functional.cross_entropy(out.reshape(-1, v), yb.reshape(-1), reduction="none")
    assert torch.allclose(full, lm.mean(), atol=1e-6)

    # frac 0.75 keeps the 3 tokens with the highest excess; token 2 has excess ~-1.34
    kept = slm_loss_fn(ref, x, 0.75)(out, yb)
    assert torch.allclose(kept, log4, atol=1e-4)

    # the mask is on excess, not raw loss: a token with high model loss but equal reference
    # loss is KEPT (all the log4 tokens have high loss and are kept)
    assert kept > 1.0
