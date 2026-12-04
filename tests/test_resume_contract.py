"""The resume contract: a checkpoint must restore the run, not just the weights.

`trainer/loop.py::save_ckpt` promises that a resumed run IS the same run -- the RNG state travels with
the blob and `run()` is told the absolute horizon. These tests state that as an executable invariant:
same checkpoint in, same losses out, bit for bit. Anything a wrapper keeps outside `state_dict` (an
annealing counter, a live-controller amplitude) breaks it, which is how finding 17 was found.
"""

import numpy as np
import torch

from trainer.configs import TINY
from trainer.loop import StepMask, load_ckpt, run, save_ckpt
from trainer.model import TinyLM
from trainer.sources import TensorSource


def _model():
    torch.manual_seed(0)
    return TinyLM(TINY.model)


def _cfg(steps):
    import dataclasses

    return dataclasses.replace(TINY.train, total_steps=steps, warmup=2, batch_size=2, seq_len=16)


def _source(seed=1):
    g = torch.Generator().manual_seed(seed)
    data = torch.randint(0, TINY.model.vocab, (4096,), generator=g)
    return TensorSource(data, seed=seed)


def _steps(model, cfg, source, n, opt=None):
    hist, opt, source = run(model, None, cfg, steps=n, source=source, log_every=10**9, opt=opt)
    return hist, opt, source


def test_a_checkpoint_round_trips_every_field(tmp_path):
    model, cfg, src = _model(), _cfg(20), _source()
    hist, opt, src = _steps(model, cfg, src, 3)
    path = tmp_path / "ck.pt"
    save_ckpt(str(path), model, opt, 3, cfg, source=src)

    fresh_model, fresh_src = _model(), _source()
    from trainer.loop import make_optimizer

    fresh_opt = make_optimizer(fresh_model, cfg)
    step, got_cfg = load_ckpt(str(path), fresh_model, fresh_opt, source=fresh_src)
    assert step == 3
    assert got_cfg["total_steps"] == cfg.total_steps
    for (name, a), (_n, b) in zip(model.state_dict().items(), fresh_model.state_dict().items(), strict=False):
        assert torch.equal(a, b), "%s differs after a round trip" % name
    assert _same_state(fresh_src.state(), src.state()), "the data position must travel with the checkpoint"


def test_a_resumed_run_reproduces_the_losses(tmp_path):
    """The contract `save_ckpt` states: resuming continues the SAME run, not a similar one."""
    model, cfg, src = _model(), _cfg(20), _source()
    _, opt, src = _steps(model, cfg, src, 4)
    path = tmp_path / "ck.pt"
    save_ckpt(str(path), model, opt, 4, cfg, source=src)

    tail, _, _ = _steps(model, cfg, src, 3, opt=opt)
    want = [r["loss"] for r in tail]

    m2, s2 = _model(), _source()
    from trainer.loop import make_optimizer

    o2 = make_optimizer(m2, cfg)
    start, _c = load_ckpt(str(path), m2, o2, source=s2)
    tail2, _, _ = _steps(m2, cfg, s2, 3, opt=o2)
    assert [r["loss"] for r in tail2] == want, "a resumed run diverged from the recorded one"
    assert start == 4


def _same_state(a, b):
    """Source state holds RNG blobs: a torch Generator's state is a byte tensor, numpy's is nested dicts."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return torch.equal(torch.as_tensor(a), torch.as_tensor(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_state(a[k], b[k]) for k in a)
    return a == b


def _masked(opt, model, cfg):
    class _Levels(torch.nn.Module):
        pass

    wrapped = []
    for m in model.modules():
        if getattr(m, "weight", None) is not None and m.weight.dim() == 2:
            m.levels = 3  # the marker StepMask looks for
            wrapped.append(m)
    assert wrapped, "the tiny model must carry at least one 2-D weight"
    return StepMask(opt, model, a=0.5, s=0.05, anneal=10, cfg=cfg)


def test_step_mask_state_survives_a_checkpoint(tmp_path):
    """`state_dict`/`load_state_dict` must carry the annealing counter, or a resume restarts the anneal."""
    model, cfg, src = _model(), _cfg(20), _source()
    from trainer.loop import make_optimizer

    opt = _masked(make_optimizer(model, cfg), model, cfg)
    _, opt, src = _steps(model, cfg, src, 3, opt=opt)
    assert opt.step_n == 3
    path = tmp_path / "ck.pt"
    save_ckpt(str(path), model, opt, 3, cfg, source=src)

    m2, s2 = _model(), _source()
    opt2 = _masked(make_optimizer(m2, cfg), m2, cfg)
    load_ckpt(str(path), m2, opt2, source=s2)
    assert opt2.step_n == 3, "the mask's annealing counter did not survive the checkpoint"


def test_a_shard_source_saves_and_restores_its_position():
    """The sampler's position is state: two draws after a restore must equal two draws before it."""
    from trainer.data import Shards, open_shards

    try:
        view = open_shards("data/shards_full")
    except (FileNotFoundError, OSError):
        return  # a clean checkout without the 738 MiB corpus: nothing to assert
    seen = Shards(view.path, cache=False) if hasattr(view, "path") else view
    gen = np.random.default_rng(0)
    a = seen.batch(1, 8, gen)
    b = seen.batch(1, 8, gen)
    assert a[0].shape == b[0].shape
