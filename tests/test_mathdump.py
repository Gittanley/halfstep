"""The emitted numpy math must be the model, or the dump is worthless to a symbolic search."""

import pathlib
import time

from bench.mathdump import check, check_fwd, emit, trace, trace_fwd
from trainer.model import ModelCfg, TinyLM

CFG = ModelCfg(vocab=64, ctx=16, d=16, layers=1, heads=2, ffn=32)


def _emit(tmp_path, fname, model, fwd):
    if fwd:
        gm, x, ref = trace_fwd(model=model, seq=CFG.ctx)
        path = pathlib.Path(tmp_path) / "forward_math.py"
        used, _ = emit(gm, path, "test forward", "forward")
        params = {t: getattr(gm, t).detach().numpy().copy() for t in used}
        return path, params, x, ref
    gm, _m, x, y, ref = trace(model=model, seq=CFG.ctx)
    path = pathlib.Path(tmp_path) / "backward_math.py"
    used, _ = emit(gm, path, "test step", "backward")
    params = {t: getattr(gm, t).detach().numpy().copy() for t in used}
    return path, params, (x, y), ref


def test_the_dumped_forward_reproduces_the_logits(tmp_path):
    model = TinyLM(CFG)
    path, params, x, ref = _emit(tmp_path, "f", model, fwd=True)
    abs_err, scale = check_fwd(path, x, ref, params)
    assert scale > 1e-3
    assert abs_err < 1e-3 * scale


def test_the_dumped_step_reproduces_the_loss_and_every_gradient(tmp_path):
    model = TinyLM(CFG)
    path, params, (x, y), ref = _emit(tmp_path, "b", model, fwd=False)
    loss, max_abs, _rel = check(path, x, y, ref, params)
    assert abs(loss - float(ref[0].detach())) < 1e-3
    scale = max(float(g.detach().abs().max()) for g in ref[1])
    assert scale > 1e-3
    assert max_abs < 1e-3 * scale


def test_the_dump_is_fast_enough_to_run_in_a_test():
    model = TinyLM(CFG)
    t0 = time.perf_counter()
    trace(model=model, seq=CFG.ctx)
    assert time.perf_counter() - t0 < 60.0
