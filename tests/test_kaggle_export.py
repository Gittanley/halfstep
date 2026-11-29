"""The Kaggle export step must fail loudly: v32 ran with export=fp16 and wrote no file at all, so the
run reported COMPLETE while the deployable model silently did not exist."""

import importlib.util
import pathlib

import pytest

KERNEL = pathlib.Path(__file__).resolve().parents[1] / "kaggle" / "kernel" / "train.py"


def _module():
    spec = importlib.util.spec_from_file_location("kaggle_kernel_train", KERNEL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_export_without_a_checkpoint_is_an_error(tmp_path, monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "WORK", tmp_path)
    with pytest.raises(SystemExit, match="never written"):
        mod.export({"rung": "tiny", "export": "ternary", "qat": "acts"})


def test_ternary_export_without_qat_is_an_error(tmp_path, monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "WORK", tmp_path)
    (tmp_path / "ck.pt").write_bytes(b"not a real checkpoint")
    with pytest.raises(SystemExit, match="needs a --qat run"):
        mod.export({"rung": "tiny", "export": "ternary", "qat": "none"})


def test_export_none_does_nothing(tmp_path, monkeypatch):
    mod = _module()
    monkeypatch.setattr(mod, "WORK", tmp_path)
    assert mod.export({"rung": "tiny", "export": "none", "qat": "acts"}) is None


def test_a_stale_code_dataset_is_named_not_argparse_answered(tmp_path):
    """v33 died on `argument --opt: unknown optimizer 'muon_batch_noemb'` because the uploaded code
    dataset predated Muon: a ten-second argparse error that reads like a trainer bug."""
    mod = _module()
    mod.CFG = {"code_stamp": "new"}
    (tmp_path / "trainer").mkdir()
    (tmp_path / "trainer" / "CODE_STAMP").write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        mod.check_stamp(tmp_path)
    assert "stale" in str(exc.value) and "upload" in str(exc.value)


def test_a_matching_or_absent_stamp_passes(tmp_path):
    mod = _module()
    (tmp_path / "trainer").mkdir()
    mod.CFG = {"code_stamp": "same"}
    (tmp_path / "trainer" / "CODE_STAMP").write_text("same", encoding="utf-8")
    mod.check_stamp(tmp_path)
    mod.CFG = None  # a hand-launched UI run carries no stamp and must not be refused
    (tmp_path / "trainer" / "CODE_STAMP").write_text("anything", encoding="utf-8")
    mod.check_stamp(tmp_path)


def _cfg(**kw):
    base = {"rung": "reference", "steps": 94545, "qat": "acts", "log_every": 5000, "save_every": 47272}
    return {**base, **kw}


def test_gctrl_and_lr_reach_the_trainer_command_line():
    """A hero arm is only worth pushing if the lever it tests actually lands on the command line: a key the
    kernel drops silently trains the wrong model for three GPU-hours (v33 taught this with --opt)."""
    argv = _module().train_argv(_cfg(g_ctrl=16, lr=0.01, opt="muon_batch_noemb"), "s", "v")
    assert argv[argv.index("--g-ctrl") + 1] == "16"
    assert argv[argv.index("--lr") + 1] == "0.01"
    assert argv[argv.index("--opt") + 1] == "muon_batch_noemb"


def test_an_unset_lever_adds_no_flag():
    argv = _module().train_argv(_cfg(), "s", "v")
    for flag in ("--g-ctrl", "--g-open", "--lr", "--opt", "--amp"):
        assert flag not in argv


def test_export_still_runs_when_the_trainer_exits_with_the_childs_code(monkeypatch):
    """--gpus N relaunches under torchrun and exits with the child's return code, which is 0 on
    success. That exit must not skip the export: v35 did exactly that and produced no model."""
    import trainer.train as train_mod

    mod = _module()
    calls = []
    monkeypatch.setattr(mod, "train_argv", lambda cfg, shards, valid: [])
    monkeypatch.setattr(train_mod, "main", lambda argv: (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setattr(mod, "export", lambda cfg: calls.append(cfg))
    mod.run({"rung": "tiny"}, None, None)
    assert len(calls) == 1


def test_a_failed_trainer_does_not_export(monkeypatch):
    import trainer.train as train_mod

    mod = _module()
    calls = []
    monkeypatch.setattr(mod, "train_argv", lambda cfg, shards, valid: [])
    monkeypatch.setattr(train_mod, "main", lambda argv: (_ for _ in ()).throw(SystemExit(2)))
    monkeypatch.setattr(mod, "export", lambda cfg: calls.append(cfg))
    with pytest.raises(SystemExit):
        mod.run({"rung": "tiny"}, None, None)
    assert calls == []
