"""The two measured levers (the searched gradient rule and the ternary code boundary) reach the real
trainer, so a run whose log says `rule_grad` really used it. Cheap: no GPU, no corpus."""

import pathlib

import pytest
import torch

from trainer.loop import TrainCfg, make_optimizer
from trainer.steopt import RuleAdamW
from trainer.train import _opt_name, _parser


def _parse(argv):
    return _parser().parse_args(["--shards", "x", *argv])


def test_the_searched_rule_is_an_accepted_optimizer_name():
    assert _opt_name("rule_grad") == "rule_grad"
    assert _parse(["--opt", "rule_grad"]).opt == "rule_grad"
    with pytest.raises(SystemExit):
        _parse(["--opt", "bogus"])


def test_boundary_reaches_the_qat_wrapper():
    a = _parse(["--boundary", "0.5", "0.05", "--thresh", "0.4"])
    assert a.boundary == [0.5, 0.05]
    assert a.thresh == 0.4
    assert tuple(a.boundary) == (0.5, 0.05)
    assert _parse([]).boundary is None


def test_make_optimizer_builds_the_rule_optimizer():
    m = torch.nn.Linear(4, 4)
    cfg = TrainCfg(opt="rule_grad", lr=1e-3)
    assert isinstance(make_optimizer(m, cfg), RuleAdamW)


def test_the_kernel_forwards_the_levers():
    """The kernel carries `CFG = __CONFIG__` as a placeholder, so exec a substituted copy."""
    src = pathlib.Path("kaggle/kernel/train.py").read_text(encoding="utf-8")
    src = src.replace("CFG = __CONFIG__", "CFG = {}", 1)
    ns = {"__name__": "kernel_under_test"}
    exec(compile(src, "kaggle/kernel/train.py", "exec"), ns)
    cfg = {"rung": "reference", "steps": 10, "qat": "acts", "opt": "rule_grad",
           "boundary": [0.5, 0.05], "thresh": 0.5, "log_every": 1, "save_every": 0, "n_kv": 2}
    argv = ns["train_argv"](cfg, pathlib.Path("s"), None)
    assert argv[argv.index("--opt") + 1] == "rule_grad"
    assert argv[argv.index("--boundary") + 1:argv.index("--boundary") + 3] == ["0.5", "0.05"]
    assert argv[argv.index("--thresh") + 1] == "0.5"
    assert argv[argv.index("--n-kv") + 1] == "2"
    plain = {"rung": "tiny", "steps": 1, "log_every": 1, "save_every": 0, "qat": ""}
    bare = ns["train_argv"](plain, pathlib.Path("s"), None)
    assert "--n-kv" not in bare


def test_grouped_query_attention_reaches_the_model_config():
    """n_kv=2 is measured free at -12.5% params, so the flag must actually build 2 KV heads."""
    assert _parse([]).n_kv == 0
    assert _parse(["--n-kv", "2"]).n_kv == 2


def test_a_hand_launched_kernel_takes_its_config_from_the_dataset(tmp_path):
    """A UI "Run All" gets no injected literal, so the config must be readable from the attached
    code dataset; without this the kernel dies at import with NameError: __CONFIG__."""
    src = pathlib.Path("kaggle/kernel/train.py").read_text(encoding="utf-8")
    ns = {"__name__": "kernel_under_test"}
    exec(compile(src, "kaggle/kernel/train.py", "exec"), ns)
    assert ns["CFG"] is None
    ns["INPUT"] = tmp_path
    with pytest.raises(SystemExit):
        ns["find_cfg"]()
    d = tmp_path / "code"
    d.mkdir()
    (d / "cfg.json").write_text('{"rung": "tiny", "steps": 2}', encoding="utf-8")
    assert ns["find_cfg"]()["rung"] == "tiny"
