"""The cache is only safe if its signature is complete: every knob that moves the number is in the key."""

import json

import pytest

from bench import control_cache

BASE = {
    "rung": "micro",
    "train": "data/shards_wt2",
    "steps": 700,
    "seed": 0,
    "rule": "adam",
    "qat_on": True,
    "thresh": 0.5,
    "lr_scale": 1.0,
    "grad_c": None,
    "grad_b": None,
    "boundary": None,
    "diag_every": None,
    "band": 0.25,
    "g_target": None,
    "deterministic": True,
    "sketch_k": 0,
    "acts": False,
    "opt": "adam",
}


def test_a_missing_knob_is_an_error_not_a_silent_extra_cache_hit():
    kw = dict(BASE)
    del kw["thresh"]
    with pytest.raises(ValueError, match="thresh"):
        control_cache.signature(**kw)


def test_every_knob_changes_the_key():
    good = control_cache.signature(**BASE)
    assert control_cache.signature(**dict(reversed(list(BASE.items())))) == good
    for k, v in BASE.items():
        if k == "qat_on":
            changed = {**BASE, k: False}
        elif k == "rung":
            changed = {**BASE, k: "small"}
        elif isinstance(v, bool):
            changed = {**BASE, k: not v}
        elif v is None:
            changed = {**BASE, k: 0.05}
        elif isinstance(v, str):
            changed = {**BASE, k: v + "_other"}
        else:
            changed = {**BASE, k: v + 0.5}
        assert control_cache.signature(**changed) != good, k


def test_put_then_load_returns_the_row(tmp_path):
    path = tmp_path / "controls.json"
    assert control_cache.load(str(path)) == {}
    sig = control_cache.signature(**BASE)
    row = {"seed": 0, "rule": "adam", "val": 5.4108, "curve": [7.0, 6.5], "sec": 61.0}
    cache = control_cache.load(str(path))
    control_cache.put(cache, sig, row, str(path))
    assert control_cache.load(str(path))[sig]["val"] == pytest.approx(5.4108)


def test_report_separates_the_default_config_from_lr_and_fp32_files(tmp_path, capsys):
    runs = lambda v: {"adam": [{"seed": 0, "val": v, "curve": [7.0]}]}  # noqa: E731
    for name, val in (("rule_screen.json", 5.4106), ("rule_combo.json", 5.4050), ("rule_lr12.json", 5.4132)):
        (tmp_path / name).write_text(json.dumps({"runs": runs(val)}), encoding="utf-8")
    control_cache.report([str(tmp_path / "rule_*.json")])
    out = capsys.readouterr().out
    assert "same config run 2 times: spread 0.0056" in out
    assert "control steps paid: 3" in out


def test_the_signature_carries_a_code_stamp_so_a_fix_invalidates_the_cache():
    # learned 2026-11-27: a fixed live_mass() was invisible to the key and 9 stale runs were reused
    stamp = control_cache.code_stamp()
    assert len(stamp) == 12 and all(c in "0123456789abcdef" for c in stamp)
    sig = json.loads(control_cache.signature(**BASE))
    assert sig["code"] == stamp


def test_the_optimizer_is_in_the_key():
    """Muon sees the same STE gradient but walks a different path, so its rows must never satisfy an
    Adam arm's signature (PLAN X.6 item 2 runs both through one harness)."""
    adam = control_cache.signature(**BASE)
    muon = control_cache.signature(**{**BASE, "opt": "muon"})
    assert adam != muon
