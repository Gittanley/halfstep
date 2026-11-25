import numpy as np
import pytest

from bench.decay_law import power_fit, rows


def test_power_fit_recovers_a_known_power_law():
    ts = np.arange(1.0, 701.0)
    ys = 1.0 + 3.0 * ts**-0.25
    fit = power_fit(ts, ys)
    assert fit["p"] == pytest.approx(0.25, abs=1e-9)
    assert fit["a"] == pytest.approx(1.0, abs=1e-6)
    assert fit["b"] == pytest.approx(3.0, abs=1e-6)
    assert fit["rmse"] < 1e-6


def test_power_fit_floor_never_exceeds_the_observed_minimum():
    ts = np.arange(1.0, 51.0)
    ys = 2.0 + 1.0 * ts**-0.3
    fit = power_fit(ts, ys)
    assert fit["a"] <= float(ys.min()) + 1e-12


def test_rows_skip_the_unpooled_corpus(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs").mkdir()
    curve = [5.0 - 0.001 * i for i in range(300)]
    for stem in ("rule_ok", "rule_ts_small"):
        body = {"runs": {"adam": [{"curve": curve}]}}
        (tmp_path / "logs" / f"{stem}.json").write_text(__import__("json").dumps(body), encoding="utf-8")
    got = rows()
    assert [r["file"] for r in got] == ["rule_ok"]
