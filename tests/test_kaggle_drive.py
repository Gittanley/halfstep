"""The push guard: the kaggle CLI returns 0 on a rejected push, so the text decides, not the rc.

Measured 2026-12-04: `kernels push` printed "Kernel push error: Maximum weekly GPU quota of 30.00 hours
reached." and exited 0, and `tools/kaggle_drive.py` then printed its own success line. Nothing had been
pushed. These tests pin the guard that reads the text.
"""

import subprocess

import pytest

from tools import kaggle_drive


def _out(text, rc=0):
    return subprocess.CompletedProcess(["kaggle"], rc, text, "")


def test_a_rejected_push_raises_even_though_the_cli_exits_zero():
    with pytest.raises(SystemExit) as err:
        kaggle_drive._refuse_push_error(_out("Kernel push error: invalid kernel id\n", rc=0))
    assert "push refused" in str(err.value)
    assert "invalid kernel id" in str(err.value)


def test_a_quota_rejection_names_the_refresh_time(monkeypatch):
    table = (
        "resource  used    remaining  total   refreshAt\n"
        "--------  ------  ---------  ------  -------------------------\n"
        "GPU       30.14h  0.00h      30.00h  2026-12-05T00:00:00+00:00\n"
    )
    monkeypatch.setattr(kaggle_drive, "kag", lambda *_a, **_k: _out(table))
    with pytest.raises(SystemExit) as err:
        kaggle_drive._refuse_push_error(_out("Kernel push error: Maximum weekly GPU quota of 30.00 hours reached.\n"))
    assert "2026-12-05T00:00:00+00:00" in str(err.value)


def test_a_real_push_is_not_an_error():
    text = "Kernel version 12 successfully pushed.  Use the link below to view the kernel\n"
    assert kaggle_drive._refuse_push_error(_out(text)) is None
