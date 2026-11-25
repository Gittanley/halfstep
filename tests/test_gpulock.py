"""One GPU job per machine: the lock must refuse a second live holder and free itself afterwards."""

import subprocess
import sys

import pytest

from tests._gpu import skip_if_busy
from trainer import gpulock


def _release():
    while gpulock._HELD:
        gpulock._HELD.pop().close()


def test_second_hold_is_refused_and_released_on_close():
    skip_if_busy()
    first = gpulock.hold()
    assert first.closed is False
    with pytest.raises(SystemExit) as err:
        gpulock.hold()
    assert "another GPU job holds" in str(err.value)
    _release()
    gpulock.hold()
    _release()


def test_two_trainer_processes_cannot_share_the_gpu():
    skip_if_busy()
    """Two real trainers, not two calls in one process: the loser exits before allocating anything."""
    cmd = [
        sys.executable,
        "-m",
        "trainer.train",
        "--rung",
        "tiny",
        "--shards",
        "data/shards_full",
        "--steps",
        "6",
        "--log-every",
        "100",
        "--no-deterministic",
    ]
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
    outs = [p.communicate(timeout=180)[0] for p in procs]
    refused = [o for o in outs if "another GPU job holds" in o]
    trained = [o for o in outs if "tok/s" in o]
    assert len(refused) == 1, outs
    assert len(trained) == 1, outs
    assert [p.returncode for p in procs].count(0) == 1
