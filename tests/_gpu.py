"""One shared-card guard: a throughput or lock test on a GPU another job owns is not a measurement."""

import subprocess

BUSY = 20


def utilization():
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else None


def busy():
    u = utilization()
    return u is not None and u > BUSY


def skip_if_busy():
    if busy():
        import pytest

        pytest.skip("shared card is busy (%s%% util); a contended throughput number is not a result" % utilization())
