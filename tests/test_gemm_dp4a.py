import pathlib
import re

import pytest

from tests._nvcc import compile_info, verifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
CU = ROOT / "trainer" / "csrc" / "gemm_dp4a.cu"


@pytest.fixture(scope="module")
def output():
    run = verifier(CU)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def test_ternary_gemm_is_bit_exact_against_the_cpu_reference(output):
    """Deterministic gate: int32 accumulators must match an exact integer replay."""
    assert output.count("int32 exact: OK") == 3, output
    assert output.count("scaled: OK") == 3, output
    assert "VERIFY OK" in output


def test_scaled_epilogue_is_exact_not_merely_close(output):
    assert output.count("max rel 0.00e+00") == 3, output


def test_boundary_shape_is_covered(output):
    """K=400 is not a multiple of the 128-wide k block: the tail must be masked."""
    line = [ln for ln in output.splitlines() if "odd/boundary" in ln]
    assert line and "int32 exact: OK" in line[0]


def test_throughput_is_reported_with_a_median_of_five(output):
    import subprocess

    busy = subprocess.run(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if busy.returncode == 0 and busy.stdout.strip().isdigit() and int(busy.stdout.strip()) > 20:
        pytest.skip("shared card is busy; contention reads 1.4 T-MAC/s where an idle card reads 4.1")
    m = re.search(r"throughput \(median of 5\): ([0-9.]+) T-MAC/s = ([0-9.]+)%", output)
    assert m, output
    assert float(m.group(1)) > 2.0, "below the noise-tolerant floor"


def test_no_register_spill_is_announced_at_build_time():
    """A spill silently costs ~2.4x (measured 1.41 vs 3.50 T-MAC/s)."""
    info = compile_info(CU)
    assert "0 bytes spill stores" in info, info
