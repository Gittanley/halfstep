import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CU = ROOT / "trainer" / "csrc" / "gemm_dp4a.cu"
EXE = ROOT / "trainer" / "csrc" / "gemm_dp4a.exe"


@pytest.fixture(scope="module")
def output():
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available")
    EXE.unlink(missing_ok=True)
    r = subprocess.run(["nvcc", "-O3", "-arch=native", "-o", str(EXE), str(CU)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    # stale-binary trap: nvcc can fail while an old exe is still on disk
    assert EXE.exists(), "nvcc reported success but produced no binary"
    run = subprocess.run([str(EXE)], capture_output=True, text=True)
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
    m = re.search(r"throughput \(median of 5\): ([0-9.]+) T-MAC/s = ([0-9.]+)%", output)
    assert m, output
    assert float(m.group(1)) > 2.0, "below the noise-tolerant floor"


def test_no_register_spill_is_announced_at_build_time():
    """A spill silently costs ~2.4x (measured 1.41 vs 3.50 T-MAC/s)."""
    r = subprocess.run(["nvcc", "-O3", "-arch=native", "-Xptxas", "-v", "-o", str(EXE), str(CU)],
                       capture_output=True, text=True)
    info = r.stdout + r.stderr   # nvcc sends -Xptxas -v output to stdout on Windows
    assert "0 bytes spill stores" in info, info
