import pathlib
import re
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CU = ROOT / "trainer" / "csrc" / "gemm_dx.cu"
EXE = ROOT / "trainer" / "csrc" / "gemm_dx.exe"


@pytest.fixture(scope="module")
def output():
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available")
    EXE.unlink(missing_ok=True)
    r = subprocess.run(["nvcc", "-O3", "-arch=native", "-o", str(EXE), str(CU)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert EXE.exists(), "nvcc reported success but produced no binary"
    run = subprocess.run([str(EXE)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def test_activation_gradient_is_bit_exact(output):
    """dX[m][n] = sum_k dOut[m][k] * W[k][n], with W read through the ternary LUT."""
    assert output.count("int32 exact: OK") == 3, output
    assert output.count("scaled: OK") == 3, output
    assert "VERIFY OK" in output


def test_tail_shape_with_odd_k(output):
    line = [ln for ln in output.splitlines() if "tail" in ln]
    assert line and "int32 exact: OK" in line[0]


def test_dx_runs_near_the_forward_rate(output):
    m = re.search(r"throughput \(median of 5\): ([0-9.]+) T-MAC/s", output)
    assert m, output
    assert float(m.group(1)) > 2.5, "integer dX must stay near the forward rate to be worth it"


def test_gamma_folding_error_is_small_in_l2_not_per_element(output):
    """Folding W gamma into dOut before quantising: the L2 error is the meaningful
    figure. Per-element relative error is unbounded because dX is a sum of K terms
    that cancels near zero, so the worst element says nothing about the loss."""
    m = re.search(r"relative L2 error ([0-9.]+)%", output)
    assert m, output
    assert float(m.group(1)) < 2.0, "L2 error above 2% would question integer dX"


def test_no_register_spill():
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available")
    r = subprocess.run(["nvcc", "-O3", "-arch=native", "-Xptxas", "-v", "-o", str(EXE), str(CU)],
                       capture_output=True, text=True)
    assert "0 bytes spill stores" in (r.stdout + r.stderr)
