import pathlib
import re
import subprocess

import pytest

from tests._nvcc import build, compile_info

ROOT = pathlib.Path(__file__).resolve().parents[1]
CU = ROOT / "trainer" / "csrc" / "gemm_dw.cu"


@pytest.fixture(scope="module")
def output():
    run = subprocess.run([str(build(CU))], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    return run.stdout


def test_weight_gradient_is_bit_exact_against_the_cpu_reference(output):
    """dW[i][j] = sum_t dOut[t,i] * act[t,j], exact int32 over the token axis."""
    assert output.count("int32 exact: OK") == 3, output
    assert output.count("scaled: OK") == 3, output
    assert "VERIFY OK" in output


def test_scaled_epilogue_is_exact(output):
    assert output.count("max rel 0.00e+00") == 3, output


def test_reduction_tail_is_covered(output):
    """T=400 is not a multiple of the 128-token block; M and N are not tile multiples."""
    line = [ln for ln in output.splitlines() if "tail" in ln]
    assert line and "int32 exact: OK" in line[0]


def test_integer_dw_runs_near_the_forward_rate(output):
    m = re.search(r"throughput \(median of 5\): ([0-9.]+) T-MAC/s", output)
    assert m, output
    rate = float(m.group(1))
    # measured 3.42 vs 4.13 forward: the transposed staging costs ~17%
    assert rate > 2.5, "the whole integer-dW premise rests on being near the forward rate"


def test_no_register_spill():
    info = compile_info(CU)
    assert "0 bytes spill stores" in info, info
