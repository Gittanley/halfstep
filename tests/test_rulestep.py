"""The fused rule kernel against the torch rule it implements (`trainer/rulestep.py` vs `trainer/steopt.py`).

Every GPU `--opt rule_*` arm runs on this kernel and nothing compared it with the torch arithmetic, so a
change to the epsilon placement or to the bias-correction denominators would have been invisible.
"""

import shutil
import subprocess

import pytest
import torch

from trainer import rulestep

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
CU = ROOT / "trainer" / "csrc" / "rule_step.cu"
DLL = rulestep.DLL_PATH

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernel is CUDA-only")


def _torch_rule(mode: str, g, mh, vh, c=0.1119, b=4.2017):
    """`trainer/steopt.py:145-154`, written out: adam is RULES["adam"], grad and aug the PySR forms."""
    if mode == "adam":
        return mh / (torch.sqrt(vh) + 1e-8)
    if mode == "grad":
        return (mh + c * g) / torch.sqrt(vh + (g / b) ** 2 + 1e-12)
    return (mh + c * g) / (torch.sqrt(vh) + 1e-8)


def _build():
    if DLL.exists():
        return
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available")
    r = subprocess.run(
        ["nvcc", "-O3", "-use_fast_math", "-std=c++17", "-shared", "-arch=native", "-o", str(DLL), str(CU)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("mode", ["adam", "grad", "aug"])
def test_the_kernel_implements_the_torch_rule(mode):
    _build()
    rulestep.lib.cache_clear()
    torch.manual_seed(0)
    n = 4096
    p0 = torch.randn(n, device="cuda", dtype=torch.float32)
    g0 = torch.randn(n, device="cuda", dtype=torch.float32)
    m0 = torch.randn(n, device="cuda", dtype=torch.float32) * 0.1
    v0 = torch.rand(n, device="cuda", dtype=torch.float32) * 0.1
    lr, wd, b1, b2, t = 1e-3, 0.1, 0.9, 0.95, 7
    bc1, bc2 = 1 - b1**t, 1 - b2**t

    p, g, m, v = p0.clone(), g0.clone(), m0.clone(), v0.clone()
    epoch = rulestep.WEIGHT_EPOCH[0]
    rulestep.step(p, g, m, v, rulestep.MODES[mode], b1, b2, bc1, bc2, lr, wd, 0.1119, 4.2017)
    torch.cuda.synchronize()
    assert rulestep.WEIGHT_EPOCH[0] == epoch + 1  # the kernel bypasses torch, so the repack counter must move

    tp, tm, tv = p0.clone(), m0.mul(b1).add(g0, alpha=1 - b1), v0.mul(b2).addcmul_(g0, g0, value=1 - b2)
    mh, vh = tm / bc1, tv / bc2
    if wd:
        tp.mul_(1 - lr * wd)
    tp.add_(_torch_rule(mode, g0, mh, vh).float(), alpha=-lr)

    # -use_fast_math rounds: the right twin measures 1.2e-07 to 2.4e-07, while pairing `grad` with `aug`
    # measures 1.5e-05, so atol 2e-06 is 8x the noise and still 7x below a wrong epsilon placement.
    assert torch.allclose(p, tp, rtol=1e-5, atol=2e-6), (p - tp).abs().max().item()
    assert torch.allclose(m, tm, rtol=1e-5, atol=1e-6)
    assert torch.allclose(v, tv, rtol=1e-5, atol=1e-6)


def test_every_torch_fused_mode_has_a_kernel_mode():
    from trainer.steopt import RULES

    # steopt falls back to torch for the rest, so a rule in MODES with no torch twin is the bug this guards
    assert set(rulestep.MODES) <= set(RULES), set(rulestep.MODES) - set(RULES)
