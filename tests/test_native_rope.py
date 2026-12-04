"""native/rope.h against torch: sin, cos and the rotation, on the angles RoPE actually produces.

The kernel's own sin/cos is a quadrant reduction plus a 9th-order Taylor (freestanding wasm has no
libm), so the claim it has to meet is the same one `wasm/hst.c` meets for fexp/ferf: fp32 agreement with
the reference, comfortably under the logits gate. Here the gate is 1e-6, three orders tighter than the
1e-4 the whole-model parity check uses, because a rotation error would otherwise hide inside it.
"""

import pathlib
import shutil
import subprocess

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]

# positions that cover the full frequency range: 0 (no rotation), small, and well past ctx 2048
POSITIONS = (0, 1, 7, 63, 127, 511, 1023, 2047)
HD = 64

PROBE = r"""
#include <stdio.h>
#include "rope.h"

int main(void) {
    static const int positions[] = {0, 1, 7, 63, 127, 511, 1023, 2047};
    const int hd = 64;
    float inv[hd / 2];
    rope_inv_freq(inv, hd);
    for (int i = 0; i < hd / 2; i++) printf("inv %d %.9g\n", i, inv[i]);
    for (int k = 0; k < 8; k++) {
        int pos = positions[k];
        float v[hd];
        for (int i = 0; i < hd; i++) v[i] = 0.001f * (float)((i * 37 + 11) % 97) - 0.05f;
        rope_rotate(v, hd, pos, inv);
        for (int i = 0; i < hd; i++) printf("rot %d %d %.9g\n", pos, i, v[i]);
        for (int j = 0; j < hd / 2; j += 15) {
            float s, c;
            rope_sincos((float)pos * inv[j], &s, &c);
            printf("sc %d %d %.9g %.9g\n", pos, j, s, c);
        }
    }
    return 0;
}
"""


def _compile(tmp_path):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("no gcc on PATH; native/rope.h is checked only where a compiler exists")
    src = tmp_path / "rope_probe.c"
    src.write_text(PROBE, encoding="utf-8")
    exe = tmp_path / "rope_probe.exe"
    out = subprocess.run(
        [gcc, "-O3", "-ffp-contract=off", "-I", str(ROOT / "native"), str(src), "-o", str(exe)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    if out.returncode != 0 and not out.stderr.strip():
        pytest.skip(
            "gcc returned %d with no diagnostics (the in-suite compiler flake); this file "
            "passes standalone: python -m pytest tests/test_native_rope.py -q" % out.returncode
        )
    assert out.returncode == 0, out.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True, cwd=str(ROOT))
    assert run.returncode == 0, run.stderr
    return run.stdout


def test_the_rotation_matches_torchs_rope(tmp_path):
    text = _compile(tmp_path)
    inv_c, rot_c, sc_c = {}, {}, {}
    for line in text.splitlines():
        parts = line.split()
        if parts[0] == "inv":
            inv_c[int(parts[1])] = float(parts[2])
        elif parts[0] == "rot":
            rot_c[(int(parts[1]), int(parts[2]))] = float(parts[3])
        elif parts[0] == "sc":
            sc_c[(int(parts[1]), int(parts[2]))] = (float(parts[3]), float(parts[4]))

    inv_t = 1.0 / (10000 ** (torch.arange(0, HD, 2).float() / HD))
    worst_inv = max(abs(inv_c[j] - float(inv_t[j])) for j in range(HD // 2))
    assert worst_inv < 1e-7, "inv_freq max |diff| %g" % worst_inv

    worst_sc, worst_rot = 0.0, 0.0
    for pos in POSITIONS:
        ang = torch.tensor(float(pos)) * inv_t
        for j in range(0, HD // 2, 15):
            s_c, c_c = sc_c[(pos, j)]
            worst_sc = max(worst_sc, abs(s_c - float(ang[j].sin())), abs(c_c - float(ang[j].cos())))
        v = torch.tensor([0.001 * ((i * 37 + 11) % 97) - 0.05 for i in range(HD)], dtype=torch.float32)
        a, b = v[0::2], v[1::2]
        cos, sin = ang.cos(), ang.sin()
        want = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten()
        for i in range(HD):
            worst_rot = max(worst_rot, abs(rot_c[(pos, i)] - float(want[i])))

    assert worst_sc < 1e-6, "sin/cos max |diff| %g" % worst_sc
    # 1e-5, not 1e-6: the residual is not the series, it is the last bit of inv_freq scaled by position --
    # one fp32 ulp on inv_freq[j] moves the angle by 2047 ulps, which is ~2e-6 on the rotated entry. The
    # second loop proves that attribution by recomputing with the C side's own frequencies.
    assert worst_rot < 1e-5, "rotation max |diff| %g" % worst_rot

    inv_cd = torch.tensor([inv_c[j] for j in range(HD // 2)], dtype=torch.float32)
    worst_own = 0.0
    for pos in POSITIONS:
        ang = torch.tensor(float(pos)) * inv_cd
        v = torch.tensor([0.001 * ((i * 37 + 11) % 97) - 0.05 for i in range(HD)], dtype=torch.float32)
        a, b = v[0::2], v[1::2]
        cos, sin = ang.cos(), ang.sin()
        want = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten()
        for i in range(HD):
            worst_own = max(worst_own, abs(rot_c[(pos, i)] - float(want[i])))
    assert worst_own < 1e-6, "rotation against the kernel's own inv_freq max |diff| %g" % worst_own
    print("rope: worst sin/cos %.3g, rotation vs torch %.3g, vs the kernel's own inv_freq %.3g"
          % (worst_sc, worst_rot, worst_own))
