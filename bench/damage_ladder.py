"""Does quantisation damage grow with training length? (P2.8, CPU only)

Scaling Laws for Precision (Kumar et al., 2024) says lower precision costs more loss the more tokens a
model has seen. Tested here inside our own format, without scoring: the same post-hoc embedding
quantiser is applied to every recorded checkpoint of the one 90k-step run and the relative forward MSE is
read off per bit width. The recorded nats per unit relative MSE is ~0.6 up to rel MSE 0.11 (MEASURED,
"quantisation damage has no smooth law in bit depth"), so a rising rel MSE is a rising cost.

Rows are also recorded with the row-scale statistics, because a weight distribution that simply grows or
sharpens would fake the trend.

    python -m bench.damage_ladder --bits 4 --steps 0,20000,45000,70000,90000
"""

from __future__ import annotations

import argparse
import glob
import re

import numpy as np
import torch

from bench.quant_damage import stats

CK_RE = re.compile(r"ck\.pt-(\d+)\.pt$")
NATS_PER_REL_MSE = 0.6  # measured, valid up to rel MSE 0.11


def load_emb(path):
    sd = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return sd["model"]["emb.weight"].to(torch.float64).numpy()


def ladder(paths, bits):
    rows = []
    for path in paths:
        w = load_emb(path)
        mse, rel, snr = stats(w, bits)
        rows.append(
            {
                "step": int(CK_RE.search(path.split("/")[-1].split("\\")[-1]).group(1)),
                "rel": rel,
                "snr": snr,
                "scale": float(np.abs(w).mean()),
                "zero": float((np.abs(w) < 1e-8).mean()),
            }
        )
    return rows


def report(rows):
    print("| step | rel MSE | SNR dB | pred nats | mean|w| | exact zeros |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            "| %d | %.3e | %.1f | %+.4f | %.4f | %.4f |"
            % (r["step"], r["rel"], r["snr"], NATS_PER_REL_MSE * r["rel"], r["scale"], r["zero"])
        )
    if len(rows) < 3:
        print("VERDICT NO RESULT: need at least 3 checkpoints")
        return 1
    s = np.array([r["step"] for r in rows], dtype=float)
    y = np.array([r["rel"] for r in rows])
    slope = float(np.polyfit(np.log1p(s), np.log(y), 1)[0])
    con = float(np.polyfit(s, y, 1)[0])
    print("log-log slope of rel MSE vs steps: %+.3f (0 = no trend)" % slope)
    print("linear slope: %+.3e per step" % con)
    monotone = bool(np.all(np.diff(y) >= 0))
    late = y[len(y) // 3 :]
    dnats = NATS_PER_REL_MSE * float(late[-1] - late[0])
    grow = 100 * (late[-1] / late[0] - 1)
    print("late window (last %d ckpts): rel MSE %+.2f%% = %+.4f pred nats" % (len(late), grow, dnats))
    # a trend smaller than the 0.0107 seed sd is not a measurement, so it cannot pass
    ok = monotone and dnats > 0.0107
    print(
        "VERDICT %s: %s"
        % (
            "PASS" if ok else "FAIL",
            "damage grows with tokens seen (Kumar 2024 transfers)" if ok
            else "no growth above the 0.0107-nat seed noise floor in this format",
        )
    )
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--steps", default="")
    ap.add_argument("--glob", default="ck.pt-*.pt")
    a = ap.parse_args(argv)
    paths = sorted(glob.glob(a.glob), key=lambda p: int(CK_RE.search(p).group(1)))
    if a.steps:
        want = {int(x) for x in a.steps.split(",")}
        paths = [p for p in paths if int(CK_RE.search(p).group(1)) in want]
    if not paths:
        print("VERDICT NO RESULT: no checkpoints matched %r" % a.glob)
        return 2
    print("embedding damage at %d bits over %d checkpoints" % (a.bits, len(paths)))
    return report(ladder(paths, a.bits))


if __name__ == "__main__":
    raise SystemExit(main())
