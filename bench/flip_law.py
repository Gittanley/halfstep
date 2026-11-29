"""bench/flip_law.py -- a synthetic ternary-training sandbox: which boundary controller is actually best?

The master weights follow the STE dynamics our trainer uses. For a weight with target code t in {-1, 0, +1},
the gradient with respect to the MASTER weight is (q - t), where q = clip(round(w)) is the shipped code (gamma
folded into the units), plus gradient noise:

    g = (q - t) + sigma * n,      w <- w - lr * K(r) * g,      r = |w|

This is the whole mechanism behind the recorded levers, with nothing else in it. So the controllers can be
compared for free, at equal steps and equal seeds, on the quantities that matter:

  wrong   -- fraction of codes that end on the wrong side (the loss proxy)
  flips   -- code changes per weight over the run (the work done)
  chatter -- share of flips that reverse within `rev` steps (the weight crossed and came straight back)

Controllers (`K` is the multiplier applied to the update):
  none      K = 1
  pinned    K = 1 + a exp(-((r-t0)/s)^2)                            the SHIPPED --step-mask shape (amplifier only)
  supp_only K = 1 - a (1 - exp(-((r-t0)/s)^2))                      the mirror shape: damps, never amplifies
  full      K = 1 + a (2 exp(-((r-t0)/s)^2) - 1)                    k in [1-a, 1+a]: both halves at once
  reach     K = 1 + amp inside a band of width R, amp solved from R (MATH 1.44)
  budget    band width = the churn budget's QUANTILE of |r-t0|, clamped by lr*(1+a_max)  (this file's proposal)
  hyst      budget + a Schmitt trigger: amplify only a motion that continues the last absorbed one

    python -m bench.flip_law                  # table + VERDICT
    python -m bench.flip_law --quick          # fewer weights, one seed
"""

import argparse
import math

import numpy as np

A_MAX = 0.98
S_BAND = 0.05
T0 = 0.5
REV = 5


def schedule(step, total, lr0=0.005, min_frac=0.1, warmup=50):
    """A cosine like the trainer's, scaled so 3000 synthetic steps converge from a noisy start."""
    if step < warmup:
        return lr0 * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return lr0 * (min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * p)))


def codes(w, t0=T0):
    return np.clip(np.floor(np.abs(w) + (1.0 - t0)), 0, 1) * np.sign(w)


def _band(r, s):
    return np.exp(-(((r - T0) / s) ** 2))


def _amp(reach, lr):
    """The amplitude that makes the step's reach equal `reach` (MATH 1.44), clipped at the cap."""
    return float(min(max(reach / max(1e-12, lr) - 1.0, 0.0), A_MAX))


def _quantile_reach(dist, c):
    """The band width that puts at least a fraction `c` of the weights within reach of the threshold."""
    return 0.0 if c <= 0.0 else float(np.quantile(dist, min(1.0, c)))


def run(  # noqa: PLR0912, PLR0915  (a controller switchboard: the branches ARE the experiment)
    ctrl,
    steps=3000,
    n=20000,
    seed=0,
    sigma=0.15,
    conflict=0.1,
    budget=0.03,
    reach=0.035,
    a=0.9315,
    s=S_BAND,
    opt="adam",
    pulse=0,
    side="grad",
):
    rng = np.random.default_rng(seed)
    target = rng.choice(np.array([-1.0, 0.0, 1.0]), size=n, p=[0.33, 0.34, 0.33])
    w = target + 0.35 * rng.standard_normal(n)  # start off-code, like a fresh init
    q_prev = codes(w)
    dir_mem = np.zeros(n)
    flips = np.zeros(n)
    chat = 0
    last_flip = np.full(n, -(10**6))
    m = np.zeros(n)
    v = np.zeros(n)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(steps):
        lr = schedule(step, steps)
        q = codes(w)
        # a network's gradient is a compromise: each step, `conflict` of the weights are pulled by the
        # opposite constraint, which is what leaves an irreducible error floor (the real stack stops at 4.3
        # nats, it never reaches its own codes)
        eff = np.where(rng.random(n) < conflict, -target, target)
        g = (q - eff) + sigma * rng.standard_normal(n)
        r = np.abs(w)
        near = np.abs(r - T0)
        # the shipped shape is a SCALE on the backward pass: 1+a at the threshold, 1-a far from it
        ones_k = np.ones(n)
        if ctrl in ("pinned", "pulse", "reach", "grad_only", "amp_only", "supp_only", "full"):
            amp = a
            if ctrl == "pulse":
                amp = a if pulse <= 0 or (step // pulse) % 2 == 0 else 0.0
            if ctrl == "reach":
                amp = _amp(reach, lr)
            band = _band(r, s)
            # `pinned` is the SHIPPED trainer shape, k = 1 + a*band, i.e. amplifier-only (k never drops below
            # 1, trainer/loop.py::StepMask). `full` is the mirror-image pair k = 1 + a(2*band-1) that the
            # literature description suggests but the code does not use, and the two halves are priced alone:
            # amp_only (K in [1, 1+a]) and supp_only (K in [1-a, 1]).
            if ctrl in {"pinned", "amp_only"}:
                k = 1.0 + amp * band  # the shipped shape
            elif ctrl == "supp_only":
                k = 1.0 - amp * (1.0 - band)
            else:  # "full": the 1+a / 1-a pair, which no arm has ever run
                k = 1.0 + amp * (2.0 * band - 1.0)
        elif ctrl == "none":
            k = np.ones(n)
        elif ctrl in ("budget", "hyst", "grad_only"):
            r_band = min(_quantile_reach(near, budget), lr * (1.0 + A_MAX))
            amp = _amp(r_band, lr)
            inband = near < r_band
            if ctrl == "budget":
                k = np.where(inband, 1.0 + amp, 1.0)
            else:
                move = -amp * g  # sign of the amplified part; lr*g is the plain part
                agree = (np.sign(move) == np.sign(dir_mem)) | (dir_mem == 0.0)
                k = np.where(inband & agree, 1.0 + amp, 1.0)
                dir_mem = np.where(np.sign(g) != 0.0, np.sign(move), dir_mem)
        else:
            raise ValueError("unknown controller %r" % (ctrl,))
        # "step" = the mask applied AFTER the optimizer's normalisation (law 1.43's other side)
        step_k = ones_k
        if side == "step" or ctrl == "grad_only":  # law 1.43: the mask belongs on one side of the optimiser
            k, step_k = ones_k, k
        ge = k * g
        if opt == "adam":
            m = b1 * m + (1.0 - b1) * ge
            v = b2 * v + (1.0 - b2) * ge * ge
            mh = m / (1.0 - b1 ** (step + 1))
            vh = v / (1.0 - b2 ** (step + 1))
            w = w - lr * step_k * mh / (np.sqrt(vh) + eps)
        else:
            w = w - lr * step_k * ge
        q_new = codes(w)
        changed = q_new != q_prev
        if changed.any():
            idx = np.flatnonzero(changed)
            chat += int(((step - last_flip[idx]) <= REV).sum())
            last_flip[idx] = step
            flips[idx] += 1.0
        q_prev = q_new
    q_end = codes(w)
    wrong = float(np.mean(np.abs(q_end - target) > T0))  # codes on the wrong side
    loss = float(np.mean((q_end - target) ** 2) / 4.0)  # the STE objective, continuous in the code
    total = float(flips.mean())
    return {"wrong": wrong, "loss": loss, "flips": total, "chatter": chat / max(1.0, flips.sum())}


def report(quick=False, opt="adam", side="grad"):
    seeds = [0] if quick else [0, 1, 2]
    ctrls = ["none", "pinned", "supp_only", "full", "reach", "budget", "hyst"]
    n = 6000 if quick else 20000
    rows = {}
    for c in ctrls:
        out = [run(c, n=n, seed=sd, opt=opt, side=side) for sd in seeds]
        rows[c] = {k: float(np.mean([o[k] for o in out])) for k in ("wrong", "loss", "flips", "chatter")}
    print("")
    print("opt=%s side=%s" % (opt, side))
    print("| controller | STE loss | wrong codes | flips/weight | chatter share |")
    print("|---|---:|---:|---:|---:|")
    for c in ctrls:
        d = rows[c]
        print("| %s | %.5f | %.4f | %.2f | %.3f |" % (c, d["loss"], d["wrong"], d["flips"], d["chatter"]))
    best = min(ctrls, key=lambda c: rows[c]["wrong"])
    print(
        "\nbest on wrong codes: %s (%.4f vs %.4f unmasked, %+.4f)"
        % (best, rows[best]["wrong"], rows["none"]["wrong"], rows[best]["wrong"] - rows["none"]["wrong"])
    )
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--opt", choices=("adam", "sgd"), default="adam")
    ap.add_argument("--side", choices=("grad", "step"), default="grad")
    args = ap.parse_args(argv)
    for opt, side in ((args.opt, args.side),):
        report(args.quick, opt, side)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
