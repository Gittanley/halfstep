"""Can a small ternary net recover the arena's own motion law?

The arena's dynamics are exact and free. This measures capacity instead of vibing it: the sim produces
`(state, action) -> next state`, a net is fit to that transition, and the error is quoted in world units
per tick -- a number anyone can check. The closed form IS the sim, so its residual is zero by construction
and the interesting rows are the naive predictor and the learned ones at equal packed bytes.

    python -m zoo.arena_law                # the table is kept local, not in the repo
    python -m zoo.arena_law --check        # asserts the truth and the baseline agree with one tick

Shortcut: no wall collisions in the target (open arena, one step from spawn, `push_out` still runs but the
maps are generated clear); upgrade by feeding the 16 cover-ray distances when wall bounces matter.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
from torch import nn

from arena import env as aenv
from arena import geom

FEATS = 9
TARGETS = 3  # dpx, dpy, daim -- the whole kinematic transition


def collect(resets: int = 8, steps: int = 20, n: int = 4096, seed: int = 0):
    """(X, Y, free) from the real sim: n agents in one open arena, random actions, tick by tick.
    `free` marks rows where no wall bounded the move, which is where the closed form is exact."""
    rng = np.random.default_rng(seed)
    xs, ys, free = [], [], []
    for r in range(resets):
        arena = aenv.Arena(geom.Habitat.open_arena(rng), n_agents=n, seed=seed + r)
        for _ in range(steps):
            a = rng.uniform(-1.0, 1.0, size=(n, 4)).astype(np.float32)
            a[:, 3] = -1.0  # never fire: shots change energy, not kinematics, and deaths zero velocity
            before = _state(arena)
            arena.step(a)
            after = _state(arena)
            keep = arena.alive & ~arena.done
            inside = (
                (after[0] > aenv.RADIUS + 1e-3)
                & (after[0] < aenv.WIDTH - aenv.RADIUS - 1e-3)
                & (after[1] > aenv.RADIUS + 1e-3)
                & (after[1] < aenv.HEIGHT - aenv.RADIUS - 1e-3)
            )
            xs.append(_feat(before, a)[keep])
            ys.append(_target(before, after)[keep])
            free.append(inside[keep])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(free)


def _state(arena):
    return [arena.px.copy(), arena.py.copy(), arena.vx.copy(), arena.vy.copy(), arena.aim.copy()]


def _feat(state, a):
    px, py, vx, vy, aim = state
    return np.stack(
        [
            px / aenv.WIDTH,
            py / aenv.HEIGHT,
            vx / aenv.MAX_SPEED,
            vy / aenv.MAX_SPEED,
            np.sin(aim),
            np.cos(aim),
            a[:, 0],
            a[:, 1],
            a[:, 2],
        ],
        axis=1,
    ).astype(np.float32)


def _target(before, after):
    dpx = after[0] - before[0]
    dpy = after[1] - before[1]
    daim = np.mod(after[4] - before[4] + np.pi, 2 * np.pi) - np.pi
    return np.stack([dpx, dpy, daim], axis=1).astype(np.float32)


def naive(x):
    """Constant velocity, no friction, no acceleration: what a reader would guess without the law."""
    return np.stack(
        [x[:, 2] * aenv.MAX_SPEED * aenv.DT, x[:, 3] * aenv.MAX_SPEED * aenv.DT, x[:, 8] * aenv.TURN_CAP * aenv.DT],
        axis=1,
    )


def closed_form(x):
    """The sim's own order of operations in numpy: accelerate, friction cap, then move."""
    vx, vy = x[:, 2] * aenv.MAX_SPEED, x[:, 3] * aenv.MAX_SPEED
    n = np.maximum(np.hypot(x[:, 6], x[:, 7]), 1e-6)
    ax = np.where(n > 1.0, x[:, 6] / n, x[:, 6]) * aenv.ACCEL
    ay = np.where(n > 1.0, x[:, 7] / n, x[:, 7]) * aenv.ACCEL
    v1x, v1y = vx + ax * aenv.DT, vy + ay * aenv.DT
    sp = np.hypot(v1x, v1y)
    sc = np.maximum(sp - aenv.FRICTION * aenv.DT, 0.0) / np.maximum(sp, 1e-6)
    sc *= np.minimum(1.0, aenv.MAX_SPEED / np.maximum(sp, 1e-6))
    return np.stack([v1x * sc * aenv.DT, v1y * sc * aenv.DT, x[:, 8] * aenv.TURN_CAP * aenv.DT], axis=1)


class Tern(nn.Module):
    """Per-row scale, weights quantised to {-1, 0, +1} with a straight-through gradient (the repo's scheme)."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_out, n_in) * (n_in**-0.5))

    def forward(self, x):
        s = self.w.abs().mean(1, keepdim=True).clamp_min(1e-6)
        wq = torch.clamp(torch.round(self.w / s), -1.0, 1.0) * s
        return x @ (self.w + (wq - self.w).detach()).T


def mlp(n_in: int, hidden: int, n_out: int, ternary: bool) -> nn.Sequential:
    lin = Tern if ternary else nn.Linear
    layers = [lin(n_in, hidden), nn.SiLU(), lin(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_out)]
    return nn.Sequential(*layers)


def packed_bytes(model: nn.Module) -> int:
    """2 bits per ternary weight plus one fp32 scale per row; fp32 layers count 4 bytes per weight."""
    total = 0
    for m in model.modules():
        if isinstance(m, Tern):
            total += m.w.numel() // 4 + m.w.shape[0] * 4
        elif isinstance(m, nn.Linear):
            total += m.weight.numel() * 4 + m.bias.numel() * 4
    return total


def fit(x, y, hidden: int, ternary: bool = True, steps: int = 3000, seed: int = 0):
    torch.manual_seed(seed)
    mx, sx = x.mean(0), np.maximum(x.std(0), 1e-6)
    my, sy = y.mean(0), np.maximum(y.std(0), 1e-6)
    xt = torch.tensor((x - mx) / sx, dtype=torch.float32)
    yt = torch.tensor((y - my) / sy, dtype=torch.float32)
    model = mlp(FEATS, hidden, TARGETS, ternary)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, xt.shape[0], (4096,))
        loss = nn.functional.mse_loss(model(xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, (mx, sx, my, sy)


def _predict(model, stats, x) -> np.ndarray:
    mx, sx, my, sy = stats
    with torch.no_grad():
        return model(torch.tensor((x - mx) / sx, dtype=torch.float32)).numpy() * sy + my


def report() -> int:
    x, y, free = collect()
    print(
        f"{x.shape[0]:,} transitions from the sim ({free.mean() * 100:.0f}% wall-free); "
        "targets dpx, dpy (world units) and daim (rad)"
    )
    rows = [
        ("closed form (exact)", closed_form(x), 0),
        ("naive constant velocity", naive(x), 0),
    ]
    for hidden in (8, 16, 32, 64, 128, 256):
        model, stats = fit(x, y, hidden, steps=6000)
        rows.append((f"ternary {hidden}", _predict(model, stats, x), packed_bytes(model)))
    model, stats = fit(x, y, 64, ternary=False, steps=6000)
    rows.append(("fp32 64 (reference)", _predict(model, stats, x), packed_bytes(model)))
    print(f"\n{'arm':26s} {'dpx (px/tick)':>14s} {'dpy':>10s} {'daim (rad)':>11s} {'packed':>9s} {'rel':>7s}")
    travel = np.hypot(y[free, 0], y[free, 1]).mean()
    for name, pred, size in rows:
        r = residual_static(pred[free], y[free])
        rel = 100 * np.hypot(pred[free, 0] - y[free, 0], pred[free, 1] - y[free, 1]).mean() / travel
        print(f"{name:26s} {r[0]:14.4f} {r[1]:10.4f} {r[2]:11.5f} {size / 1024:8.1f}K {rel:6.1f}%")
    print(
        f"(scored on the {free.sum():,} wall-free rows, where the closed form is exactly the target; "
        f"mean travel {travel:.2f} px/tick)"
    )
    return 0


def residual_static(pred, y) -> np.ndarray:
    return np.sqrt(((pred - y) ** 2).mean(0))


def check() -> int:
    x, y, free = collect(resets=1, steps=4, n=512, seed=7)
    assert x.shape == (y.shape[0], FEATS), x.shape
    assert np.abs(x[:, :2]).max() <= 1.0
    err = np.abs(closed_form(x)[free] - y[free])
    print(
        f"closed form vs sim on {err.shape[0]} wall-free rows: mean |dpx| {err[:, 0].mean():.2e} px, "
        f"|daim| {err[:, 2].mean():.2e} rad"
    )
    assert err[:, 0].mean() < 1e-3 and err[:, 2].mean() < 1e-6, "closed form must reproduce the sim"
    assert np.abs(naive(x)[free] - y[free])[:, 0].mean() > 0.1, "naive must be visibly wrong"
    print("VERDICT PASS")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--check" in argv:
        return check()
    return report()


if __name__ == "__main__":
    raise SystemExit(main())
