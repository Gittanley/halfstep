"""Bootstrap a genome from a hand-written teacher, because the search cannot find aim from zero.

Measured on champion24: median aim error at the instant it fired is 37 deg, only 3-7% of shots inside 5
deg at 575 px (a body there subtends ~1.2 deg), and holding its own trigger costs it 27 energy. Evolution
keeps a policy that is strictly worse than not firing, so the missing behaviour is injected here: a
teacher that turns onto the bearing and lets the shot off only when the target is inside the body's own
angular width is recorded as (obs, action), the same 128-64-64-4 architecture is fitted to it with plain
gradient descent, and the body is then quantised to the ternary codes the arena already mutates.

The teacher is a LABEL source, not a fitness term: nothing in the arena's economy rewards agreeing with it.
Evolution starts from the fitted genome and is free to leave it.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from arena import env, scripted
from arena.evolve import load_champion
from arena.geom import Habitat
from arena.nets import HID, IN, OUT, SKIP, Genome

BODY = 1.2  # a shot is aimed at a body 2*RADIUS wide; the teacher fires inside this many body widths
TURN_FULL = 0.35  # bearing error (rad) at which the teacher commands a full turn
CENTRE = 0.5  # arena centre in the normalised position slots
NEAR = 0.12  # normalised distance at which the teacher stops walking to the centre
SWEEP_TURN = 0.6  # turn command while nothing is known: search instead of staring at one wall


class Teacher:
    """Marksman on the observation, not on the world: it sees only what a genome can see.

    First version walked to the centre and stopped, so it met nobody, never saw a target and taught the fit
    a fire class of 0.002: the fitted net then never fired at all. A teacher that does not close the distance
    cannot label aim.
    """

    camo = np.array([0.55, 0.35], np.float32)  # the floor look, so the teacher is a fair body to record

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs, np.float32).reshape(-1, IN)
        out = np.zeros((o.shape[0], 4), np.float32)
        bearing = np.arctan2(o[:, 0], o[:, 1])  # sin, cos -> body-frame bearing (memory rows included)
        seen = o[:, 3] > 0.5
        rng_n = o[:, 2]  # normalised range, filled for the remembered target too
        known = seen | (rng_n > 1e-6)
        # a body that never sweeps never sees anything: with a 100 deg field of view and nothing known, the
        # teacher spun at 0 while the opponent walked past, so 8 games produced ZERO visible ticks
        out[:, 2] = np.where(known, np.clip(bearing / TURN_FULL, -1.0, 1.0), SWEEP_TURN)
        # the aim line in the world, so a body that only has a bearing can still walk at the target
        aim = np.arctan2(o[:, 26], o[:, 27])
        world = aim + bearing
        # no target known: walk at the centre so the two bodies are forced to meet
        cx, cy = CENTRE - o[:, 34], CENTRE - o[:, 35]
        cr = np.maximum(np.hypot(cx, cy), 1e-6)
        wx = np.where(known, np.cos(world), cx / cr)
        wy = np.where(known, np.sin(world), cy / cr)
        # hold at a fighting distance instead of walking into the other body
        push = np.where(known, np.clip((rng_n - 0.12) / 0.12, 0.0, 1.0), 1.0)
        out[:, 0] = wx * push
        out[:, 1] = wy * push
        # fire only when the target sits inside the body's angular width, and never through a wall: the
        # visible flag is the environment's own line-of-sight and concealment test
        range_px = np.maximum(o[:, 2] * 700.0, 1.0)
        width = np.arctan2(BODY * env.RADIUS, range_px)
        out[:, 3] = seen & (np.abs(bearing) < np.maximum(width, 0.02))
        return out


def collect(games: int = 24, ticks: int = 360, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Observations and teacher actions from games the teacher plays as both sides and as one side."""
    teacher = Teacher()
    obs_rows: list[np.ndarray] = []
    act_rows: list[np.ndarray] = []
    bots = [
        scripted.Random(np.random.default_rng(seed + 1)),
        scripted.Wander(np.random.default_rng(seed + 2)),
        scripted.Camper(),
        scripted.Chaser(),
        teacher,
    ]
    for g in range(games):
        hab = Habitat.sample(np.random.default_rng(900 + g))
        opp = bots[g % len(bots)]
        a = env.Arena(hab, n_agents=2, seed=seed * 31 + g)
        a.camo = np.tile(np.array([0.55, 0.35], np.float32), (2, 1))
        while a.t < ticks and not a.decided():
            obs = a.observe()
            obs_rows.append(obs[:1])
            act_rows.append(teacher(obs[:1]))
            a.step(np.stack([teacher(obs[:1])[0], opp(obs[1:])[0]]))
    return np.concatenate(obs_rows), np.concatenate(act_rows)


def fit(x: np.ndarray, y: np.ndarray, steps: int = 1500, seed: int = 0):
    """Float32 copy of the genome's arch: ReLU body, straight line from the bearing to the head."""
    import torch  # noqa: PLC0415 -- arena stays numpy-only unless a bootstrap asks for a gradient

    torch.manual_seed(seed)
    dev = "cpu"
    xt, yt = torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)
    w1 = torch.nn.Parameter(torch.empty(HID, IN).normal_(0, math.sqrt(2.0 / IN)))
    b1 = torch.nn.Parameter(torch.zeros(HID))
    w2 = torch.nn.Parameter(torch.empty(HID, HID).normal_(0, math.sqrt(2.0 / HID)))
    b2 = torch.nn.Parameter(torch.zeros(HID))
    w3 = torch.nn.Parameter(torch.zeros(OUT, HID).normal_(0, 0.05))
    ws = torch.nn.Parameter(torch.zeros(OUT, SKIP))
    b3 = torch.nn.Parameter(torch.zeros(OUT))
    params = [w1, b1, w2, b2, w3, ws, b3]
    opt = torch.optim.Adam(params, lr=3e-3)
    n = xt.shape[0]
    for step in range(steps):
        idx = torch.randint(0, n, (512,))
        o = xt[idx]
        h1 = torch.relu(o @ w1.T + b1)
        h2 = torch.relu(h1 @ w2.T + b2)
        head = h2 @ w3.T + o[:, :SKIP] @ ws.T + b3
        loss = torch.nn.functional.mse_loss(head[:, :3], yt[idx][:, :3])
        loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(head[:, 3], yt[idx][:, 3])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0:
            print(f"step {step:5d} loss {float(loss):.4f}", flush=True)
    with torch.no_grad():
        return {
            k: v.detach().numpy().astype(np.float32)
            for k, v in zip(("w1", "b1", "w2", "b2", "w3", "ws", "b3"), params, strict=True)
        }


# the trigger window in the head: fire only where the target sits within ~5.7 deg of the aim line
FIRE_COS = 0.995
FIRE_RANGE = 0.80  # share of SIGHT; a shot past this is a lottery even when aligned
TRIGGER_GAIN = 1000.0  # per unit cos: the exact trigger must outvote the learned h2 w3 row, so w3[3] is zeroed


def quantise(w: dict[str, np.ndarray], camo=(0.55, 0.35), exact_head: bool = False) -> Genome:
    """Per-output-row ternary codes and one scale per row, exactly the object the arena mutates."""
    g = Genome()
    for name, scale in (("w1", "g1"), ("w2", "g2")):
        m = w[name]
        s = np.maximum(np.abs(m).mean(axis=1), 1e-6).astype(np.float32)
        getattr(g, scale)[:] = s
        setattr(g, name, np.clip(np.rint(m / s[:, None]), -1, 1).astype(np.int8))
    g.b1, g.b2 = w["b1"].copy(), w["b2"].copy()
    g.w3, g.ws, g.b3 = w["w3"].copy(), w["ws"].copy(), w["b3"].copy()
    if exact_head:
        apply_exact_head(g)
    g.camo = np.array(camo, np.float32)
    g.tag = "imit"
    return g


def apply_exact_head(g: Genome) -> Genome:
    """Put the bearing-to-turn and fire-window laws in the fp32 skip row, where a linear map can hold them."""
    # The ternary body cannot hold a continuous bearing-to-turn map or a narrow fire window: after
    # quantisation the fitted turn survived at sign agreement 0.29 and the trigger fired 19 times a match
    # where the teacher fires ~0.2 times. The head is fp32 and reads the bearing directly, so both exact
    # laws go there: turn = clip(sin(bearing)/TURN_FULL), and roughly
    #   score = visible + gain*(cos(bearing) - FIRE_COS) + range slack
    # which is positive only inside the window. `cos` is obs slot 1, so this is a linear readout.
    g.w3[2] = 0.0
    g.b3[2] = 0.0
    g.ws[2] = (1.0 / TURN_FULL, 0.0, 0.0, 0.0)
    g.w3[3] = 0.0
    # The angle term and the range slack need separate scales. Sharing one gain gave a close-range shot
    # 160 points of slack against a 39 point cost for a 37 deg error, so the "narrow" window fired almost
    # every tick and hit nothing. 1000 per unit cos against a 4 point slack puts it within ~6 deg.
    g.ws[3] = (0.0, TRIGGER_GAIN, -4.0, 1.0)
    g.b3[3] = -TRIGGER_GAIN * FIRE_COS + 4.0 * FIRE_RANGE
    return g


def save_genome(g: Genome, path: Path, gen: int = 0, fitness: float = 0.0) -> None:
    """One blob for a bootstrapped genome, the same keys `evolve.load_champion` reads back."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        w1=g.w1,
        g1=g.g1,
        b1=g.b1,
        w2=g.w2,
        g2=g.g2,
        b2=g.b2,
        w3=g.w3,
        ws=g.ws,  # the skip row carries the exact-head turn and trigger laws; without it the body cannot aim
        b3=g.b3,
        camo=g.camo,
        gen=np.int32(gen),
        fitness=np.float32(fitness),
    )


def agreement(g: Genome, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """How far the recorded teacher survives quantisation: turn sign, trigger, and the shot angle."""
    o = g.act(x)
    # a zero teacher turn is "no bearing to turn onto"; counting it as an agreement class makes sign match
    # look like 0.001 when the fit is fine (a zero command only ever matches an exactly zero output)
    live = y[:, 2] != 0.0
    return {
        "turn_sign": float(np.mean(np.sign(o[live, 2]) == np.sign(y[live, 2]))) if live.any() else float("nan"),
        "fire_agree": float(np.mean((o[:, 3] > 0.5) == (y[:, 3] > 0.5))),
        # share of records that are a sighted, aligned target: the only rows a shot should ever come from
        "align_share": float(np.mean((y[:, 3] > 0.5) & (np.abs(np.arctan2(x[:, 0], x[:, 1])) < 0.08))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=24)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--out", type=Path, default=Path("_tmp/arena/champion_imit.npz"))
    ap.add_argument(
        "--exact-head",
        "--exact-turn",
        dest="exact_head",
        action="store_true",
        help="put the bearing-to-turn and fire-window laws in the fp32 head (fp32 where a ligature is needed)",
    )
    ap.add_argument("--eval-gates", action="store_true")
    args = ap.parse_args()
    x, y = collect(games=args.games)
    print(f"records {x.shape[0]} obs, fire share {float(np.mean(y[:, 3] > 0.5)):.3f}")
    w = fit(x, y, steps=args.steps)
    g = quantise(w, exact_head=args.exact_head)
    print("ternary agreement:", {k: round(v, 3) for k, v in agreement(g, x, y).items()})
    save_genome(g, args.out)
    print(f"saved {args.out}")
    if args.eval_gates:
        from arena import evolve  # noqa: PLC0415 -- only the gate check needs the evolution module

        run = evolve.Run(rules=evolve.Rules(), rng=np.random.default_rng(0))  # same maps as a real run
        run.fossils = []
        print("gates", evolve.gates(load_champion(args.out), run))


if __name__ == "__main__":
    main()
