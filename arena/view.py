"""pygame front end: watch the evolved bots, or play against them (1v1, 2v2, 2v1, 1v2).

The renderer is a view over the same `Arena` the evolution used, so nothing here can drift from the physics
the bots were selected under. A human is just another policy: the loop asks each bot for actions from the
observation and asks the keyboard for the human's row.

Controls: W A S D move (world axes), mouse aims, left mouse button or space fires, R restarts the round,
F1 cycles the opponent, Esc quits.

    python -m arena.view --champ _tmp/arena/champion1.npz --mode play1v1
    python -m arena.view --champ _tmp/arena/champion1.npz --mode spectate
    python -m arena.view --champ _tmp/arena/champion1.npz --headless 600   # no window, print the score
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from arena import geom
from arena.env import (
    DT,
    FOV_HALF,
    HEIGHT,
    HP,
    MAG,
    N_RAYS,
    RADIUS,
    ROUND_S,
    SIGHT,
    WIDTH,
    Arena,
)
from arena.nets import Genome, Pack
from arena.scripted import STEP_ANGLE, Camper, Chaser, Random, Wander

MODES = {
    # mode: (teams, agent order: "human" or a bot slot); teams index is the agent index
    "spectate": (None, ["bot", "bot"]),
    "play1v1": ([0, 1], ["human", "bot"]),
    "play2v2": ([0, 0, 1, 1], ["human", "bot", "bot", "bot"]),  # you + ally vs two bots
    "play2v1": ([0, 1, 1], ["human", "bot", "bot"]),  # the human is alone against two bots
    "play1v2": ([0, 1, 1], ["human", "bot", "bot"]),  # alias: same arena, seen from the lone side
}

TEAM_COLOURS = ((90, 170, 255), (255, 120, 110))


def opponents() -> list[tuple[str, object]]:
    return [
        ("champion", None),  # filled in by the caller
        ("chaser", Chaser()),
        ("camper", Camper()),
        ("wander", Wander(np.random.default_rng(5))),
        ("random", Random(np.random.default_rng(6))),
    ]


@dataclass
class Human:
    """A policy driven by the keyboard: world-frame movement, a turn toward the mouse, and a trigger.

    The turn is rate limited exactly like a bot's, so a human cannot out-turn the physics.
    """

    move: tuple[float, float] = (0.0, 0.0)
    aim_at: tuple[float, float] | None = None
    fire: bool = False

    def act(self, obs_row: np.ndarray, world_xy: tuple[float, float]) -> np.ndarray:
        px, py = world_xy
        out = np.zeros(4, np.float32)
        out[0], out[1] = self.move
        if self.aim_at is not None:
            want = math.atan2(self.aim_at[1] - py, self.aim_at[0] - px)
            have = math.atan2(obs_row[26], obs_row[27])
            diff = (want - have + math.pi) % (2 * math.pi) - math.pi
            out[2] = np.clip(diff / STEP_ANGLE, -1.0, 1.0)
        out[3] = 1.0 if self.fire else 0.0
        return out


def visible_from(arena: Arena, row: int, fov: float | None = FOV_HALF) -> np.ndarray:
    """Bodies the player can see: inside the view cone and with a clear line of sight.

    The same two tests the bot's observation uses (arena/env.py::observe): 50 deg either side of the aim,
    and no wall in between. The window used to draw every body on the map, which was an X-ray no bot had.
    `fov=None` shows the whole map (spectating).
    """
    dx = arena.px - arena.px[row]
    dy = arena.py - arena.py[row]
    d = np.maximum(np.hypot(dx, dy), 1e-6)
    los = geom.ray_boxes(
        np.full(arena.n, arena.px[row]), np.full(arena.n, arena.py[row]), np.arctan2(dy, dx), arena.habitat.boxes, d
    )
    seen = (los >= d - 1e-3) & arena.alive & (d <= SIGHT)
    if fov is None:
        return seen
    rel = (np.arctan2(dy, dx) - arena.aim[row] + math.pi) % (2 * math.pi) - math.pi
    return seen & (np.abs(rel) < fov)


def _draw(screen, pygame, arena: Arena, font, human_row: int | None, names: list[str]):
    scale = screen.get_width() / WIDTH
    screen.fill((18, 18, 22))
    for x0, y0, x1, y1 in arena.habitat.boxes:
        pygame.draw.rect(
            screen,
            (60, 62, 70),
            pygame.Rect(int(x0 * scale), int(y0 * scale), int((x1 - x0) * scale), int((y1 - y0) * scale)),
        )
    r = arena._zone_radius()
    pygame.draw.circle(screen, (70, 60, 40), (int(WIDTH / 2 * scale), int(HEIGHT / 2 * scale)), int(r * scale), 2)
    vis = visible_from(arena, human_row) if human_row is not None else arena.alive.copy()
    if human_row is not None:  # the view cone itself, so the player can see where seeing stops
        for side in (-1.0, 1.0):
            edge = float(arena.aim[human_row]) + side * FOV_HALF
            pygame.draw.line(
                screen,
                (36, 40, 46),
                (int(arena.px[human_row] * scale), int(arena.py[human_row] * scale)),
                (
                    int((arena.px[human_row] + math.cos(edge) * SIGHT) * scale),
                    int((arena.py[human_row] + math.sin(edge) * SIGHT) * scale),
                ),
                1,
            )
    for i in range(arena.n):
        if not arena.alive[i]:
            continue
        if not vis[i]:
            continue
        col = TEAM_COLOURS[int(arena.team[i])]
        if i == human_row:
            col = (255, 255, 255)
        x, y = int(arena.px[i] * scale), int(arena.py[i] * scale)
        pygame.draw.circle(screen, col, (x, y), int(RADIUS * scale))
        tip = (int(x + math.cos(float(arena.aim[i])) * 22), int(y + math.sin(float(arena.aim[i])) * 22))
        pygame.draw.line(screen, col, (x, y), tip, 3)
        hp = arena.hp[i] / HP
        pygame.draw.rect(screen, (40, 40, 40), pygame.Rect(x - 20, y - 26, 40, 5))
        pygame.draw.rect(screen, (200, 80, 80), pygame.Rect(x - 20, y - 26, int(40 * hp), 5))
        en = min(1.0, arena.energy[i] / 200.0)
        pygame.draw.rect(screen, (40, 40, 40), pygame.Rect(x - 20, y - 20, 40, 4))
        pygame.draw.rect(screen, (90, 200, 130), pygame.Rect(x - 20, y - 20, int(40 * en), 4))
        tag = names[i] if i < len(names) else f"a{i}"
        screen.blit(font.render(f"{tag} {arena.ammo[i]}", True, col), (x - 20, y + 14))
    if human_row is not None and arena.seen_t[human_row] >= 0 and not vis[human_row]:
        # last known position of the enemy the player's own memory holds: no wall can be seen through
        gx = arena.px[human_row] + math.cos(float(arena.seen[human_row, 0])) * float(arena.seen[human_row, 2])
        gy = arena.py[human_row] + math.sin(float(arena.seen[human_row, 0])) * float(arena.seen[human_row, 2])
        pygame.draw.circle(screen, (90, 90, 100), (int(gx * scale), int(gy * scale)), 6, 2)
    left = max(0.0, ROUND_S - arena.t * DT)
    screen.blit(font.render(f"{left:4.1f}s  {arena.t} ticks", True, (200, 200, 200)), (10, 8))
    for i in range(arena.n):
        txt = f"a{i} {names[i] if i < len(names) else ''} e={arena.energy[i]:6.1f} hp={arena.hp[i]:5.1f}"
        screen.blit(font.render(txt, True, TEAM_COLOURS[int(arena.team[i])]), (10, 30 + 18 * i))


def run_headless(champ: Genome, mode: str, ticks: int, opp_name: str, seed: int = 0) -> dict:
    """No display: the same loop the window runs, so a headless number means something. Prints who won."""
    arena, human_row, policies, _names = _setup(champ, mode, opp_name, seed)
    # headless has no keyboard: the human seat is played by the champion too, so the number means something
    policies = [champ if isinstance(p, Human) else p for p in policies]
    if human_row is not None:
        del human_row
    for _ in range(ticks):
        if arena.decided():
            break
        arena.step(_step_actions(arena, arena.observe(), policies))
    e = arena.energy.copy()
    e[~arena.alive] = 0.0
    out = {"ticks": arena.t, "energy": e.round(1).tolist(), "team": arena.team.tolist(), "opp": opp_name}
    per_team = [float(e[arena.team == t].sum()) for t in (0, 1)]
    out["team_energy"] = [round(v, 1) for v in per_team]
    out["winner"] = int(np.argmax(per_team)) if per_team[0] != per_team[1] else -1
    return out


def _step_actions(arena: Arena, obs: np.ndarray, policies: list[object]) -> np.ndarray:
    """One tick of actions for every agent: genomes ride in one Pack, scripted bots are called per row (a
    viewer has one of each, so the extra call does not matter), the human reads the keyboard."""
    acts = np.zeros((arena.n, 4), np.float32)
    rows = [i for i, p in enumerate(policies) if isinstance(p, Genome)]
    if rows:
        acts[rows] = Pack([policies[i] for i in rows])(obs[rows])
    for i, pol in enumerate(policies):
        if isinstance(pol, Genome):
            continue
        if isinstance(pol, Human):
            acts[i] = pol.act(obs[i], (arena.px[i], arena.py[i]))
        else:
            acts[i] = np.asarray(pol(obs[i : i + 1]), np.float32).reshape(4)
    return acts


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 -- one event loop plus its parser
    ap = argparse.ArgumentParser(description="watch or play the evolved arena")
    ap.add_argument("--champ", default="_tmp/arena/champion1.npz")
    ap.add_argument("--mode", default="spectate", choices=sorted(MODES))
    ap.add_argument("--opp", default="champion", choices=[n for n, _ in opponents()])
    ap.add_argument("--seed", type=int, default=-1, help="map seed; -1 draws a new map each start and each R")
    ap.add_argument("--headless", type=int, default=0, help="run this many ticks with no window")
    ap.add_argument("--frames", type=int, default=0, help="draw this many frames then exit (0 = until Esc)")
    args = ap.parse_args(argv)

    from arena.evolve import load_champion  # noqa: PLC0415

    champ = load_champion(Path(args.champ))
    if args.headless:
        seed = int(np.random.default_rng().integers(1 << 30)) if args.seed < 0 else args.seed
        print(run_headless(champ, args.mode, args.headless, args.opp, seed))
        return 0

    import pygame  # noqa: PLC0415  -- imported here so --headless needs no display library

    seed = int(np.random.default_rng().integers(1 << 30)) if args.seed < 0 else args.seed
    arena, human_row, bot_policy, names = _setup(champ, args.mode, args.opp, seed)
    pygame.init()
    size = 940
    screen = pygame.display.set_mode((size, size))
    pygame.display.set_caption("halfstep arena")
    font = pygame.font.SysFont("consolas", 14)
    human = bot_policy[human_row] if human_row is not None else Human()  # the instance the arena steps
    clock = pygame.time.Clock()
    acc = 0.0
    frames = 0
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                arena.reset()
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_F1:
                keys = [n for n, _ in opponents()]
                args.opp = keys[(keys.index(args.opp) + 1) % len(keys)]
                seed = int(np.random.default_rng().integers(1 << 30)) if args.seed < 0 else args.seed
                arena, human_row, bot_policy, names = _setup(champ, args.mode, args.opp, seed)
                human = bot_policy[human_row] if human_row is not None else Human()
        keys = pygame.key.get_pressed()
        if human_row is not None:
            human.move = (
                float(keys[pygame.K_d]) - float(keys[pygame.K_a]),
                float(keys[pygame.K_s]) - float(keys[pygame.K_w]),
            )
            mx, my = pygame.mouse.get_pos()
            human.aim_at = (mx * WIDTH / size, my * HEIGHT / size)
            human.fire = pygame.mouse.get_pressed()[0] or keys[pygame.K_SPACE]

        acc += clock.tick(60) / 1000.0
        while acc >= DT:
            acc -= DT
            obs = arena.observe()
            arena.step(_step_actions(arena, obs, bot_policy))
            if arena.decided():
                arena.reset()
        _draw(screen, pygame, arena, font, human_row, names)
        pygame.display.flip()
        frames += 1
        if args.frames and frames >= args.frames:
            running = False
    pygame.quit()
    assert SIGHT > 0 and FOV_HALF > 0 and N_RAYS == 16 and MAG > 0
    return 0


def _setup(champ: Genome, mode: str, opp_name: str, seed: int):
    """Build the arena for a mode: one policies list per agent, plus the row the human drives (if any)."""
    teams, order = MODES[mode]
    arena = Arena(geom.Habitat.sample(np.random.default_rng(seed)), n_agents=len(order), seed=seed, teams=teams)
    human_row = next((i for i, kind in enumerate(order) if kind == "human"), None)
    opponent = dict(opponents()).get(opp_name) or champ
    policies: list[object] = []
    names: list[str] = []
    for i, kind in enumerate(order):
        if kind == "human":
            policies.append(Human())
            names.append("you")
        else:
            policies.append(opponent if opp_name != "champion" else champ)
            names.append(opp_name if opp_name != "champion" else "bot")
        del i
    # `Arena.run` is what normally paints the policies; the viewer drives observe/step itself, so without
    # this the bots fought at (1, 1) while the genome held its real colour. A human row keeps the loud default.
    for row, pol in enumerate(policies):
        paint = getattr(pol, "camo", None)
        if paint is not None:
            arena.camo[row] = paint
    return arena, human_row, policies, names


if __name__ == "__main__":
    raise SystemExit(main())
