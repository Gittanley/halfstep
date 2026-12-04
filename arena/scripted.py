"""Scripted bots: the fixed yardsticks a learned bot must beat, and the warm-up opponents.

They read only the observation, exactly like a genome, so nothing about them is privileged. That is the
point: if a learned policy cannot beat "walk at the enemy and shoot", the evolution is not working and no
amount of training time will fix it.
"""

from __future__ import annotations

import numpy as np

from arena.env import DT, TURN_CAP

STEP_ANGLE = TURN_CAP * DT  # the most a body can turn in one tick; a policy divides its error by this


def _bearing(obs: np.ndarray) -> np.ndarray:
    return np.arctan2(obs[:, 0], obs[:, 1])  # observation stores (sin, cos) of the bearing


def _turn(bearing: np.ndarray) -> np.ndarray:
    return np.clip(bearing / STEP_ANGLE, -1.0, 1.0).astype(np.float32)


class Wander:
    """Moves on a slow noise walk and never fires: the floor. A bot that cannot beat this has no policy."""

    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng(0)
        self.dir = 0.0

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        n = obs.shape[0]
        self.dir += self.rng.normal(0, 0.05, n)
        out = np.zeros((n, 4), np.float32)
        out[:, 0] = np.sin(self.dir)
        out[:, 1] = np.cos(self.dir)
        out[:, 2] = self.rng.uniform(-0.2, 0.2, n)
        return out


class Camper:
    """Holds still, faces the enemy and fires when it is visible and close. A turret with perfect aim but
    no spread penalty, which is exactly why it must lose: standing still loses the fight for the energy
    cell, and a policy that only learns to aim has not learned to play."""

    def __init__(self, max_range: float = 0.6):
        self.max_range = max_range

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = _bearing(obs)
        out = np.zeros((obs.shape[0], 4), np.float32)
        seen = obs[:, 3] > 0.5
        known = seen | (obs[:, 6] < 0.5)  # a fresh memory is worth turning to; a stale one is a guess
        # nothing in view, nothing remembered: sweep. A turret that only turns while it already sees a
        # target can never re-acquire one that walked out of its cone
        out[:, 2] = np.where(known, _turn(b), 0.5)
        out[:, 3] = (seen & (np.abs(b) < 0.08) & (obs[:, 2] < self.max_range)).astype(np.float32)
        return out


class Chaser:
    """Walks straight at the last known enemy bearing and fires at close range: the simplest thing that
    plays the objective, so it is the real gate for a learned policy."""

    def __init__(self, shoot_range: float = 0.35):
        self.shoot_range = shoot_range

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = _bearing(obs)
        aim = np.arctan2(obs[:, 26], obs[:, 27])
        world = aim + b
        out = np.zeros((obs.shape[0], 4), np.float32)
        out[:, 0] = np.sin(world)
        out[:, 1] = np.cos(world)
        out[:, 2] = _turn(b)
        out[:, 3] = ((obs[:, 3] > 0.5) & (np.abs(b) < 0.12) & (obs[:, 2] < self.shoot_range)).astype(np.float32)
        return out


class Random:
    def __init__(self, rng: np.random.Generator | None = None):
        self.rng = rng or np.random.default_rng(1)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        n = obs.shape[0]
        out = self.rng.uniform(-1, 1, (n, 4)).astype(np.float32)
        out[:, 3] = (self.rng.random(n) < 0.3).astype(np.float32)
        return out


class Delayed:
    """Human pacing for a scripted bot: it reacts late and its aim wobbles.

    Measured problem this exists to fix (`docs/ARENA.md`, the range trace): the camper tracks perfectly with
    zero spread, so it wins every long-range exchange and closing the distance is strictly bad. A policy
    cannot learn an approach the opponents make suicidal. Human numbers: `react` ticks of reaction delay at
    30 Hz (6 ticks is 0.2 s) and a small angular jitter on the aim, which is what a real hand does.

    The delay holds the last action for `react` ticks, so the bot neither re-aims nor re-fires every tick.
    Jitter is applied to the turn command, not the trigger, so it wobbles where the bot looks, not whether
    it shoots.
    """

    def __init__(self, policy, react: int = 6, jitter: float = 0.02, rng: np.random.Generator | None = None):
        if react < 1:
            raise ValueError("react must be at least one tick")
        self.policy = policy
        self.react = int(react)
        self.jitter = float(jitter)
        self.rng = rng or np.random.default_rng(7)
        self.n = 0
        self.tick = 0
        self.held: np.ndarray | None = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        n = obs.shape[0]
        if self.held is None or self.held.shape[0] != n:
            self.held = np.zeros((n, 4), np.float32)
            self.tick = 0
        if self.tick % self.react == 0:
            self.held = np.asarray(self.policy(obs), np.float32).reshape(n, 4).copy()
        self.tick += 1
        out = self.held.copy()
        if self.jitter:
            out[:, 2] = np.clip(out[:, 2] + self.rng.normal(0.0, self.jitter, n), -1.0, 1.0)
        return out
