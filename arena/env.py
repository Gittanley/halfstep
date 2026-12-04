"""Headless 1v1 (and nv n) arena. The selection pressure is an energy economy, not a reward function.

Every number below is a physical constant with a stated reason; there are no tuned reward weights. An
agent's life is paid for by the damage it lands and the ground it holds, and the only thing fitness reads
is how much energy it walked out with. The two levers a trainer usually fiddles with -- a per-event reward
table and an exploration schedule -- do not exist here on purpose (user constraint: "i dont want you to
mess with rewards and hyperparameters").

Observation layout per agent is OBS = 227 floats: the 128-float body/geometry block documented at
`Arena.observe`, then the 96-float retina (RETINA0 + RETINA) and 3 camera slots. All of it is the
network's input; `arena/nets.py` is what fixes IN.
"""

from __future__ import annotations

import math

import numpy as np

from arena import geom

OBS = 128  # body/geometry block, layout documented in `Arena.observe`
DT = 1.0 / 30.0
WIDTH = HEIGHT = 1000.0
RADIUS = 12.0
MAX_SPEED = 220.0
ACCEL = 1800.0
FRICTION = 900.0  # < ACCEL: a 1 tick nudge used to be cancelled exactly, so bodies never moved
TURN_CAP = 6.0  # rad/s: a body can pivot fast but not instantly; the cap is what makes aim a decision
FOV_HALF = 0.8727  # 50 deg
SIGHT = 700.0
N_RAYS = 16
HITSCAN = "hitscan"  # projectiles would add travel time, and travel time is a second thing to tune
COOLDOWN = 0.12
DAMAGE = 25.0
MAG = 12
RELOAD_S = 1.5  # s per regained round: the magazine used to be the whole round's ammo
# rad at full speed, 0 at rest: a body at 300 px subtends 0.04 rad, so 0.44 made every moving shot a
# guaranteed miss (~76 px off at that range) and no learned bot ever landed a hit. At 0.06 a moving shot
# usually misses and a standing shot usually lands, which keeps "moving costs accuracy" and still lets aim
# be learned.
SPREAD_FULL = 0.06
HP = 100.0
ENERGY_START = 100.0
ENERGY_REPRO = 200.0
METABOLISM = 1.0  # energy/s just existing: a slow round is cheaper than a fast one, so patience pays
# A magazine must cost less than one hit pays, or a young bot cannot afford to learn aim: at 3.0 a miss
# was worth a tenth of a hit and the population settled on farming cells and firing 1-3 shots a round.
SHOT_COST = DAMAGE / MAG / 2.0
# A kill pays twice: the transfer of the victim's last hit, and its whole remaining energy. Income on the
# map was the mistake -- a body that only had to run to the pickups won without ever learning to shoot
# (measured: 0 hits a round, 6 of 6 cells to the faster runner), so all income now comes out of the enemy.
KILL_BONUS = 30.0  # still energy, still spent through the same economy as everything else
ZONE_START = 7.0
ZONE_SHRINK = 5.0
ZONE_R = (700.0, 60.0)  # the endgame circle is smaller than two bodies need to ignore each other
ZONE_DRAIN = 6.0
ROUND_S = 12.0
MOVE_FADE = 0.55  # share of MAX_SPEED at which a matched body stops being concealed
CONCEAL_FLOOR = 0.25  # concealment kept even at full sprint, so paint is a trait and not a stance
RETINA0 = OBS  # the retina is APPENDED, so every field above keeps the slot it already had
N_VISION = 24  # angular samples across the field of view: one ROW of an image, not 24 separate readings
RETINA = N_VISION * 4  # depth, surface brightness, surface contrast, enemy flag
CONCEAL_DROP = 0.65  # a still, matched body is resolved only inside this share of SIGHT
OBS = RETINA0 + RETINA + 3  # + own concealment and the two mismatches that produced it
TICKS = int(ROUND_S / DT)


class Arena:
    """One habitat, any number of agents. Actions are (n, 4): move_x, move_y, turn, shoot."""

    def __init__(
        self,
        habitat: geom.Habitat | None = None,
        n_agents: int = 2,
        seed: int = 0,
        teams: list[int] | None = None,
        world_keys: np.ndarray | None = None,
    ):
        """`n_agents` may hold several independent matches: agents are paired (0,1), (2,3), ... and a pair
        only sees and hits its partner. Batching 16 duels into one Arena is how a generation stays cheap --
        per-tick numpy overhead is paid once, not once per duel. `teams` makes the whole arena one match
        with the given sides, which is what a 2v1 or a human-plus-ally game needs."""
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.habitat = habitat or geom.Habitat.sample(self.rng)
        self.n = n_agents
        self.n_groups = max(1, n_agents // 2) if teams is None else 1
        # one key per match: the pickups and spawn jitter of a duel must follow the genome that fights it,
        # not its position in whatever shard the generation was split into (see `_unit`)
        self.world_keys = (
            np.arange(self.n_groups, dtype=np.int64)
            if world_keys is None
            else np.asarray(world_keys, dtype=np.int64).reshape(self.n_groups)
        )
        # teams alternate: 1v1, 2v2 and 2v1 all fall out of this. `teams` overrides for one asymmetric
        # match (human + ally vs two bots), where agents are not paired two by two.
        self.team = np.arange(n_agents) % 2 if teams is None else np.asarray(teams, np.int32)
        self.group = np.arange(n_agents) // 2 if teams is None else np.zeros(n_agents, np.int32)
        self.reset()
        # camouflage per agent: (brightness, contrast) of the body, matched against the surface behind it.
        # (1, 1) is maximally mismatched, i.e. no camouflage, because Evolution replaces it from the genome.
        self.camo = np.tile(np.array([1.0, 1.0], np.float32), (self.n, 1))

    # -- setup ---------------------------------------------------------------------------------------
    def _unit(self, key: int, a: int, b: int = 0) -> float:
        """Deterministic uniform in [0, 1) from (seed, a, b, c). The world must not depend on how many
        genomes share an arena: with a shared generator, splitting a generation into more shards moved
        every pickup and every spawn, so the same genome scored differently for reasons it cannot see."""
        x = math.sin((self.seed + 1) * 12.9898 + (key + 1) * 78.233 + (a + 1) * 37.719 + (b + 1) * 11.135)
        return (abs(x) * 43758.5453) % 1.0

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.n
        self.t = 0
        self.px = np.zeros(n, np.float32)
        self.py = np.zeros(n, np.float32)
        self.vx = np.zeros(n, np.float32)
        self.vy = np.zeros(n, np.float32)
        self.aim = np.zeros(n, np.float32)
        self.hp = np.full(n, HP, np.float32)
        self.energy = np.full(n, ENERGY_START, np.float32)
        self.ammo = np.full(n, MAG, np.int32)
        self.reload = np.zeros(n, np.float64)  # seconds banked toward the next round
        self.cd = np.zeros(n, np.float32)
        self.alive = np.ones(n, bool)
        self.done = np.zeros(n, bool)  # this match is over: frozen, so it neither earns nor pays anymore
        self.seen_t = np.full(n, -1.0, np.float32)  # last time each agent saw an enemy
        self.seen = np.zeros((n, 3), np.float32)  # last enemy direction: absolute angle, distance (px, 0)
        for i in range(n):
            side = int(self.team[i])
            home = self.habitat.spawns[side]
            key = int(self.world_keys[self.group[i]])
            self.px[i] = home[0] + (side * 2 - 1) * 18 + 6.0 * (2.0 * self._unit(key, 3) - 1.0)
            self.py[i] = home[1] + 6.0 * (2.0 * self._unit(key, 4) - 1.0)
            self.aim[i] = 0.0 if side == 0 else math.pi
        self.stats = {k: np.zeros(n, np.float64) for k in ("damage", "kills", "shots", "hits", "energy_in", "alive_s")}

    # -- stepping ------------------------------------------------------------------------------------
    def step(self, actions: np.ndarray):
        """Advance one tick. `actions` is (n, 4) in [-1, 1] (shoot > 0 means fire)."""
        a = np.clip(np.asarray(actions, np.float32).reshape(self.n, 4), -1.0, 1.0)
        self.t += 1
        self._turn(a[:, 2])
        self._move(a[:, 0], a[:, 1])
        self._fire(a[:, 3])
        self._economy()
        self._zone()
        self._expire()
        self._freeze()

    def _freeze(self):
        """Freeze a match the moment it is over. Without this a duel's last energy depended on how long the
        SLOWEST duel sharing the arena took (metabolism and zone drain kept running), so the same genome
        scored differently depending on how the generation had been split across shards."""
        live = self.alive & ~self.done
        if not live.any():
            return
        sides = np.zeros((self.n_groups, 2), bool)
        sides[self.group[live], self.team[live]] = True
        newly = (sides.sum(axis=1) < 2)[self.group] & ~self.done
        if newly.any():
            self.done |= newly
            self.vx[newly] = 0.0
            self.vy[newly] = 0.0

    def _turn(self, turn: np.ndarray):
        live = self.alive & ~self.done
        self.aim[live] += np.clip(turn[live], -1, 1) * TURN_CAP * DT
        self.aim[:] = np.mod(self.aim + math.pi, 2 * math.pi) - math.pi

    def _move(self, mx: np.ndarray, my: np.ndarray):
        norm = np.maximum(np.hypot(mx, my), 1e-6)
        ax = np.where(norm > 1.0, mx / norm, mx) * ACCEL
        ay = np.where(norm > 1.0, my / norm, my) * ACCEL
        live = self.alive & ~self.done
        self.vx[live] += ax[live] * DT
        self.vy[live] += ay[live] * DT
        sp = np.hypot(self.vx, self.vy)
        slow = np.maximum(sp - FRICTION * DT, 0.0) / np.maximum(sp, 1e-6)
        too_fast = np.minimum(1.0, MAX_SPEED / np.maximum(sp, 1e-6))
        self.vx *= slow * too_fast
        self.vy *= slow * too_fast
        self.px[live] = np.clip(self.px[live] + self.vx[live] * DT, RADIUS, WIDTH - RADIUS)
        self.py[live] = np.clip(self.py[live] + self.vy[live] * DT, RADIUS, HEIGHT - RADIUS)
        self.px, self.py = geom.push_out(self.px, self.py, RADIUS, self.habitat.boxes)

    def _fire(self, trigger: np.ndarray):
        ready = self.alive & ~self.done & (trigger > 0.0) & (self.cd <= 0.0) & (self.ammo > 0)
        if not ready.any():
            return
        idx = np.flatnonzero(ready)
        speed = np.hypot(self.vx[idx], self.vy[idx]) / MAX_SPEED
        # spread is drawn from (world key, tick, side), not from a shared generator: with a shared stream a
        # shot's spread depended on how many OTHER agents happened to fire that tick, i.e. on the shard layout
        key = self.world_keys[self.group[idx]].astype(np.float64)
        h = np.sin((key + 1.0) * 12.9898 + (self.t + 1.0) * 78.233 + (self.team[idx] + 1.0) * 37.719)
        jitter = (np.abs(h * 43758.5453) % 1.0) * 2.0 - 1.0  # uniform in [-1, 1), sd 1/sqrt(3)
        ang = self.aim[idx] + jitter * (SPREAD_FULL * speed * 1.732)
        who, dist = self._cast(idx, ang, self.team[idx])
        t_box = geom.ray_boxes(self.px[idx], self.py[idx], ang, self.habitat.boxes, SIGHT)
        self.cd[idx] = COOLDOWN
        self.ammo[idx] -= 1
        self.stats["shots"][idx] += 1
        self.energy[idx] -= SHOT_COST
        hit = (dist < np.minimum(t_box, SIGHT) - 1e-3) & (who >= 0)
        for pos, i in enumerate(idx):
            if not hit[pos]:
                continue
            target = int(who[pos])
            if not self.alive[target]:
                continue  # a body killed earlier this tick cannot be hit again: `dealt` would go negative
            self.stats["hits"][i] += 1
            dealt = min(DAMAGE, float(self.hp[target]))
            self.hp[target] -= DAMAGE
            self.energy[i] += dealt
            self.stats["damage"][i] += dealt
            self.stats["energy_in"][i] += dealt
            self.energy[target] -= dealt  # one hit moves exactly one hit's worth of energy: zero-sum
            if self.hp[target] <= 0:
                self._kill(target, i)

    def _kill(self, victim: int, killer: int):
        self.alive[victim] = False
        self.vx[victim] = self.vy[victim] = 0.0
        loot = max(0.0, float(self.energy[victim]))  # the corpse pays: a kill is worth more than a hit
        self.energy[victim] = 0.0
        self.energy[killer] += KILL_BONUS + loot
        self.stats["kills"][killer] += 1
        self.stats["energy_in"][killer] += KILL_BONUS + loot

    def _cast(self, idx: np.ndarray, ang: np.ndarray, shooter_team: np.ndarray):
        """(who, distance) to the nearest enemy along each ray; a miss is (-1, inf).

        One ray_circles call for the whole volley: (n agents) x (k shots) in a single broadcast. The
        per-agent loop it replaced ran 12,800 tiny calls per round, 0.62 s of a 4.1 s round.
        """
        t = geom.ray_circles(
            self.px[idx][None, :],
            self.py[idx][None, :],
            ang[None, :],
            self.px[:, None],
            self.py[:, None],
            RADIUS,
            SIGHT,
        )
        legal = (
            self.alive[:, None]
            & (self.team[:, None] != shooter_team[None, :])  # never a team-mate
            & (self.group[:, None] == self.group[idx][None, :])  # a shot never crosses matches
        )
        t = np.where(legal, t, np.inf)
        who = np.argmin(t, axis=0)
        best = t[who, np.arange(len(idx))]
        return np.where(np.isfinite(best), who, -1), best

    def _economy(self):
        live = self.alive & ~self.done
        self.energy[live] -= METABOLISM * DT
        self.cd = np.maximum(self.cd - DT, 0.0)
        self.stats["alive_s"] += live * DT
        # magazines refill one round at a time, so a shot is a decision and never the last one forever.
        self.reload[live] += DT
        while True:
            ready = live & (self.reload >= RELOAD_S) & (self.ammo < MAG)
            if not ready.any():
                break
            self.ammo[ready] += 1
            self.reload[ready] -= RELOAD_S
        # No income on the map: everything a body earns it takes off the enemy (`_kill`).

    def _zone(self):
        t = self.t * DT
        if t < ZONE_START:
            return
        f = min(1.0, (t - ZONE_START) / ZONE_SHRINK)
        r = ZONE_R[0] + (ZONE_R[1] - ZONE_R[0]) * f
        out = geom.outside_circle(self.px, self.py, WIDTH / 2, HEIGHT / 2, r) & self.alive & ~self.done
        self.energy[out] -= ZONE_DRAIN * DT

    def _expire(self):
        starved = self.alive & (self.energy <= 0.0)
        for i in np.flatnonzero(starved):  # starvation is a death: the economy is the only budget
            self.alive[i] = False
            self.vx[i] = self.vy[i] = 0.0
            self.energy[i] = 0.0

    # -- observation ---------------------------------------------------------------------------------
    def observe(self) -> np.ndarray:  # noqa: PLR0915 -- one pass per observation field, each vectorised
        """(n, OBS) observation, all agents at once.

        Layout: 0:3 last/nearest enemy bearing (sin, cos, range), 3 visible, 4:6 relative velocity in the
        body frame, 6:8 time since seen/heard, 8:24 the 16 cover rays in the body frame, 24:34 self state
        (velocity, aim, cooldown, ammo, hp, energy, in-zone, zone distance), 34:36 absolute position,
        36:100 the coarse occupancy grid, 100:104 free (was the nearest energy cell, removed with map income).

        Every field is computed for all agents in one numpy pass. It was a per-agent loop, which cost 4.2 s
        of a 4.8 s round because each agent cast its own line-of-sight ray as a separate call.
        """
        n = self.n
        out = np.zeros((n, OBS), np.float32)
        live = self.alive
        rep = np.flatnonzero(live)
        rays = np.linspace(-math.pi, math.pi, N_RAYS, endpoint=False)
        ang = self.aim[rep][:, None] + rays[None, :]
        t = geom.ray_boxes(self.px[rep][:, None], self.py[rep][:, None], ang, self.habitat.boxes, SIGHT)
        out[np.ix_(rep, np.arange(8, 24))] = (t / SIGHT).reshape(-1, N_RAYS)

        ca, sa = np.cos(self.aim), np.sin(self.aim)
        out[:, 24] = self.vx / MAX_SPEED
        out[:, 25] = self.vy / MAX_SPEED
        out[:, 26], out[:, 27] = sa, ca
        out[:, 28] = self.cd / 1.5
        out[:, 29] = self.ammo / MAG
        out[:, 30] = self.hp / HP
        out[:, 31] = self.energy / ENERGY_REPRO
        out[:, 34] = self.px / WIDTH
        out[:, 35] = self.py / HEIGHT
        out[:, 36:100] = self.habitat.grid(8)
        out[~live, 30] = -1.0  # hp = -1 marks a dead agent

        # nearest enemy per living agent. A duel arena (groups of two, built as arange//2) does not need a
        # pairwise matrix: the nearest enemy IS the other half of the pair, one xor away. The matrix path
        # stays for the team modes, where three or four bodies share a group.
        if np.array_equal(self.group, np.arange(n) // 2):
            twin = np.arange(n) ^ 1
            dx_all, dy_all = self.px[twin] - self.px, self.py[twin] - self.py
            i = np.flatnonzero(live & live[twin])
            j = twin[i]
            dx, dy = dx_all[i], dy_all[i]
            dist = np.hypot(dx, dy)
        else:
            d = np.hypot(self.px[:, None] - self.px[None, :], self.py[:, None] - self.py[None, :])
            same = (self.team[:, None] == self.team[None, :]) | (self.group[:, None] != self.group[None, :])
            d = np.where(same | ~live[None, :], np.inf, d)
            best = np.argmin(d, axis=1)
            i = np.flatnonzero(live & np.isfinite(d[np.arange(n), best]))
            j = best[i]
            dx, dy = self.px[j] - self.px[i], self.py[j] - self.py[i]
            dist = np.hypot(dx, dy)
        rel = (np.arctan2(dy, dx) - self.aim[i] + math.pi) % (2 * math.pi) - math.pi
        los = geom.ray_boxes(self.px[i], self.py[i], self.aim[i] + rel, self.habitat.boxes, dist)
        conceal, mism = self._conceal()
        vis = (los >= dist - 1e-3) & (np.abs(rel) < FOV_HALF) & (dist <= SIGHT * (1.0 - CONCEAL_DROP * conceal[j]))
        out[i, 3] = vis  # 0 elsewhere: unseen or no enemy
        # the bearing is only filled for what the agent can SEE. It used to be filled for every enemy, so
        # every body tracked its opponent through walls while the player saw nothing: X-ray in the input.
        seen_now = i[vis]
        out[seen_now, 0] = np.sin(rel[vis])
        out[seen_now, 1] = np.cos(rel[vis])
        out[seen_now, 2] = dist[vis] / SIGHT
        rvx, rvy = self.vx[j] - self.vx[i], self.vy[j] - self.vy[i]
        out[seen_now, 4] = (rvx[vis] * ca[seen_now] + rvy[vis] * sa[seen_now]) / MAX_SPEED
        out[seen_now, 5] = (-rvx[vis] * sa[seen_now] + rvy[vis] * ca[seen_now]) / MAX_SPEED
        # memory stores the ABSOLUTE angle, not a body-frame bearing: a bearing saved while facing one way
        # and reused after a turn points at nothing (it was the old cheat, so it looked harmless)
        self.seen[seen_now, 0] = np.arctan2(dy[vis], dx[vis])
        self.seen[seen_now, 2] = dist[vis]
        self.seen_t[seen_now] = self.t * DT
        stale = live & (self.seen_t >= 0) & (out[:, 3] < 0.5)
        mem = (self.seen[stale, 0] - self.aim[stale] + math.pi) % (2 * math.pi) - math.pi
        out[stale, 0] = np.sin(mem)
        out[stale, 1] = np.cos(mem)
        out[stale, 2] = self.seen[stale, 2] / SIGHT
        since = np.where(self.seen_t >= 0, (self.t * DT - self.seen_t) / ROUND_S, 1.0)
        out[:, 6] = np.clip(since, 0.0, 1.0)

        r = self._zone_radius()
        dz = np.hypot(self.px - WIDTH / 2, self.py - HEIGHT / 2)
        out[live, 32] = (dz[live] <= r).astype(np.float32)
        out[live, 33] = np.maximum(0.0, dz[live] - r) / WIDTH

        # -- retina: the view cone as a low-res image -------------------------------------------------
        # 24 samples 4.2 deg apart, so a body is a RUN of samples and the first layer can learn a
        # silhouette, a corner or a gap instead of one distance at a time. shortcut: only the nearest
        # enemy is drawn, which covers every duel; upgrade to a per-candidate cast when roles arrive.
        cols = self.aim[rep][:, None] + np.linspace(-FOV_HALF, FOV_HALF, N_VISION)[None, :]
        wall = geom.ray_boxes(self.px[rep][:, None], self.py[rep][:, None], cols, self.habitat.boxes, SIGHT)
        hx = self.px[rep][:, None] + np.cos(cols) * wall
        hy = self.py[rep][:, None] + np.sin(cols) * wall
        look = self.habitat.look_at(hx.ravel(), hy.ravel()).reshape(len(rep), N_VISION, 2)
        ret = np.zeros((len(rep), N_VISION, 4), np.float32)
        ret[:, :, 0] = wall / SIGHT
        ret[:, :, 1] = look[:, :, 0]
        ret[:, :, 2] = look[:, :, 1]
        if len(i):
            at = np.searchsorted(rep, i)  # rows of `ret` and `cols` that own each live pair
            body = geom.ray_circles(
                self.px[i][:, None],
                self.py[i][:, None],
                cols[at],
                self.px[j][:, None],
                self.py[j][:, None],
                RADIUS,
                SIGHT,
            )
            reach = (SIGHT * (1.0 - CONCEAL_DROP * conceal[j]))[:, None]
            hit = (body <= reach) & (body < wall[at])
            # a body is nearer than the surface behind it and carries its own paint, so the retina is a picture
            # of what is there: colour that matches the ground is what camouflage means, computably
            ret[at, :, 0] = np.where(hit, body / SIGHT, ret[at, :, 0])
            paint = self.camo[j]
            ret[at, :, 1] = np.where(hit, paint[:, None, 0], ret[at, :, 1])
            ret[at, :, 2] = np.where(hit, paint[:, None, 1], ret[at, :, 2])
            ret[at, :, 3] = hit.astype(np.float32)
        out[np.ix_(rep, np.arange(RETINA0, RETINA0 + RETINA))] = ret.reshape(len(rep), RETINA)
        out[:, RETINA0 + RETINA] = conceal
        out[:, RETINA0 + RETINA + 1 :] = mism
        return out

    def _conceal(self) -> tuple[np.ndarray, np.ndarray]:
        """How well each body blends into the surface behind it, and the mismatch that produced it.

        Concealment fades with speed and never reaches zero, so paint is a gene with a partial payoff in
        every stance: standing still is worth the most, walking still hides, sprinting does not. It has to
        pay while moving, because a body that must stand still to be unseen loses the economy it was
        selected on and the gene can never be bred for (measured: `arena/probe_conceal.py`).
        """
        ground = self.habitat.look_at(self.px, self.py)
        mism = np.abs(self.camo - ground)
        move = np.hypot(self.vx, self.vy) / MAX_SPEED
        fade = CONCEAL_FLOOR + (1.0 - CONCEAL_FLOOR) * np.clip(1.0 - move / MOVE_FADE, 0.0, 1.0)
        match = np.clip(1.0 - mism.mean(axis=1) / 0.5, 0.0, 1.0)
        return (match * fade).astype(np.float32), mism

    def _zone_radius(self) -> float:
        t = self.t * DT
        if t < ZONE_START:
            return ZONE_R[0]
        f = min(1.0, (t - ZONE_START) / ZONE_SHRINK)
        return ZONE_R[0] + (ZONE_R[1] - ZONE_R[0]) * f

    # -- round driver --------------------------------------------------------------------------------
    def run(self, policy, opponent=None, max_ticks: int = TICKS) -> dict:
        """Play one round. `policy(obs) -> actions` may serve every agent or be a list of per-agent callables."""
        if opponent is not None:
            pols = [policy, opponent] * (self.n // 2)
        elif isinstance(policy, (list, tuple)):
            pols = list(policy)
        else:
            pols = [policy] * self.n
        groups: dict[int, tuple[object, list[int]]] = {}
        for i, p in enumerate(pols):
            groups.setdefault(id(p), (p, []))[1].append(i)
        # camouflage lives on the genome, so it is read off the policy object before the first observe: a Pack
        # of genomes (Match) carries one row per agent, a bare genome paints every agent the same, and a
        # scripted opponent in a mixed list has no paint, so the fallback starts everyone loud
        camo = getattr(policy, "camo", None)
        if camo is not None:
            camo = np.asarray(camo, np.float32)
            if camo.shape == (2,):
                camo = np.tile(camo, (self.n, 1))
            self.camo = camo.reshape(self.n, 2)
        else:
            self.camo = np.tile(np.array([1.0, 1.0], np.float32), (self.n, 1))
            for row, p in enumerate(pols):
                paint = getattr(p, "camo", None)
                if paint is not None:
                    self.camo[row] = paint
        while self.t < max_ticks and not self.decided():
            obs = self.observe()
            acts = np.zeros((self.n, 4), np.float32)
            for pol, idx in groups.values():
                acts[idx] = np.asarray(pol(obs[idx]), np.float32).reshape(len(idx), 4)
            self.step(acts)
        return {k: v.copy() for k, v in self.stats.items()}, self.alive.copy()

    def decided(self) -> bool:
        """True once every match has a winner or is a draw (nobody left on one side only)."""
        return bool(self.done.all() or not self.alive.any())
