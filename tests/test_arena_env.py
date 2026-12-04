"""Tests for the headless arena: geometry, physics caps, the economy, and match isolation.

These are the assert-based checks the arena needs before any evolution is trusted: a silent physics bug
makes every fitness number meaningless, and the two that bit during the build (shots crossing matches,
spread applied at rest) were both invisible in aggregate energy totals.
"""

from __future__ import annotations

import math

import numpy as np

from arena import env, evolve, geom, nets, scripted
from arena.env import (
    DAMAGE,
    DT,
    MAG,
    MAX_SPEED,
    RADIUS,
    SIGHT,
    TURN_CAP,
    ZONE_DRAIN,
    ZONE_START,
    Arena,
)
from arena.nets import OUT, Genome


def _arena(n=2, seed=0):
    return Arena(geom.Habitat.sample(np.random.default_rng(seed)), n_agents=n, seed=seed)


def test_a_ray_stops_at_the_first_box_face():
    box = np.array([[100.0, -10.0, 200.0, 10.0]], dtype=np.float32)
    assert abs(float(geom.ray_boxes(0.0, 0.0, 0.0, box, 1e4)) - 100.0) < 1e-4
    assert float(geom.ray_boxes(0.0, 0.0, math.pi, box, 1e4)) == 1e4  # facing away
    assert abs(float(geom.ray_boxes(150.0, -50.0, math.pi / 2, box, 1e4)) - 40.0) < 1e-4  # down onto the top face


def test_push_out_removes_penetration():
    box = np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32)
    px, py = geom.push_out(np.array([250.0, 150.0, 104.0]), np.array([150.0, 150.0, 150.0]), 12.0, box)
    assert px[0] == 250.0 and py[0] == 150.0  # far outside: untouched
    assert px[1] != 150.0 or py[1] != 150.0  # buried: moved somewhere
    assert px[2] == 88.0  # 4 units inside the left face, shallowest of the four: pushed out to 100 - 12
    inside = (px > 100) & (px < 200) & (py > 100) & (py < 200)
    assert not inside.any()


def test_the_same_seed_plays_the_same_round():
    g = Genome(np.random.default_rng(3))
    a, b = _arena(2, seed=11), _arena(2, seed=11)
    sa, _ = a.run(g, g)
    sb, _ = b.run(g, g)
    assert a.t == b.t
    for k in sa:
        assert np.array_equal(sa[k], sb[k]), k


def test_turn_rate_is_capped():
    a = _arena(2, seed=5)
    before = a.aim.copy()
    a.step(np.array([[0, 0, 1.0, 0], [0, 0, 1.0, 0]], np.float32))
    turned = np.abs(a.aim - before)
    turned = np.minimum(turned, 2 * math.pi - turned)
    assert np.all(turned <= TURN_CAP * DT + 1e-6)


def test_a_standing_shooter_cannot_miss_a_standing_target():
    # spread is proportional to speed, so a stationary shooter fires dead straight: this is what makes
    # "move or shoot" a real decision instead of a coin flip. An empty habitat isolates the ballistics.
    spawns = np.array([[90.0, 500.0], [910.0, 500.0]], np.float32)
    a = Arena(geom.Habitat(np.zeros((0, 4), np.float32), 1000.0, 1000.0, spawns), n_agents=2, seed=2)
    a.px[:] = [300.0, 420.0]
    a.py[:] = [300.0, 300.0]
    a.aim[:] = [0.0, math.pi]
    a.step(np.array([[0, 0, 0, 1.0], [0, 0, 0, 0]], np.float32))
    assert a.hp[1] == 100.0 - DAMAGE


def test_shots_never_cross_matches():
    # an empty habitat: this test is about match isolation, and cover between the bodies would be a
    # different subject (the map generator's lanes are tested by the habitat tests)
    spawns = np.array([[90.0, 500.0], [910.0, 500.0], [90.0, 300.0], [910.0, 300.0]], np.float32)
    a = Arena(geom.Habitat(np.zeros((0, 4), np.float32), 1000.0, 1000.0, spawns), n_agents=4, seed=4)
    # pair (0,1) faces right; put pair (2,3) directly in the line of fire and disarm them
    a.px[:] = [300.0, 360.0, 330.0, 390.0]
    a.py[:] = [300.0, 300.0, 300.0, 300.0]
    a.aim[:] = [0.0, math.pi, 0.0, math.pi]
    a.step(np.array([[0, 0, 0, 1.0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], np.float32))
    assert a.hp[0] == 100.0 and a.hp[1] == 100.0 - DAMAGE  # 0 hits its own partner 1, not 2 or 3
    assert a.hp[2] == 100.0 and a.hp[3] == 100.0


def test_a_shot_costs_ammo_and_energy():
    a = _arena(2, seed=6)
    a.step(np.array([[0, 0, 0, 1.0], [0, 0, 0, 0]], np.float32))
    assert a.ammo[0] == MAG - 1
    assert a.energy[0] < 100.0
    a.ammo[0] = 0
    a.cd[0] = 0.0
    e = float(a.energy[0])
    a.step(np.array([[0, 0, 0, 1.0], [0, 0, 0, 0]], np.float32))
    assert float(a.energy[0]) < e  # metabolism still runs, but no shot cost was charged
    assert a.ammo[0] == 0


def test_the_zone_drains_energy_outside_it():
    a = _arena(2, seed=8)
    a.px[:] = [30.0, 970.0]
    a.py[:] = [30.0, 970.0]
    a.t = int(ZONE_START / DT) + 30  # inside the burned zone, well past its start
    e = float(a.energy[0])
    a.step(np.zeros((2, 4), np.float32))
    assert float(a.energy[0]) < e - ZONE_DRAIN * DT * 0.5


def test_speed_is_capped_and_starvation_kills():
    a = _arena(2, seed=9)
    for _ in range(60):
        a.step(np.array([[1.0, 1.0, 0, 0], [0, 0, 0, 0]], np.float32))
    assert float(np.hypot(a.vx[0], a.vy[0])) <= MAX_SPEED + 1e-3
    a.energy[1] = 0.0
    a.step(np.zeros((2, 4), np.float32))
    assert not a.alive[1]


def test_observation_is_finite_and_marks_the_dead():
    a = _arena(2, seed=10)
    obs = a.observe()
    assert obs.shape == (2, env.OBS)
    assert np.isfinite(obs).all()
    a.alive[1] = False
    dead = a.observe()
    assert dead[1, 30] == -1.0
    assert np.isfinite(dead).all()


def test_a_genome_acts_on_one_observation_and_on_a_batch():
    g = Genome(np.random.default_rng(0))
    one = g.act(np.zeros(env.OBS, np.float32))
    many = g.act(np.zeros((4, env.OBS), np.float32))
    assert one.shape == (4,) and many.shape == (4, 4)
    assert np.allclose(many[0], one)
    assert set(np.unique(many[..., :3]).tolist()) <= {0.0} or many[..., :3].min() >= -1.0
    assert many.shape[-1] == OUT


def test_a_habitat_hides_the_spawns_and_stays_connected():
    for seed in range(5):
        h = geom.Habitat.sample(np.random.default_rng(seed))
        assert len(h.boxes) >= 4
        assert geom.blocked(*h.spawns[0], *h.spawns[1], h.boxes)
        occ = geom._occupancy(h.boxes, h.width, h.height, 32)
        assert geom._reaches(occ, h.spawns[0][0] / h.width, h.spawns[0][1] / h.height)


def test_the_enemy_bearing_and_range_are_in_the_body_frame():
    # an empty field: a sampled map can put a cover block between two forced positions and hide the enemy
    spawns = np.array([[300.0, 500.0], [700.0, 500.0]])
    a = Arena(geom.Habitat(np.zeros((0, 4)), 1000, 1000, spawns=spawns), 2, seed=12)
    a.px[:] = [400.0, 400.0 + SIGHT * 0.5]
    a.py[:] = [400.0, 400.0]
    a.aim[0] = 0.35  # the enemy is 0.35 rad to the left of this, inside the FOV, so it is visible
    obs = a.observe()
    assert obs[0, 3] > 0.5
    assert abs(obs[0, 2] - 0.5) < 1e-3
    assert abs(obs[0, 0] - math.sin(-0.35)) < 1e-3
    assert abs(obs[0, 1] - math.cos(-0.35)) < 1e-3
    assert RADIUS > 0


def test_a_blind_camper_sweeps_and_a_far_enemy_is_out_of_sight():
    """Two things the player asked for: the camper scans when it has nothing to face, and sight stops at
    SIGHT for the bot and the player alike (it used to reach across the whole map on a clear line)."""
    from arena import scripted, view

    spawns = np.array([[300.0, 500.0], [700.0, 500.0]])
    a = Arena(geom.Habitat(np.zeros((0, 4)), 1000, 1000, spawns=spawns), 2, seed=0)
    a.aim[1] = -math.pi / 2  # the enemy is behind the camper and nothing is remembered
    cam = scripted.Camper()
    start = float(a.aim[1])
    for _ in range(40):
        acts = cam(a.observe())
        a.step(np.stack([np.zeros(4, np.float32), acts[1]]).astype(np.float32))
    assert abs(float(a.aim[1]) - start) > 1.0  # it turned, i.e. it is scanning

    b = Arena(geom.Habitat(np.zeros((0, 4)), 1000, 1000, spawns=spawns), 2, seed=0)
    b.px[:] = [100.0, 100.0 + SIGHT + 100.0]
    b.py[:] = [500.0, 500.0]
    b.aim[:] = 0.0
    assert b.observe()[0, 3] < 0.5  # beyond SIGHT, so the bot does not see it
    assert not view.visible_from(b, 0)[1]  # and neither does the player


def test_the_player_sees_inside_a_cone_and_not_behind_its_back():
    """The player and the bot get the same eyes: 50 deg either side of the aim and a clear line of sight."""
    from arena import view

    spawns = np.array([[300.0, 500.0], [700.0, 500.0]])
    a = Arena(geom.Habitat(np.zeros((0, 4)), 1000, 1000, spawns=spawns), 2, seed=1)
    a.px[:] = [400.0, 700.0]
    a.py[:] = [500.0, 500.0]
    a.aim[0] = math.pi  # looking away from the enemy
    assert not view.visible_from(a, 0)[1]
    assert view.visible_from(a, 0, fov=None)[1]  # spectating sees the whole map
    a.aim[0] = 0.0
    assert view.visible_from(a, 0)[1]


def test_an_open_arena_lets_a_random_genome_see_its_enemy():
    """Regression: with spawns 820 apart behind a spine and SIGHT 700, no policy ever saw its enemy
    (0 visible agent-ticks, 0 hits, constant fitness), so the evolution selected nothing. The clear-sight
    curriculum map is what makes the first rung solvable, and this pins it."""
    from arena.nets import Pack

    rng = np.random.default_rng(3)
    seen = 0
    for k in range(3):
        hab = geom.Habitat.open_arena(np.random.default_rng(k))
        arena = env.Arena(hab, n_agents=2, seed=k)
        pack = Pack([Genome(rng), Genome(rng)])
        while arena.t < env.TICKS and not arena.decided():
            seen += int(arena.observe()[:, 3].sum())
            arena.step(pack(arena.observe()))
    assert seen > 50, f"open arena produced {seen} visible agent-ticks"


def test_the_fitness_does_not_depend_on_a_random_game_seed():
    """Same genomes, same maps, same spawns, twice: a random per-game seed made the same genome score -23.2
    one generation and -33.7 the next, so selection was reading spawn luck."""
    from arena.evolve import Rules, Run, _score
    from arena.nets import Genome
    from arena.scripted import Camper

    run = Run(Rules(), np.random.default_rng(2))
    bots = [Genome(np.random.default_rng(i)) for i in range(6)]
    a = _score(bots, Camper(), run.open_maps, rounds=2)[0]
    b = _score(bots, Camper(), run.open_maps, rounds=2)[0]
    assert np.allclose(a, b)


def test_the_parallel_generation_equals_the_serial_one():
    """The 4-process sharding must not change a single fitness value, and it must not change the SCALE
    either: the first version divided by the opponent count only, inflating every fitness by len(maps) and
    silently rescaling "best_ever" at the curriculum switch."""
    from arena.evolve import Rules, Run, _score, _score_generation
    from arena.nets import Genome
    from arena.scripted import Camper

    run = Run(Rules(), np.random.default_rng(5))
    bots = [Genome(np.random.default_rng(i)) for i in range(12)]
    # odd-numbered maps are duel maps (no pickups) AND every map has its own game seed, so the serial
    # reference asks map by map with `seed0=hi*977`; one call for the whole list is not the same game
    serial = sum(
        _score(
            bots,
            Camper(),
            [hab],
            rounds=1,
            seed0=hi * 977,
        )[0]
        for hi, hab in enumerate(run.maps)
    ) / len(run.maps)
    run.rules.rounds = 1
    run.rules.workers = 1
    assert np.allclose(_score_generation(bots, [Camper()], run.maps, run.rules)[0], serial)
    run.rules.workers = 3
    assert np.allclose(_score_generation(bots, [Camper()], run.maps, run.rules)[0], serial)




def test_breeding_actually_mutates():
    """`Genome.mutate` returns a copy, so a caller that drops the return breeds clones and the population
    freezes: evolve5 sat on best -13.17 / mean -16.12 from gen 78 to gen 134, every fitness bit-identical."""
    rng = np.random.default_rng(0)
    parent = nets.Genome(rng)
    child = parent.mutate(rng, flips=0.5, scale=0.5)
    assert child is not parent
    assert not np.array_equal(child.w1, parent.w1)
    assert not np.array_equal(child.g1, parent.g1)

    rules = evolve.Rules(population=8, generations=4, rounds=1, workers=1, seed=1, open_gens=99, ramp_gens=99)
    run = evolve.evolve(rules)
    fits = [h["mean"] for h in run.history]
    assert len(set(fits)) > 1, f"the population never changed: {fits}"


def test_a_policy_that_pushes_forward_actually_moves():
    """FRICTION must be below ACCEL. At 2600 vs 1800 a single tick of acceleration was cancelled exactly,
    so no body ever moved: distance stayed bit-identical for 360 ticks and the chaser died standing still."""
    hab = geom.Habitat(np.zeros((0, 4), np.float32), 1000, 1000, spawns=[(300, 500), (700, 500)])
    a = env.Arena(hab, n_agents=2, seed=0)
    x0, y0 = float(a.px[0]), float(a.py[0])
    for _ in range(30):
        a.step(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], np.float32))
    assert np.hypot(a.px[0] - x0, a.py[0] - y0) > 50.0
    assert np.hypot(a.vx[0], a.vy[0]) > 100.0


def test_a_long_mutation_chain_stays_finite():
    """The float head has no per-row gamma clip, so an unclipped walk reached inf by generation ~85 and the
    layer produced NaN. A NaN fitness then landed in the archive."""
    rng = np.random.default_rng(0)
    g = nets.Genome(rng)
    for _ in range(400):
        g = g.mutate(rng, flips=0.02, scale=0.2)
    assert np.isfinite(g.w3).all() and np.isfinite(g.b3).all()
    assert np.isfinite(g.act(np.zeros((3, nets.IN), np.float32))).all()


def test_the_saved_champion_is_the_best_genome_not_the_last_fossil(tmp_path=None):
    """The file on disk used to be `fossils[-1]`, so `gates` scored the champion of the last generation
    instead of the one the log had reported. The saved genome must be the best ever seen."""
    import pathlib

    rules = evolve.Rules(
        population=8,
        generations=3,
        rounds=1,
        workers=1,
        seed=3,
        open_gens=99,
        mixed_gens=99,
        ramp_gens=99,
        dummy_gens=3,
    )
    r = evolve.Run(rules, np.random.default_rng(3))
    strong, weak = nets.Genome(r.rng), nets.Genome(r.rng)
    r.best = (12.5, strong, 7)
    r.fossils.append((99, weak, -30.0))
    out = pathlib.Path("_tmp/arena/best_test.npz")
    evolve.save_champion(r, out)
    back = evolve.load_champion(out)
    assert np.array_equal(back.w1, strong.w1) and float(np.load(out)["fitness"]) == np.float32(12.5)


def test_the_human_instance_the_view_drives_is_the_one_the_arena_steps():
    """The view writes the keyboard state into the Human held in the policy list; a second copy would
    swallow every key (the 'I cant control it' bug)."""
    from arena import view

    champ = evolve.Genome(np.random.default_rng(0))
    arena, row, policies, _names = view._setup(champ, "play1v1", "champion", 0)
    assert row == 0 and isinstance(policies[row], view.Human)
    human = policies[row]
    human.move = (1.0, 0.0)  # full throttle to +x, no aim, no fire
    x0 = float(arena.px[row])
    for _ in range(30):
        arena.step(
            np.stack(
                [
                    [
                        h.act(arena.observe()[i], (arena.px[i], arena.py[i])) if h is human else np.zeros(4)
                        for i, h in enumerate(policies)
                    ]
                ]
            ).reshape(-1, 4)
        )
    assert abs(float(arena.px[row]) - x0) > 20.0




def test_a_wall_hides_the_enemy_from_the_observation():
    """The bearing used to be filled for every enemy, so every body tracked its opponent through walls."""
    spawns = np.array([[300.0, 500.0], [700.0, 500.0]])
    hab = geom.Habitat(np.array([[480.0, 0.0, 520.0, 1000.0]]), 1000, 1000, spawns=spawns)
    obs = env.Arena(hab, 2, seed=0).observe()
    assert obs[0, 3] == 0.0
    assert np.allclose(obs[0, 0:3], 0.0)


def test_the_view_hides_a_body_behind_a_wall():
    from arena import view

    spawns = np.array([[300.0, 500.0], [700.0, 500.0]])
    hab = geom.Habitat(np.array([[480.0, 0.0, 520.0, 1000.0]]), 1000, 1000, spawns=spawns)
    arena = env.Arena(hab, 2, seed=0)
    vis = view.visible_from(arena, 0)
    assert vis[0] and not vis[1]


def test_a_stalled_run_stops_instead_of_burning_generations(monkeypatch):
    """Two flat generations in a row must end the run: the mutation bug once printed the same best 56 times
    while nothing was being bred, and 400 generations of a statue population ran to completion."""
    from arena import evolve

    def flat(pop, *_args):  # a constant fitness: nothing to select, so the run must give up
        zero = np.zeros(len(pop))
        return zero, zero, zero

    monkeypatch.setattr(evolve, "_score_generation", flat)
    run = evolve.evolve(
        evolve.Rules(population=6, generations=40, stall_gens=3, ramp_gens=0, rounds=1, ticks=60, habitats=(1,))
    )
    assert run.stalled is not None
    assert run.stalled == 3  # the first generation sets the best, so three flat ones after it trip the guard


def test_main_refuses_to_start_when_a_gym_check_fails(monkeypatch):
    from arena import evolve, preflight

    monkeypatch.setattr(preflight, "run", lambda *_a, **_k: [("movement", False, "travel in 30 ticks 0.0 px")])
    rc = evolve.main(["--gens", "2", "--pop", "4", "--out", "_tmp/arena/should_not_exist.jsonl"])
    assert rc == 3



def test_the_retina_draws_a_body_as_a_run_of_samples():
    """The view cone is one row of a depth+colour image, not 24 separate readings: a body 300 px away dead
    ahead has to show up as a CONTIGUOUS run of flagged samples at about 300/SIGHT depth. A per-sample
    distance would look the same in aggregate, so the run is what the test pins."""
    from arena.env import N_VISION, RETINA, RETINA0, SIGHT, Arena
    from arena.geom import Habitat

    hab = Habitat(np.zeros((0, 4), np.float32), 1000, 1000, spawns=[(300, 500), (600, 500)])
    a = Arena(hab, n_agents=2, seed=0)
    a.px[:], a.py[:] = [300.0, 600.0], [500.0, 500.0]
    a.aim[0] = 0.0  # looking straight at the enemy, 300 px away
    obs = a.observe()
    ret = obs[0, RETINA0 : RETINA0 + RETINA].reshape(N_VISION, 4)
    flag = ret[:, 3] > 0.5
    # 24 samples span 100 deg, so a 12 px body at 300 px subtends ~1.05 samples: at least two, adjacent
    assert flag.sum() >= 2, "a body 300 px away covers the samples it subtends"
    run = np.flatnonzero(flag)
    assert run[-1] - run[0] + 1 == len(run), "the flagged samples are one run, not a scattering"
    depth = ret[flag, 0]
    assert np.all(np.abs(depth - 300.0 / SIGHT) < 0.05), "depth at the body is the distance to the body"


def test_camouflage_hides_a_still_body_and_motion_gives_it_away():
    """Paint that matches the surface buys distance ONLY while standing still: at 400 px a matched, motionless
    body is invisible, the same body at 200 px is seen, and one pixel of movement is seen at 400 px too."""
    from arena.env import CONCEAL_DROP, SIGHT, Arena
    from arena.geom import FLOOR_LOOK, Habitat

    hab = Habitat(np.zeros((0, 4), np.float32), 1000, 1000, spawns=[(200, 500), (600, 500)])
    a = Arena(hab, n_agents=2, seed=0)
    a.px[:], a.py[:] = [200.0, 600.0], [500.0, 500.0]
    a.aim[0] = 0.0
    a.camo[:] = FLOOR_LOOK  # painted exactly like open ground
    far = SIGHT * (1.0 - CONCEAL_DROP) + 60.0  # outside the concealed range, inside plain sight
    a.px[1] = a.px[0] + far
    a.vx[1] = a.vy[1] = 0.0
    assert a.observe()[0, 3] < 0.5, "a matched, motionless body is not resolved at conceal range"
    a.vx[1] = 0.25 * MAX_SPEED  # one step of movement is enough to be seen
    assert a.observe()[0, 3] > 0.5, "movement gives a camouflaged body away"
    a.vx[1] = 0.0
    a.px[1] = a.px[0] + far * 0.5  # close enough to resolve even without motion
    assert a.observe()[0, 3] > 0.5, "camouflage shortens the range, it does not grant invisibility"


def test_a_champion_file_from_the_old_observation_width_is_refused_loudly():
    """A genome blob is read by size. If the observation grew, an old file must raise instead of loading a
    half-read genome, which would act on garbage weights with no error anywhere."""
    import pytest

    good = nets.Genome(np.random.default_rng(0)).pack()
    assert nets.Genome.unpack(good).w1.shape == (nets.HID, nets.IN)
    with pytest.raises(ValueError, match="floats, this build needs"):
        nets.Genome.unpack(good[:-3])


def test_a_mixed_policy_list_keeps_the_paint_of_the_rows_that_have_it():
    """A scripted opponent has no genome and therefore no paint. Reading camouflage row by row is what makes
    the mechanic work in `[bot, Camper()]`, where it silently fell back to 'everyone loud' and the paint did
    nothing at all. One round, 380 px: loud is shot, matched and still is not."""
    from arena.env import TICKS, Arena
    from arena.geom import FLOOR_LOOK, Habitat
    from arena.scripted import Camper

    class Statue:
        camo = np.array([1.0, 1.0], np.float32)

        def __call__(self, obs):
            return np.zeros((obs.shape[0], 4), np.float32)

    hab = Habitat(np.zeros((0, 4), np.float32), 1000, 1000, spawns=[(500, 500), (880, 500)])
    statue = Statue()
    a = Arena(hab, n_agents=2, seed=0)
    a.run([statue, Camper()], max_ticks=TICKS)
    assert a.stats["shots"][1::2].sum() > 0, "a loud statue at 380 px is a target"
    statue.camo = FLOOR_LOOK
    a = Arena(hab, n_agents=2, seed=0)
    a.run([statue, Camper()], max_ticks=TICKS)
    assert a.stats["shots"][1::2].sum() == 0, "a matched, motionless statue is not seen at 380 px"


def test_camouflage_mutation_can_cross_the_concealment_cliff(monkeypatch):
    """Concealment is a cliff in mismatch, so a local mutation kernel cannot find it (docs/ARENA.md).

    The gene must therefore be able to jump: with the jump branch disabled a scale-0.001 kernel never
    moves the paint far, and with it enabled a few hundred mutations cross the whole range.
    """
    from arena import nets

    rng = np.random.default_rng(0)
    start = nets.Genome(rng)

    def reach(monkeypatch_jump):
        monkeypatch.setattr(nets, "CAMO_JUMP", monkeypatch_jump)
        return max(float(np.abs(start.mutate(rng, 0.0, 0.001).camo - start.camo).max()) for _ in range(400))

    assert reach(0.0) < 0.02, "a pure nudge kernel moved the paint far, so the cliff could be found by it"
    assert reach(0.1) > 0.5, "400 mutations never crossed the paint range"


def test_a_champion_keeps_its_paint_across_save_and_load(tmp_path):
    """The paint is a gene. A champion that survives a save but loses its colour fights in the wrong
    colours, and the run that produced it can no longer be checked."""
    g = Genome(np.random.default_rng(5))
    g.camo = np.array([0.20, 0.80], np.float32)

    class FakeRun:
        best = (1.0, g, 7)
        fossils: tuple = ()

    evolve.save_champion(FakeRun(), tmp_path / "champ.npz")
    back = evolve.load_champion(tmp_path / "champ.npz")
    assert np.allclose(back.camo, g.camo), "champion came back with a different paint"

    old = tmp_path / "old.npz"
    np.savez_compressed(old, w1=g.w1, g1=g.g1, b1=g.b1, w2=g.w2, g2=g.g2, b2=g.b2, w3=g.w3, b3=g.b3,
                        gen=np.int32(3), fitness=np.float32(0.0))
    assert evolve.load_champion(old).camo is not None, "a file from before the paint was a gene must load"


def test_a_delayed_bot_holds_its_action_between_reactions():
    """`scripted.Delayed` is the measured lever for a hypothesis the ladder falsified: it must still do what
    it says, or the null is not about pacing."""
    bot = scripted.Delayed(scripted.Chaser(), react=4, jitter=0.0)

    def call_with(bearing: float) -> np.ndarray:
        obs = np.zeros((1, env.OBS), np.float32)
        obs[0, 0] = np.sin(bearing)
        obs[0, 1] = np.cos(bearing)
        return bot(obs)

    first = call_with(1.0)
    later = [call_with(-1.0) for _ in range(3)]
    assert np.allclose(later[0], first) and np.allclose(later[2], first), "the action must be held for 4 ticks"
    fresh = call_with(-1.0)
    assert not np.allclose(fresh, first), "and it must change once the delay elapses"


def test_delayed_jitter_stays_inside_the_command_range():
    bot = scripted.Delayed(scripted.Camper(), react=1, jitter=0.5, rng=np.random.default_rng(0))
    obs = np.zeros((32, env.OBS), np.float32)
    obs[:, 0] = np.sin(0.3)
    obs[:, 1] = np.cos(0.3)
    out = bot(obs)
    assert out.shape == (32, 4)
    assert np.abs(out[:, 2]).max() <= 1.0 and np.isfinite(out).all()



def test_maps_are_point_symmetric_so_neither_spawn_is_favoured():
    """Cover mirrored through the centre, spawns already symmetric, zone centred: both sides play the same map.

    Before this the generator dropped uniform blocks wherever they landed, so one spawn's cover was clipped by
    the shrinking zone first and the pair of bodies played different maps.
    """
    for seed in range(6):
        h = geom.Habitat.sample(np.random.default_rng(seed))
        assert len(h.boxes) >= 4
        cx, cy = h.width / 2, h.height / 2
        for box in h.boxes:
            mirror = np.array([2 * cx - box[2], 2 * cy - box[3], 2 * cx - box[0], 2 * cy - box[1]])
            assert any(np.allclose(mirror, other, atol=1e-6) for other in h.boxes), "every box keeps its mirror"


def test_a_map_carries_terrain_zones_a_camouflage_gene_can_match():
    """Two or three palettes per map, none equal to open ground: paint matched to a zone is a local tactic."""
    for seed in range(6):
        h = geom.Habitat.sample(np.random.default_rng(seed))
        zones = {tuple(np.round(look, 3)) for look in h.look}
        assert len(zones) >= 2
        assert tuple(np.round(geom.FLOOR_LOOK, 3)) not in zones


def test_cover_is_pieces_to_play_around_not_one_blob_in_the_middle():
    """At most one box sits near the centre and it is a thin slab; the spawns cannot see each other but can meet."""
    for seed in range(6):
        h = geom.Habitat.sample(np.random.default_rng(seed))
        cx, cy = h.width / 2, h.height / 2
        near = [b for b in h.boxes if abs((b[0] + b[2]) / 2 - cx) < 120 and abs((b[1] + b[3]) / 2 - cy) < 120]
        assert len(near) <= 1, "one slab, not a boxy blob"
        for b in near:
            assert min(b[2] - b[0], b[3] - b[1]) <= 100.0, "the middle box is a thin slab, walkable around"
        assert geom.blocked(*h.spawns[0], *h.spawns[1], h.boxes), "cover breaks the spawn-to-spawn sight line"
        assert geom._playable(h.boxes, h.spawns, h.width, h.height, 26.0), "and both spawns can still reach"


def test_a_corpse_is_hit_at_most_once_per_tick():
    """Two shooters on one body in one tick: the second volley must not deal negative damage or mint
    energy. Only team modes can reach it, which is why the 1v1 evolution never showed it."""
    spawns = np.array([[300.0, 300.0], [300.0, 200.0], [400.0, 300.0], [900.0, 900.0]], np.float32)
    hab = geom.Habitat(np.zeros((0, 4), np.float32), 1000.0, 1000.0, spawns)
    a = Arena(hab, n_agents=4, seed=5, teams=[0, 0, 1, 1])
    a.px[:] = [300.0, 300.0, 400.0, 900.0]  # spawn jitter is not part of this test
    a.py[:] = [300.0, 200.0, 300.0, 900.0]
    a.energy[:] = 100.0
    a.hp[2] = 10.0  # one hit kills, so the second shooter fires into a corpse
    a.aim[:] = [0.0, math.pi / 4, 0.0, 0.0]
    a.step(np.array([[0, 0, 0, 1.0], [0, 0, 0, 1.0], [0, 0, 0, 0], [0, 0, 0, 0]], np.float32))
    assert not a.alive[2] and a.hp[2] <= 0.0
    assert a.stats["damage"].min() >= 0.0, a.stats["damage"]
    assert a.stats["hits"][1] == 0.0  # the second shot found nobody left to hit
    assert a.stats["damage"][0] + a.stats["damage"][1] == 10.0  # only the hp the corpse had left


def test_the_exact_head_fires_only_inside_its_window(tmp_path):
    """The head law is a linear readout of (sin, cos, range, visible). Sharing one gain between the angle
    and the range slack made it fire at 37 deg, so pin the window at three ranges and five angles."""
    from arena import bootstrap

    g = bootstrap.apply_exact_head(Genome(np.random.default_rng(0)))
    ang = np.deg2rad(np.array([0.0, 5.0, 10.0, 20.0, 37.0]))
    rng_n = np.array([0.2, 0.5, 0.8, 1.0])
    obs = np.zeros((ang.size * rng_n.size, env.OBS), np.float32)
    obs[:, 0] = np.tile(np.sin(ang), rng_n.size)
    obs[:, 1] = np.tile(np.cos(ang), rng_n.size)
    obs[:, 2] = np.repeat(rng_n, ang.size)
    obs[:, 3] = 1.0
    fire = g.act(obs)[:, 3].reshape(rng_n.size, ang.size)
    assert fire[:, :2].all(), fire  # 0 and 5 deg fire at every range
    assert not fire[:, 2:].any(), fire  # 10, 20 and 37 deg never do
    assert g.act(np.zeros((1, env.OBS), np.float32))[0, 3] == 0.0  # nothing visible, no shot
    bootstrap.save_genome(g, tmp_path / "c.npz")
    back = evolve.load_champion(tmp_path / "c.npz")
    assert np.allclose(back.ws, g.ws) and (back.ws != 0.0).any()  # the skip row survives the file
    assert np.allclose(back.act(obs), g.act(obs))


def test_the_view_paints_the_genome_it_loads(tmp_path=None):
    """`Arena.run` is what paints bodies; the viewer steps the arena itself, so `_setup` has to do it or
    every bot fights at (1, 1) with its concealment gene ignored."""
    from arena import view

    champ = evolve.Genome(np.random.default_rng(1))
    champ.camo = np.array([0.2, 0.9], np.float32)
    arena, row, _policies, _names = view._setup(champ, "play2v2", "champion", 3)
    assert row == 0
    assert np.allclose(arena.camo[[1, 2, 3]], champ.camo)
