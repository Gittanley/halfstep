"""Checks that must pass BEFORE a long evolution, because every bug that costs hours here is silent.

Each check is one of the failures this project has actually paid for:

- `movement`: friction above acceleration made every body stand still for 400 generations while the log
  looked healthy (a fitness plateau, not an error);
- `mutation`: a mutated COPY was created and dropped, so every child equalled its parent for 56
  generations and the printed best was bit-identical from generation 78 to 134;
- `sharding`: the same genome scored differently depending on how the generation was split across
  processes (shared spawn/cell randomness, arena-wide early stop);
- `finiteness`: an unbounded float head went NaN and poisoned both fitness and the archive;
- `spread`: constant fitness means selection is reading noise, and the run is worthless whatever it prints;
- `champion`: the saved file was the LAST fossil rather than the best genome, so the playable bot was a
  random one (2 h of CPU, then "oopsie, we saved bad fossil").

Usage: `python -m arena.preflight` (about 5 s) -- `arena.evolve` runs it before every long run.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from arena import evolve, geom, scripted
from arena.env import OBS, Arena
from arena.nets import Genome


def _empty_habitat() -> geom.Habitat:
    return geom.Habitat(np.zeros((0, 4)), 1000, 1000, spawns=[[300.0, 500.0], [700.0, 500.0]])


def check_movement() -> tuple[bool, str]:
    """30 ticks of full-ahead input has to carry a body a visible distance, or the physics is dead."""
    arena = Arena(_empty_habitat(), n_agents=2, seed=1)
    acts = np.zeros((2, 4), np.float32)
    acts[:, 0] = 1.0
    start = arena.px.copy()
    for _ in range(30):
        arena.step(acts)
    travelled = float(np.max(np.abs(arena.px - start)))
    return travelled > 50.0, f"travel in 30 ticks {travelled:.1f} px (need > 50)"


def check_mutation(rng: np.random.Generator) -> tuple[bool, str]:
    parent = Genome(rng)
    child = parent.mutate(rng, flips=0.02, scale=0.05)
    moved = int((child.w1 != parent.w1).sum() + (child.w2 != parent.w2).sum())
    return moved > 0, f"{moved} ternary weights changed by one mutation (need > 0)"


def check_finiteness(rng: np.random.Generator) -> tuple[bool, str]:
    pack = Genome(rng)
    obs = rng.normal(0.0, 1.0, (4, OBS)).astype(np.float32)
    out = pack.act(obs)
    return bool(np.isfinite(out).all()), f"forward pass finite: {bool(np.isfinite(out).all())}"


def check_spread(rng: np.random.Generator, workers: int) -> tuple[bool, str]:
    """Random genomes must not all score the same: a constant fitness is a broken measurement, not a result."""
    run = evolve.Run(evolve.Rules(population=8, seed=3), np.random.default_rng(3))
    bots = [Genome(rng) for _ in range(8)]
    # a wanderer, not the camper: on an open map the camper kills all 8 random genomes and they all score
    # exactly -100 (energy 0 - 100), which is a wall, not measurement spread
    opp = scripted.Wander(np.random.default_rng(1))
    fits = evolve._score(bots, opp, run.open_maps[:1], rounds=2)[0]
    spread = float(np.std(fits))
    del workers
    return spread > 0.5, f"fitness sd over 8 random genomes {spread:.2f} (need > 0.5)"


def check_sharding(rng: np.random.Generator, workers: int) -> tuple[bool, str]:
    """One genome, one score: the shard count must not move any number."""
    run = evolve.Run(evolve.Rules(population=8, seed=4), np.random.default_rng(4))
    bots = [Genome(rng) for _ in range(8)]
    serial = evolve._score_generation(bots, [scripted.Camper()], run.open_maps[:1], evolve.Rules(workers=1, rounds=1))[
        0
    ]
    sharded = evolve._score_generation(
        bots, [scripted.Camper()], run.open_maps[:1], evolve.Rules(workers=max(2, workers), rounds=1)
    )[0]
    worst = float(np.abs(serial - sharded).max())
    return worst == 0.0, f"worst serial-vs-sharded difference {worst:.3g} (need exactly 0)"


def check_champion(rng: np.random.Generator) -> tuple[bool, str]:
    """What is written must be what is loaded: the saved champion is the best genome, not the last one bred."""
    run = evolve.Run(evolve.Rules(population=4, seed=6), np.random.default_rng(6))
    best = Genome(rng)
    run.best = (12.5, best, 7)
    run.fossils.append((3, Genome(rng), -50.0))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "champ.npz"
        evolve.save_champion(run, path)
        back = evolve.load_champion(path)
    same = bool(np.array_equal(back.w1, best.w1) and np.array_equal(back.w3, best.w3))
    return same, f"saved champion reloads as the best genome: {same}"


def run(workers: int = 2) -> list[tuple[str, bool, str]]:
    rng = np.random.default_rng(0)
    return [
        ("movement", *check_movement()),
        ("mutation", *check_mutation(rng)),
        ("finiteness", *check_finiteness(rng)),
        ("spread", *check_spread(rng, workers)),
        ("sharding", *check_sharding(rng, workers)),
        ("champion", *check_champion(rng)),
    ]


def main() -> int:
    rows = run()
    for name, ok, detail in rows:
        print(f"{'PASS' if ok else 'FAIL'} {name:11s} {detail}", flush=True)
    bad = [name for name, ok, _ in rows if not ok]
    if bad:
        print(f"VERDICT FAIL: {len(bad)} of {len(rows)} checks failed: {', '.join(bad)}", flush=True)
        return 3
    print(f"VERDICT PASS: {len(rows)} checks", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
