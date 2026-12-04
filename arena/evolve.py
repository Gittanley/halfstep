"""Genetic algorithm over genomes, with selection pressure from the arena's energy economy only.

There is no reward function here. A bot's fitness is the energy it walks out of the round with: energy
comes from the world (hitting an enemy returns the damage dealt, a kill returns 30, a scavenged cell
returns 25) and drains into metabolism, each shot and each hit taken. Anything the evolution wants, it has
to buy with energy, which is why nothing is shaped.

Three mechanisms keep it from collapsing into "the best bot of generation 12":

- a common garden: every genome in a generation is scored on the same four habitats, so fitness difference
  is policy difference and never map luck;
- fossils: every 25 generations the champion is frozen forever and joins the opponent pool, giving an
  absolute yardstick that co-evolution alone cannot provide;
- MAP-Elites: an archive keyed by behaviour (aggression, engagement distance) keeps one champion per
  behaviour cell, so a silent strategy is not deleted by a loud one.

Usage:
    python -m arena.evolve --gens 60 --pop 64 --out logs/arena/run1.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from arena import geom, nets
from arena.env import ENERGY_START, OBS, Arena
from arena.nets import Genome, Pack
from arena.scripted import Camper, Chaser, Random, Wander

TICK_CAP = 360


@dataclass
class Rules:
    population: int = 64
    generations: int = 60
    rounds: int = 2  # rounds per habitat per genome, set from rounds_early / rounds_full each generation
    habitats: tuple[int, ...] = (1, 2, 3, 4)
    elite: int = 4
    tournament: int = 3
    crossover_share: float = 0.4
    head_swap: float = 0.3
    archive_share: float = 0.15  # share of the bred population drawn from the MAP-Elites archive
    flips: float = 0.02
    scale: float = 0.05
    fossil_every: int = 25
    workers: int = 4  # processes for one generation's scoring
    ticks: int = 360  # set from ticks_early / the full clock each generation
    rounds_full: int = 2
    ticks_early: int = 180  # a shorter clock before gen `ramp_gens`: poor genomes are gone after 6 s anyway
    rounds_early: int = 1
    ramp_gens: int = 25
    dummy_gens: int = 15  # generations during which the opponent pool is scripted only
    open_gens: int = 12  # generations on the clear-sight curriculum map before hidden spawns
    mixed_gens: int = 40  # ... and before the hidden maps get their own generation
    open_habitats: tuple[int, ...] = (101, 102)
    stall_gens: int = 40  # generations without a new best before the run gives up (0 disables)
    seed: int = 0


@dataclass
class Run:
    rules: Rules
    rng: np.random.Generator
    maps: list[geom.Habitat] = field(default_factory=list)
    open_maps: list[geom.Habitat] = field(default_factory=list)
    fossils: list[tuple[int, Genome, float]] = field(default_factory=list)
    archive: dict[tuple[int, int], tuple[Genome, float, int]] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    # the best genome seen so far, not the last fossil: the saved champion used to be whatever generation
    # 399 happened to hold, so `gates` scored 0.0 against an opponent the log had just beaten 1.0
    best: tuple[float, Genome, int] | None = None
    stalled: int | None = None  # the generation the stall abort fired at, if it did

    def __post_init__(self):
        r = self.rules
        self.maps = [geom.Habitat.sample(np.random.default_rng(s), cover=6) for s in r.habitats]
        self.open_maps = [geom.Habitat.open_arena(np.random.default_rng(s)) for s in r.open_habitats]


class Match:
    """One arena's policy: the bots' weights ride in one Pack, the opponent is either a Pack of copies or a
    scripted function. The arena calls one callable per tick, so a mixed game stays two forward passes."""

    def __init__(self, bots: list[Genome], opponent, bot_team: int = 0, rounds: int = 1):
        """`rounds` copies of the same duel live in one Arena (rows 2i, 2i+1 of each round) and the sides
        swap every round, so no spawn is favoured. One arena for every round is half the per-tick numpy
        overhead of one arena per round."""
        n = len(bots)
        rows = np.arange(2 * n * rounds).reshape(rounds, 2 * n)
        self.bot_rows = np.concatenate([rows[k][(bot_team + k) % 2 :: 2] for k in range(rounds)])
        self.opp_rows = np.concatenate([rows[k][(bot_team + k + 1) % 2 :: 2] for k in range(rounds)])
        self.bots = Pack(list(bots) * rounds)  # one copy per round, in bot_rows order
        self.opp = Pack([opponent] * (n * rounds)) if isinstance(opponent, Genome) else opponent
        # paint per agent row: the arena needs it before the first tick, and only the caller knows the
        # scatter, so it travels with the Match instead of being looked up per row
        paint = np.tile(np.array([1.0, 1.0], np.float32), (2 * n * rounds, 1))
        paint[self.bot_rows] = np.tile(np.stack([b.camo for b in bots]), (rounds, 1))
        if isinstance(opponent, Genome):
            paint[self.opp_rows] = opponent.camo
        self.camo = paint

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        out = np.zeros((obs.shape[0], 4), np.float32)
        out[self.bot_rows] = self.bots(obs[self.bot_rows])
        out[self.opp_rows] = np.asarray(self.opp(obs[self.opp_rows]), np.float32).reshape(len(self.opp_rows), 4)
        return out


def _score(
    bots: list[Genome],
    opponent,
    maps: list[geom.Habitat],
    rounds: int = 2,
    seed0: int = 0,
    max_ticks: int = TICK_CAP,
    index: np.ndarray | None = None,
) -> np.ndarray:
    """Mean energy a bot walks out with, alternating sides so neither spawn is favoured.

    `index` names each bot in the whole population; the spawn jitter of its duel follows that name, so a
    genome's score is the same whether the generation ran in one shard or twelve.

    All bots of one game sit in a single Arena (agents 2i and 2i+1 are one match), every round of a map
    rides in that same arena as further matches, and their weights ride in one Pack, so a whole map is one
    forward pass per tick regardless of how many bots are in it.
    """
    n = len(bots)
    idx = np.arange(n, dtype=np.int64) if index is None else np.asarray(index, np.int64)
    keys = np.tile(idx * 4, rounds) + np.repeat(np.arange(rounds), n)  # group r*n+s belongs to bot s
    total = np.zeros(n)
    shots = np.zeros(n)
    hits = np.zeros(n)
    for hi, hab in enumerate(maps):
        # A deterministic game seed is the common garden applied to the spawns too: with a random seed per
        # game the same genome scored -23.2 one generation and -33.7 the next, and selection was reading
        # spawn luck. Same maps, same spawns, same maps, every generation.
        arena = Arena(hab, n_agents=2 * n * rounds, seed=seed0 + hi * 977 + 5, world_keys=keys)
        arena.run(Match(bots, opponent, rounds=rounds), max_ticks=max_ticks)
        e = arena.energy.reshape(rounds, 2 * n).copy()
        e[~arena.alive.reshape(rounds, 2 * n)] = 0.0
        gain = e - ENERGY_START
        picks = [gain[k][k % 2 :: 2] for k in range(rounds)]
        total += np.mean(picks, axis=0)
        shots += np.mean([arena.stats["shots"].reshape(rounds, 2 * n)[k][k % 2 :: 2] for k in range(rounds)], axis=0)
        hits += np.mean([arena.stats["hits"].reshape(rounds, 2 * n)[k][k % 2 :: 2] for k in range(rounds)], axis=0)
    return total / len(maps), shots / len(maps), hits / len(maps)


def _score_generation(pop: list[Genome], pool: list, maps: list[geom.Habitat], rules: Rules) -> np.ndarray:
    """Mean energy per genome against the whole opponent pool, shared out over `rules.workers` processes.

    The (opponent x map) grid is independent work, and so is any slice of the population: fitness is a
    per-genome quantity, so splitting the 96 genomes into chunks turns 4 shards (one per map) into 12 and
    actually fills the cores. Every shard keeps the same game seed, so a genome's score does not depend on
    how the work was divided.
    """
    # no income on the map: every map is a duel map, and the only energy a body ends with is what it took
    # off the other one. With cells the population farmed instead of firing (champion19: 0.1 shots a round).
    base = [(opp, hi, hab) for opp in pool for hi, hab in enumerate(maps)]
    chunks = max(1, min(len(pop), math.ceil(rules.workers / len(base))))
    step = math.ceil(len(pop) / chunks)
    tasks = [
        (pop[start : start + step], opp, [hab], rules.rounds, hi * 977, rules.ticks, start)
        for opp, hi, hab in base
        for start in range(0, len(pop), step)
    ]
    if rules.workers > 1 and len(tasks) > 1:
        from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415 -- only paid when it is used

        with ProcessPoolExecutor(max_workers=min(rules.workers, len(tasks))) as ex:
            parts = list(ex.map(_score_task, tasks))
    else:
        parts = [_score_task(t) for t in tasks]
    sums = [np.zeros(len(pop)) for _ in range(3)]
    for task, part in zip(tasks, parts, strict=True):
        start = task[6]
        for k in range(3):
            # `+=`: the (opponent x map) grid writes the SAME genome slice once per map, and an
            # assignment let the last map overwrite the other three (a 4x fitness error, silently)
            sums[k][start : start + len(part[k])] += part[k]
    scale = 1.0 / (len(pool) * len(maps))  # each shard was ONE slice of ONE map of a pool entry
    return tuple(s * scale for s in sums)


def _score_task(task: tuple) -> tuple:
    """One shard of a generation's scoring: (bots, opponent, maps, rounds, seed0, ticks, start).
    Module level so that a process pool can pickle it (the closure/scoring split is what lets 10 cores
    share a generation)."""
    bots, opponent, maps, rounds, seed0, max_ticks, start = task
    index = np.arange(start, start + len(bots), dtype=np.int64)
    return _score(bots, opponent, maps, rounds=rounds, seed0=seed0, max_ticks=max_ticks, index=index)


def _win_rate(bot: Genome, opponent, run: Run) -> float:
    wins = 0
    n = 0
    for hi, hab in enumerate(run.maps):
        arena = Arena(hab, n_agents=2, seed=hi * 977 + 5)
        arena.run(Match([bot], opponent), max_ticks=TICK_CAP)
        e = arena.energy.copy()
        e[~arena.alive] = 0.0
        wins += int(e[0] > e[1])
        n += 1
    return wins / n


def _behaviour(shots: float, hits: float) -> tuple[int, int]:
    """(aggression, engagement) bucket: shots fired and the share of them that landed. Behaviour, not
    score -- that is what makes the archive diverse. It reads the shots and hits the generation already
    recorded; a separate arena per genome cost 64 extra rounds a generation, more than the scoring run."""
    aggression = int(np.clip(shots // 3, 0, 5))
    engage = float(hits) / max(shots, 1.0)  # fraction of shots that landed
    return aggression, int(np.clip(engage * 6, 0, 5))


def _tournament(rng: np.random.Generator, fits: np.ndarray, k: int) -> int:
    picks = rng.integers(0, len(fits), k)
    return int(picks[np.argmax(fits[picks])])


def evolve(rules: Rules, out: Path | None = None, save: Path | None = None) -> Run:  # noqa: PLR0912, PLR0915
    run = Run(rules, np.random.default_rng(rules.seed))
    pop = []
    for i in range(rules.population):
        g = Genome(run.rng)
        g.tag = f"g0-{i}"
        pop.append(g)
    scripted = [Wander(np.random.default_rng(11)), Camper(), Random(np.random.default_rng(12))]
    best_ever: tuple[float, Genome] = (-1e9, pop[0])
    rung, changed_at = -1, 0  # the yardstick changes at open_gens / mixed_gens / ramp_gens

    for gen in range(rules.generations):
        t0 = time.time()
        if gen < rules.dummy_gens or not run.fossils:
            pool = scripted
        else:
            pool = [f[1] for f in run.fossils[-3:]] + scripted[:2]
        # Three rungs, because the jump from clear sight to hidden spawns is a jump from "shoot" to "search
        # and shoot": at gen 12 the best fitness fell from -16.4 straight to a plateau and stopped moving for
        # the next 4 generations. Mixed keeps a solvable arena in the pool while hidden maps are added.
        if gen < rules.open_gens:
            curriculum, now = run.open_maps, 0
        elif gen < rules.mixed_gens:
            curriculum, now = [*run.open_maps, *run.maps[:2]], 1
        else:
            curriculum, now = run.maps, 2
        # A short clock with one round per map while the population is still random: a genome that is dead
        # by tick 60 does not need tick 359, and 180 ticks x 1 round is 4x cheaper than 360 x 2.
        early = gen < rules.ramp_gens
        rules.ticks = rules.ticks_early if early else TICK_CAP
        rules.rounds = rules.rounds_early if early else rules.rounds_full
        # a rung or clock change moves the yardstick, so fitness from before it is not comparable and the
        # stall clock restarts: without this the guard fired at gen 50 while the full clock had only just begun
        if now != rung or gen == rules.ramp_gens:
            rung, changed_at = now, gen
        fits, shots, hits = _score_generation(pop, pool, curriculum, rules)
        fits = np.nan_to_num(fits, nan=-1e6)  # a NaN genome must lose, not sort to the top

        order = np.argsort(-fits)
        improved = bool(fits[order[0]] > best_ever[0])
        if improved:
            best_ever = (float(fits[order[0]]), pop[order[0]])
            run.best = (best_ever[0], pop[order[0]], gen)
        # the 1/5 success rule: widen the mutation while the population keeps finding better bodies, narrow it
        # when it stalls. This takes the two hand-set widths (flips, scale) out of the tuning surface.
        rules.scale = float(np.clip(rules.scale * (1.2 if improved else 0.85), 0.005, 0.3))
        rules.flips = float(np.clip(rules.flips * (1.1 if improved else 0.93), 0.002, 0.10))

        # MAP-Elites: keep the best genome per behaviour cell, forever
        for g, f, sh, hi_ in zip(pop, fits, shots, hits, strict=True):
            cell = _behaviour(sh, hi_)
            if cell not in run.archive or f > run.archive[cell][1]:
                run.archive[cell] = (g, float(f), gen)

        if gen % rules.fossil_every == rules.fossil_every - 1:
            run.fossils.append((gen, pop[order[0]], float(fits[order[0]])))
            if save is not None and run.best is not None:
                save_champion(run, save)  # a playable, always-improving file while the run is still going

        rec = {
            "gen": gen,
            "best": round(float(fits[order[0]]), 2),
            "mean": round(float(fits.mean()), 2),
            "p90": round(float(np.percentile(fits, 90)), 2),
            "pool": [type(o).__name__ if not isinstance(o, Genome) else "fossil" for o in pool],
            "archive": len(run.archive),
            "secs": round(time.time() - t0, 1),
        }
        if gen % 5 == 0 or gen == rules.generations - 1:
            champ = run.best[1] if run.best else pop[order[0]]
            rec["win_vs_camper"] = round(_win_rate(champ, Camper(), run), 2)
            rec["win_vs_chaser"] = round(_win_rate(champ, Chaser(), run), 2)
        run.history.append(rec)
        if out is not None:
            _append(out, rec)
        print(json.dumps(rec), flush=True)

        # A stalled run is dead weight: the mutation-result bug printed the same best for 56 generations, and
        # 400 generations of a standing-still population ran to completion looking healthy. Stop and say so.
        if rules.stall_gens and run.best is not None and gen - max(run.best[2], changed_at) >= rules.stall_gens:
            run.stalled = gen
            stall = {"stalled": gen, "last_best_gen": run.best[2], "changed_at": changed_at}
            stall["best"] = round(run.best[0], 2)
            if out is not None:
                _append(out, stall)
            print(json.dumps(stall), flush=True)
            break

        # breed: elites survive untouched, the rest are tournaments + crossover + mutation
        nxt = [pop[i] for i in order[: rules.elite]]
        while len(nxt) < rules.population:
            if run.archive and run.rng.random() < rules.archive_share:
                # MAP-Elites was bookkeeping: the best genome of every behaviour cell was kept forever and
                # never bred again, so the archive could not seed the population it exists to protect. A
                # cell's champion is the only evidence of how to behave that way, so it is worth a parent slot.
                a = run.archive[list(run.archive)[int(run.rng.integers(0, len(run.archive)))]][0]
            else:
                a = pop[_tournament(run.rng, fits, rules.tournament)]
            if run.rng.random() < rules.crossover_share:
                b = pop[_tournament(run.rng, fits, rules.tournament)]
                child = Genome.crossover(a, b, run.rng)
            elif run.rng.random() < rules.head_swap:
                # the float head is the only part that maps an enemy bearing onto a turn and a trigger, so
                # searching it against a body that already survives is a different problem from searching both
                # at once: body from a, aim from b. No extra evaluations, the child is scored like any other.
                b = pop[_tournament(run.rng, fits, rules.tournament)]
                child = a.copy()
                child.w3, child.b3 = b.w3.copy(), b.b3.copy()
            else:
                child = a.copy()
            child = child.mutate(run.rng, flips=rules.flips, scale=rules.scale)  # copy in, copy out
            child.tag = f"g{gen + 1}-{len(nxt)}"
            nxt.append(child)
        pop = nxt

    if best_ever[1] not in [f[1] for f in run.fossils]:
        run.fossils.append((rules.generations, best_ever[1], best_ever[0]))
    return run


def _append(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def save_champion(run: Run, path: Path) -> None:
    fit, best, gens = run.best if run.best else run.fossils[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        w1=best.w1,
        g1=best.g1,
        b1=best.b1,
        w2=best.w2,
        g2=best.g2,
        b2=best.b2,
        w3=best.w3,
        ws=best.ws,
        b3=best.b3,
        camo=best.camo,  # the paint is a gene; a champion loaded without it fights in the wrong colours
        gen=np.int32(gens),
        fitness=np.float32(fit),
    )


def load_champion(path: Path) -> Genome:
    z = np.load(path)
    g = Genome(np.random.default_rng(0))
    for k in ("w1", "g1", "b1", "w2", "g2", "b2", "w3", "ws", "b3"):
        if k in z.files:  # champions saved before the skip row was written keep the zero row they fought with
            setattr(g, k, z[k])
    if "camo" in z.files:  # files saved before the paint was a gene carry no colour
        g.camo = z["camo"]
    g.tag = f"champ{int(z['gen'])}"
    return g


def gates(champ: Genome, run: Run) -> dict[str, float]:
    """Win rates. `ancestor` (the first fossil) is the pass/fail yardstick: the scripted bots are not a
    fair test, since the camper never misses and no genome measured here has ever landed a hit on it."""
    pool = [("random", Random(np.random.default_rng(21))), ("camper", Camper()), ("chaser", Chaser())]
    if run.fossils:
        pool.append(("ancestor", run.fossils[0][1]))
    if len(run.fossils) > 1:
        pool.append(("prev", run.fossils[-1][1]))
    out = {}
    for name, bot in pool:
        wins = n = 0
        for hi, hab in enumerate(run.maps):
            arena = Arena(hab, n_agents=2, seed=hi * 977 + 5)
            arena.run(Match([champ], bot), max_ticks=TICK_CAP)
            e = arena.energy.copy()
            e[~arena.alive] = 0.0
            wins += int(e[0] > e[1])
            n += 1
        out[name] = wins / n
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="evolve arena bots from the energy economy alone")
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4, help="processes for one generation's scoring")
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/arena/evolve.jsonl")
    ap.add_argument("--save", default="_tmp/arena/champion.npz")
    ap.add_argument(
        "--stall-gens",
        type=int,
        default=40,
        help="generations without a new best before the run stops (0 keeps going forever)",
    )
    ap.add_argument("--no-preflight", action="store_true", help="skip the gym self-check (not advisable)")
    args = ap.parse_args(argv)

    if not args.no_preflight:
        from arena import preflight  # noqa: PLC0415 -- arena.preflight imports this module

        bad = [f"{name}: {detail}" for name, ok, detail in preflight.run(args.workers) if not ok]
        if bad:
            print("preflight FAILED, refusing to spend hours on a broken gym:", flush=True)
            for line in bad:
                print("  " + line, flush=True)
            return 3
        print("preflight: gym checks pass", flush=True)

    rules = Rules(
        population=args.pop,
        generations=args.gens,
        seed=args.seed,
        workers=args.workers,
        stall_gens=args.stall_gens,
    )
    t0 = time.time()
    run = evolve(rules, Path(args.out), Path(args.save))
    champ = run.best[1] if run.best else run.fossils[-1][1]
    save_champion(run, Path(args.save))
    g = gates(champ, run)
    rec = {
        "final": g,
        "best_fitness": round(run.best[0], 2) if run.best else None,
        # the paint is a gene with a cliff-shaped payoff; without it in the log "did camouflage evolve" is
        # unanswerable after the run ends
        "camo": [round(float(v), 3) for v in champ.camo],
        "archive": len(run.archive),
        "secs": round(time.time() - t0, 1),
    }
    _append(Path(args.out), rec)
    print(json.dumps(rec), flush=True)
    print(f"gates: random {g['random']:.0%} (need 90%), camper {g['camper']:.0%} (need 65%)", flush=True)
    print(f"champion -> {args.save}", flush=True)
    if run.stalled is not None:
        print(f"STALLED at gen {run.stalled}: no new best for {run.stalled - run.best[2]} generations", flush=True)
        return 4
    # the net reads the observation by width, so the invariant that matters is that they agree; the old
    # `OBS == 128` literal aborted a finished run the moment the retina was appended
    assert OBS == nets.IN, f"observation is {OBS} wide, the net reads {nets.IN}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
