"""Does the conceal trait pay when handed to a bot for free? Same genome, three paints:

- as-is       the champion's evolved camo genes
- matched     camo = the floor palette mean (0.55, 0.35), i.e. concealment everywhere
- mismatched  camo far from every palette

Scored against the scripted bots with `evolve._score`, so the answer is energy walked out with,
the same currency selection uses. If matched paint does not beat as-is, no fitness term can ever
push the camo gene: the gene has no payoff in this geometry.
"""

import argparse
import copy
from pathlib import Path

import numpy as np

from arena import geom
from arena.evolve import _score, load_champion
from arena.scripted import Camper, Chaser, Random

PAINTS = {"matched": (0.55, 0.35), "mismatched": (0.2, 0.8)}


def painted(genome, paint):
    twin = copy.deepcopy(genome)
    twin.camo = np.asarray(paint, np.float32)
    return twin


def _se(x):
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("champ", nargs="?", default="_tmp/arena/champion22.npz")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--maps", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    args = ap.parse_args(argv)

    champ = load_champion(Path(args.champ))
    variants = {"asis": champ} | {name: painted(champ, p) for name, p in PAINTS.items()}
    opponents = {
        "random": Random(np.random.default_rng(21)),
        "camper": Camper(),
        "chaser": Chaser(),
    }
    for oname, opp in opponents.items():
        got = {v: [] for v in variants}
        for seed in args.seeds:
            maps = [geom.Habitat.sample(np.random.default_rng(seed * 10 + i), cover=6) for i in args.maps]
            for vname, bot in variants.items():
                energy, _shots, _hits = _score([bot], opp, maps, rounds=args.rounds, seed0=seed)
                got[vname].append(float(energy[0]))
        base = np.array(got["asis"])
        line = f"vs {oname:8s}"
        for vname in variants:
            e = np.array(got[vname])
            line += f"   {vname} {e.mean():+7.2f} (d {np.mean(e - base):+6.2f} +-{_se(e - base):4.2f})"
        print(line, flush=True)


if __name__ == "__main__":
    main()
