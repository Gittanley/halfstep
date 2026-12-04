# Handoff — arena lane, 2026-12-01 22:3x

Read this first, then `docs/ARENA.md`. Repo `J:/ai code gen/FLOAT_OPS`, branch as left (check `git status`).
Gates at handoff: `python -m ruff check arena tests` clean, `python -m pytest tests/test_arena_env.py -q` 38 passed.

## What the arena is now

Life simulation, no reward shaping: energy is the only budget, and there is **no income on the map** —
everything a body earns it takes off the enemy (`_kill` loots the victim's energy, `KILL_BONUS` added).
Maps are point-symmetric tactical layouts with 3 terrain palettes (`arena/geom.py::PALETTES`,
`Habitat.sample`), a centre slab that breaks the spawn sight line, and mirrored cover pairs.
Retina = 24-sample angular row at obs `128:224`, camo genes at `224:227`, `env.OBS = 227`.

## The problem being worked on

Gates need `random >= 0.90`, `camper >= 0.65`. Evolution does not find shooting.

Measured on `_tmp/arena/champion24.npz` (70 gens, seed 41, 1,345 s):
- fires 19–38 shots/match, **0.00 hits** vs random and camper, 0.75 hits vs chaser (0.04 per shot);
- median aim error at the instant it fires is **37 deg**; only 3–7% of shots are inside 5 deg at 575 px,
  where a body subtends ~1.2 deg;
- holding its own trigger is worth **+27 energy**: the population keeps a policy strictly worse than
  not firing;
- it ends 510–560 px from the centre at ~41 energy, so zone drain (`ZONE_DRAIN 6/s`, `ZONE_R (700, 60)`)
  is the other loss.

## Bootstrap (new, `arena/bootstrap.py`)

Teacher imitation, then quantisation into the same ternary `Genome` object the arena mutates.
`Teacher` is a label source only — nothing in the economy rewards agreeing with it.

- `python -m arena.bootstrap --games 24 --steps 1500 --exact-head --eval-gates`
- Result: gates **random 1.00, camper 0.75, chaser 0.75** (passes) — but it wins by **taking the centre**
  (energy 80, end distance ~190 px), and fires **0 shots**. Aim is still unproven.
- `FIRE_COS 0.995`, `FIRE_RANGE 0.80`, `TRIGGER_GAIN 200`, `TURN_FULL 0.35`, `SWEEP_TURN 0.6`,
  `BODY 1.2`, `NEAR 0.12`.

### fp32 head laws (user authorised fp32/16 "where needed")

The ternary body cannot hold a continuous bearing→turn map (fitted turn survived quantisation at sign
agreement 0.29) nor a narrow fire window (fitted trigger fired 19 times a match where the teacher fires
0.2). Both exact laws therefore live in the fp32 skip row `ws`:

- turn: `ws[2] = (1/TURN_FULL, 0, 0, 0)`, `w3[2] = 0`, `b3[2] = 0` → `turn = clip(sin(bearing)/0.35)`
- trigger: `ws[3] = (0, gain, -gain*FIRE_RANGE, 1)`, `b3[3] = -gain*FIRE_COS + gain*FIRE_RANGE`,
  `w3[3] = 0` → positive only inside `cos(bearing) > 0.995` and inside 0.8*SIGHT

## Bugs found this session

1. **`ws` was never saved or loaded.** `save_champion` wrote 9 arrays, `load_champion` read 8: every
   champion fought with `ws = 0`, i.e. no bearing readout at all. Fixed in `arena/evolve.py` (both
   sides, with an `if k in z.files` guard so pre-fix champions still load).
2. **Zero visible ticks.** With a 100 deg FOV a body that does not sweep never sees anything: 8 games
   produced 0 visible observations for the teacher even when the nearest approach was 107 px (the
   opponent was 136 deg off-axis and a box blocked LOS at 13.7 px). Teacher now sweeps when nothing is
   known. Engagement is still rare → the next step is synthetic harvesting (below), not longer games.
3. **`a.stats["shots"]` and `["hits"]` are per-agent arrays.** `int(np.sum(...))` measures BOTH bodies:
   champion_imit was reported as firing 19 shots/match when those were the opponent's. Use `[0::2]`.

## Next step (start here)

1. Harvest observations instead of waiting for meetings: place both bodies at controlled geometry
   (random angle, distance 100–700, random aim), call the real `Arena.observe()` for the label row.
   That gives dense coverage of the aim/trigger laws at trivial cost. Refit, re-quantise, re-measure
   `hits/match` and `hit/shot` with `_tmp/arena/diag.py` and `_tmp/arena/aimerr.py` (both fixed to
   index `[0::2]`).
2. `arena/evolve.py` has **no `--seed-genome` flag**. Add one (load `champion_imit.npz`, put it in the
   first generation and the fossil pool) so evolution starts from the bootstrapped policy and can leave
   it; then judge gates.
3. Only after a genome actually lands hits: `docs/ARENA.md` gets the measured row, and the camo payoff
   question ("being unseen is never paid for") is reopened on real duels.

## Diagnostics kept (throwaway, `_tmp/arena/`)

`diag.py` (shots/hits/energy/end distance vs random, camper, chaser), `aimerr.py` (aim error at the fire
instant), `nofire.py` (same champion with the trigger forced to 0), `dbg_seen.py` (visible ticks and
nearest approach), `dbg_vis.py` (rel angle, LOS, concealment at the closest tick), `probe_trig.py`
(trigger distribution and `ws` contents of a saved champion), `dbg_collect.py` (label class balance).

## Open objectives carried from before this lane

GPU ids 186 (MIDI), 181 (WRT 30k), 177 (audio S2) still need judging into MEASURED/LINEUP; the enwik8
100 MB windowed ratio belongs in `docs/LINEUP.md` plus one `--exact` 100 kB decodable number; the alibi
hero artifact (29,377,536 params) needs the user's word to ship; 20 deferred papers wait until after
03:00; the repo stays private.

## Lanes at 2026-12-01 23:0x (asked: GPU queue, CPU work, what next)

**GPU: idle.** `nvidia-smi` 0%, 389 MiB. `python -m tools.sched status` has **nothing running and nothing
queued** — the queue drained. All 144 done entries; 4 failed with `att 0` (never retried): 138
method_screen "interrupted at unknown", 144 train, 167 method_screen, 182 mnist. Each needs either
`python -m tools.sched rm <id>` or a requeue with a fixed command — do not just leave them.

**CPU: one job.** The enwik8 100 MB windowed archive (`zoo.byte_lm_archive`, pids 11864 + child 16156),
log `logs/enwik8_100mb2.log`, ~35,000,000 of 100,000,000 bytes at 3,856 B/s, **ETA ~4.7 h**. This is the
ratio that goes into `docs/LINEUP.md`; do not kill it.

**Done but unjudged (numbers already in their logs).** 184 C3 converged reference 3000-step pair: ternary
**4.8069** vs fp32 **5.5321**, paired **+0.7252, se 0.0358**; fp32 plateaus (`train_last` 5.40 vs 4.16 at
3000; a 900-step check gives fp32 5.7498 vs base 5.3649). 186 MIDI 532M-token corpus: held-out
**1.3696 bits/token**, still **+1.82 worse than the order-2 Markov bar (3.191)**. 181 audio S2: held-out
1.733 bits/sample. 187/188 CIFAR roofs: ternary 58.43% @ 349 KiB, fp32 59.46% @ 3,857 KiB.

**Open question before you write the C3 verdict:** the fp32 arm trains at the rung's own lr and stalls,
so +0.7252 may be an lr artefact rather than a ternary advantage. The check that would settle it (fp32 at
1.5e-3 / 6e-3 / 1.5e-2, 900 steps each, ~15 min total) was started and killed by the user, so it is
**unmeasured** — either run it or write the row with that caveat. Do not report +0.7252 as a law yet.
