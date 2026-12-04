# The arena: a life simulation with no reward function

A side quest off the ternary-LLM work, and deliberately the same method: a small measurable object, one
number in, one number out. Two bots fight over an energy economy; nothing tells them what to do.

## Why there is no reward

The selection pressure is a physical economy, not a score:

| in | out |
|---|---|
| 1 energy per damage dealt (zero-sum: it comes off the victim) | metabolism 1/s |
| 30 energy per kill, plus whatever the victim still had | 3 per shot fired |
| | 5 per hit taken |

A bot is paid for what it does to the other body and must pay for living in it; there is no income on the
map. That replaces about eight reward weights with four constants, so there is nothing to shape and nothing to tune: an "aggressive" bot is one
that finds the arithmetic in its favour, not one a human decided should be aggressive. Energy is also the
reproduction budget (200 buys a mutated child), so the economy is the whole genetic algorithm.

## Rules of the world

- 1000x1000 arena, axis-aligned cover boxes, 12-unit bodies, 16 cover rays, 700-unit sight, 50 degree
  half-FOV (100 degrees total). Shots are hitscan with spread proportional to speed, so moving is expensive to shoot from.
- 12-second rounds (360 ticks at 30 Hz). Hitscan, not projectiles: travel time is a second thing to tune.
- A zone shrinks from 7 s from 700 to 60 units of radius and drains 6 energy/s outside it. Nothing earns on
  the map any more, so being in the circle is only about not starving while the duel is decided.
- A magazine is 12 rounds and refills one round every 1.5 s (`RELOAD_S`). It used to be 12 for the whole round with no refill, which meant 0.5 s of shooting and nothing left to learn: a stationary aimed shooter landed 0 hits in 5 s because the magazine was gone before the first shot could be aimed. Cells are extra income, not the only ammo, which is what makes the centre worth fighting
  for.

## The first rung has to be solvable

The first evolution was worthless and the reason was physics, not the GA. Spawns sat 820 units apart with a
spine between them and `SIGHT = 700`, so a random genome never saw its enemy: measured **0 visible
agent-ticks in 6 rounds and 0 hits**, fitness was the constant -26.3 for every pairing (`chaser vs camper`,
`wander vs camper` and `camper vs camper` all returned 73.7 / 73.6 energy), and the best fitness stayed flat
for 11 generations while the mean drifted.

Two fixes, both of them world geometry rather than a reward term: spawns now sit 340-560 apart instead of at
the arena's corners, and the first 12 generations run on `Habitat.open_arena` - spawns 300-450 apart with a
clear sight line - before hidden spawns come back. Clear sight makes "turn and shoot" solvable in one
generation; the hidden maps then only have to add the search phase on top of a bot that already fights.
Lesson worth keeping: when a fitness is flat, first check that the policies can *reach* the interaction at
all, in one duel with printed shot counts, before touching the GA.

## The bots

Ternary weights, same trick as the LLM in this repo: `w1` (64x128) and `w2` (64x64) are int8 in {-1,0,1}
with a per-row float scale, and only `w3`/`b3` are float. 12,936 parameters. 227 observation slots: last and
nearest enemy bearing in the body frame, relative velocity, time since seen, 16 cover rays, self state,
absolute position, an 8x8 occupancy grid, a 24-sample vision row (depth, brightness, contrast, enemy flag),
and its own camouflage against the surface under it.

`arena/nets.py::Pack` evaluates a whole generation in one matmul per layer: the arena calls its policy 360
times per round, so per-bot calls are what make an evolution slow.

## Perception: one rule for both sides

Line of sight is the only rule, and it decides everything for the player and the bot alike.

| what | bot gets | player gets |
|---|---|---|
| walls and cover | 16 distances along body-frame rays, up to 700 | the drawn map |
| map memory | fixed 8x8 occupancy grid, absolute coordinates | the whole drawn map |
| an enemy | bearing/range/velocity only while LOS is clear and it is inside the 50 deg half-FOV; after that a last-known bearing that decays | the body is drawn only inside the same 50 deg cone with LOS clear, plus a hollow red ring at its last known spot; the two cone edges are drawn so the player can see where sight stops |
| map income | none: there is none to see | none |

Three leaks were found and closed (all measured, all pinned in `tests/test_arena_env.py`):

- the enemy bearing was filled for EVERY opponent regardless of line of sight, so every bot tracked the
  player through walls while the player saw nothing. Now `arena/env.py::observe` fills slots 0:3 only for
  `seen_now = i[vis]`, and the memory stores the absolute angle rather than a body-frame bearing (a bearing
  saved while facing one way and reused after a turn points at nothing).
- the window drew every body on the map, so the player had the X-ray the bots had just lost.
  `arena/view.py::visible_from` hides a body behind a wall and draws a ring at its last known spot.
- shots DO stop at walls (`arena/env.py::_fire` compares the target distance with a `ray_boxes` hit), which
  is why a camper behind cover fires and hits nothing: measured 13 shots, 0 hits, hp 100/100.
  `Camper` only fires when its observation says the enemy is visible, so a bot that tracks you through a
  wall is tracking, not shooting through it — and after the fix it cannot even track.
- the map seed was fixed at 0, so every launch and every `R` put the camper on the same spot. `--seed -1`
  (the default) now draws a new map and new spawns per start and per restart; pass a number to repeat one.
- sight reached across the whole map on a clear line (the LOS ray was cast to the enemy's distance with no
  cap), so a 800-unit-away enemy was "visible" while the cover rays only reach 700. Both sides now stop at
  `SIGHT`; measured 800 units on open ground: bot 0, player no.
- `Camper` turned only while it already saw a target, so it could never re-acquire one that left its cone.
  It now sweeps at half the turn cap when it has nothing visible and no fresh memory (`obs[6] < 0.5`).

## Evolution

Genetic algorithm over the genomes, selection on energy walked out of the round only:

- **common garden** - every genome is scored on the same four habitats every generation, so a fitness
  difference is a policy difference and never map luck;
- **fossils** - every 25 generations the champion is frozen forever and joins the opponent pool. Without this
  the population can only co-evolve against itself and there is no absolute yardstick for progress;
- **MAP-Elites** - an archive keyed by (shots fired, hits per shot) keeps one champion per behaviour cell so
  a quiet strategy is not deleted by a loud one.

Gates a champion must pass before it is worth watching: beats a random network 90% of rounds, beats
`Chaser` (walk at the enemy, fire close) 65%.

## Files

| file | what |
|---|---|
| `arena/geom.py` | slab ray casts, push-out, habitat sampler with hidden spawns and a connectivity check |
| `arena/env.py` | `Arena`: turn, move, fire, economy, zone, expiry; batched observation for all agents |
| `arena/nets.py` | `Genome` (ternary body) and `Pack` (whole-generation forward) |
| `arena/scripted.py` | `Wander`, `Camper`, `Chaser`, `Random` - the fixed yardsticks |
| `arena/evolve.py` | the GA, fossils, MAP-Elites, gates; `python -m arena.evolve --gens 60` |
| `arena/view.py` | pygame: spectate, or play 1v1 / 2v2 / 2v1 with the same weight set |
| `arena/preflight.py` | six gym self-checks run BEFORE a long evolution (`python -m arena.preflight`) |
| `tests/test_arena_env.py` | 29 tests: rays, push-out, determinism, turn cap, movement, match isolation, economy, zone, starvation, observation, batching, habitat, shard invariance, stall abort |

Speed: one 64-agent arena (32 duels) is 0.9 s for 360 ticks, and a 64-genome generation has gone from
**28.8 s to about 3 s** in the filtering phase and **6.4 s** at the full 360-tick clock, with identical
fitness values. Measured at pop 96, 4 hidden maps, 360 ticks, 2 rounds: **7.39 s serial, 2.98 s at 8
workers, 3.48 s at 10**, every worker count giving the bit-identical mean -52.6352. Past 8 workers the
process-pool pickling costs more than the extra cores buy. What produced that, in order of payoff:

1. `Arena._cast` cast one ray per agent in a python loop: 12,800 tiny `ray_circles` calls a round, 0.62 s of
   4.1 s. It is now one call for the whole volley, `(agents x shots)` in a single broadcast. 4.1 -> 2.1 s.
2. Scoring is a (opponent x map) grid of independent shards over `--workers 8` processes, so the grid shares
   the machine instead of walking it serially. 28.8 -> 7-9 s.
3. All `rounds` of a map ride in ONE arena as further matches, so per-tick numpy overhead is paid once for
   the whole map.
4. Adaptive clock: before gen 25 (`Rules.ramp_gens`) the arena runs 180 ticks and one round per map, because
   a genome that is dead by tick 60 does not need tick 359. This is where the 3 s generations come from.
5. The MAP-Elites cell now reads the shots and hits the generation already recorded. It used to run a
   separate 360-tick arena for every genome: 64 extra rounds a generation, more than the scoring itself.

Three bugs fell out of doing this by measurement: one shared three-cell pool served all 64 duels of a batched
arena (a match's income depended on what its neighbours grabbed); the spawn spread walked duel 63 more than
2,000 px off the map, so most duels started stacked on the wall; and the sharded scorer divided by the
opponent count instead of opponent x maps, inflating fitness 4x and silently rescaling "best ever" at a
curriculum switch. `tests/test_arena_env.py` pins the parallel == serial equality and the per-match cell
isolation.

A fourth, worse one was found by reading the run log rather than the code: `Genome.mutate` returns a
mutated COPY, and the breeder called `child.mutate(...)` without keeping the return, so every child was an
exact clone of its parent. evolve5 reported `best -13.17 mean -16.12` bit-identical from generation 78 to
generation 134 -- the population had not changed at all. `test_breeding_actually_mutates` now pins it (a
mutated genome must differ, and a four-generation run must produce more than one distinct mean fitness).

## Before a long run: preflight and the stall abort

Two hours of CPU once ended in "oopsie, we saved bad fossil", so the gym checks itself before every run
(`arena/preflight.py`, about 5 s; `arena.evolve` refuses to start when any check fails, exit 3):

| check | what it would have caught |
|---|---|
| `movement` | friction above acceleration: every body stood still for 400 generations while the log looked healthy |
| `mutation` | a mutated copy created and dropped: 56 generations of exact clones, printed best bit-identical |
| `finiteness` | an unbounded float head going NaN and poisoning fitness and the archive |
| `spread` | constant fitness (selection reading noise) - measured **19.06** sd over 8 random genomes vs a wanderer |
| `sharding` | the same genome scoring differently under a different shard count - measured difference **0** |
| `champion` | the saved file being the last fossil instead of the best genome |

Note on `spread`: against the camper on an open map all 8 random genomes score exactly -100 (energy 0 minus
the 100 start), so that opponent is a wall and cannot measure fitness spread. The check uses a wanderer.

`--stall-gens N` (default 40, 0 disables) ends a run that has not improved its best for N generations,
writes `{"stalled": ..., "changed_at": ...}` to the JSONL and exits 4. The clock restarts at every
curriculum rung (`open_gens`, `mixed_gens`) and at the clock ramp (`ramp_gens`), because fitness measured
against a short clock on clear-sight maps is not comparable with the full one: the first version of the
guard fired at gen 50 while the full 360-tick clock had only just started. Both are pinned by tests: a stubbed constant fitness
must trip the guard at the expected generation, and a failing gym check must make `main` return 3 without
touching the disk.

## Playing

    python -m arena.view --champ _tmp/arena/champion1.npz --mode spectate
    python -m arena.view --champ _tmp/arena/champion1.npz --mode play1v1
    python -m arena.view --champ _tmp/arena/champion1.npz --mode play2v2

W A S D move in world axes, the mouse aims, left button or space fires, R restarts, F1 cycles the opponent.
One weight set plays every matchup: team size is a property of the arena, not of the network, so 2v1 is the
same bot outnumbered rather than a bot trained for it.

Not built yet, in the order the blueprint asked for: loadouts and grenades, a biosphere that selects maps
instead of bots, and wasm export.

## The economy as fractions of `DAMAGE`, and what each change did

The first economy was written in hand-picked numbers and it selected cell-farmers: over five 70-600
generation runs no learned bot landed a single hit on the camper (`shots` 1-3 a round, `hits` 0). Every
constant below is now a multiple of `DAMAGE`, so one hit is the unit of account and the weights cannot drift
apart as the damage number is changed.

| constant | was | now | why it moved |
|---|---|---|---|
| `SHOT_COST` | 3.0 | `DAMAGE / MAG / 2` = 1.04 | one magazine used to cost 36 and one hit paid 25, so the bot that learned *not* to fire out-eared the bot that learned to fire |
| `SPREAD_FULL` | 0.44 rad | 0.06 rad | a body at 300 px subtends 0.04 rad; 0.44 put a full-speed shot ~76 px away, so no moving bot could ever hit anything, and the aim policy had no gradient to find |
| `HIT_COST` | 5.0 | `DAMAGE` | a hit now moves `DAMAGE` from the body it lands on to the body that fired, so damage is zero-sum and the round cannot be won by scavenging |
| `CELL_ENERGY` | 25.0 | `DAMAGE / 3` = 8.3 | scavenging is income but cannot out-earn the duel it is fought around |

Measured, reference rung of the gym (`_score` over 4 hidden maps, 2 rounds):

| run | population | `SHOT_COST` | `SPREAD_FULL` | `HIT_COST` | `CELL_ENERGY` | shots/round | hits/round |
|---|---|---|---|---|---|---|---|
| champion13 (evolve13, 109 gens) | 96 | 3.0 | 0.44 | 5.0 | 25.0 | 1.4 | 0.0 |
| champion14 (evolve14, 80 gens) | 96 | 1.04 | 0.44 | 5.0 | 25.0 | 11.6 | 0.0 |
| champion15 (evolve15, 70 gens) | 96 | 1.04 | 0.06 | 5.0 | 25.0 | 0.8 | 0.1 |
| champion16 (evolve16, 70 gens) | 96 | 1.04 | 0.06 | 25.0 | 8.3 | 0.0 | 0.0 |

Cheap ammunition made the population fire (1.4 -> 11.6 shots a round) and nothing else: hits stayed at zero,
so the miss cost was not what stopped it. Fixing the spread is what made hits possible at all (0.0 -> 0.1),
and the zero-sum hit cost took `win_vs_camper` off zero for the first time (0.25 at gen 50 of evolve16) but
the champion still fires nothing against the camper in a probe match.

**The bottleneck is the search, not the economy.** `arena/nets.py::Genome.mutate` flips 2% of ternary codes
by a fixed step and nudges the float head by a fixed scale; turning an enemy bearing in slots 0-1 into a
"turn toward it and fire" policy needs a precision this operator does not reach at 96 individuals. The next
change worth trying is an adaptive mutation width on the float head (the classic 1/5 success rule), not
another energy constant.

## Two search changes, and where the population got to

Both are search operators, not reward weights: a child is scored by the same energy it always was.

1. `arena/evolve.py::Rules.head_swap = 0.3` — with that probability a child keeps the body of one tournament
   winner and takes the float head (`w3`, `b3`) of another. The float head is the only part that maps an enemy
   bearing onto a turn and a trigger, so searching it against a body that already survives is a different
   problem from searching both at once. Costs no extra evaluations.
2. `arena/evolve.py` 1/5 success rule — after each generation the mutation widths adapt: `scale` (and on a
   slower schedule `flips`) widens while the generation set a new best and narrows when it did not. This takes
   the two hand-set widths out of the tuning surface, which is the point of the energy economy.

| run | gens | best fitness | mean fitness | gates random | gates camper | gates chaser |
|---|---|---|---|---|---|---|
| champion16 (evolve16) | 70 | 6.5 | −25 | 0.50 | 0.25 | 0.25 |
| champion17 (evolve17, +head_swap) | 90 | 19.9 | −25 | 0.50 | 0.00 | 0.25 |
| champion18 (evolve18, +1/5 rule) | 90 | 28.8 | **+9.9** | **0.75** | 0.25 | 0.25 |

champion18 is the first population that is, on average, energy-positive across a generation (mean +9.9, p90
+15.7 against a −25 to −40 mean in every earlier run), and the first whose champion fires with any regularity
(3-4 shots a round). It still lands no hits on the camper: the camper stands still, so its spread is exactly
zero, and a learned bot has to put four hits into a 24 px body from outside 420 px to win the trade. The
remaining gap is aim precision, and the honest options are more generations on the same operator set (the
best-fitness curve was still rising at gen 90) or a softer first yardstick than a perfect turret.

## Pickups are gone: the only income is what the duel pays

Measured first with a half-and-half world (pickups on even maps, none on odd): champion19, the best energy
scorer in the project (fitness 61.97), fired **0.1 shots a round** against the scripted camper and landed 0
hits. Then the user, watching the same evidence, named the disease: *"Evolution found a way to farm energy -
run to the energy, collect all as fast you can, and you won. they almost never discover shooting... You built
that arena with energy farming."* A pickup is a source of income that does not require an opponent, so any
map with one has a local optimum at collecting rather than fighting, and a zero-sum hit is worth less than a
free cell.

So all map income is removed, and with it every rule that existed to manage it: `CELL_ENERGY`,
`CELL_RESPAWN_S`, the per-match cell arrays and observation slots 100:103 are deleted. A kill now loots
what the victim had (`energy[victim] = 0`, killer gets `KILL_BONUS + loot`), a hit moves exactly one hit's
worth of energy from the victim to the shooter, and damage is zero-sum. `Rules.cells`/`cells_duel` are gone
with them.

## Tactical maps: mirrored cover in terrain zones

The user's report: *"your map gen spawns random boxes in center, sometimes too closely, and it just boxy blob
in the center. Shrinking zone can randomly favour one gene over another, because of that."* Both halves of
that are real in the old generator: it placed one central spine plus uniform blocks wherever they landed, so
the middle was a single lump and the two spawns played different maps. Because the shrinking zone is centred,
one-sided cover lets the zone clip one side's lanes first, and the data then reads a gene as better than it is.

`arena/geom.py::Habitat.sample` now enforces three rules, each pinned by a test:

- **Point symmetry.** Every box brings its reflection through the arena centre (`twin = (2cx - x1, 2cy - y1,
  2cx - x0, 2cy - y0)`), so with centred zone and point-symmetric spawns both bodies play the same map.
  `test_maps_are_point_symmetric_so_neither_spawn_is_favoured`.
- **No central blob.** One thin slab across the spawn axis is allowed at the centre, because uniform blocks
  almost never break the spawn-to-spawn sight line (measured 0 of 64 draws); every other box must keep
  120 units clear of the middle and 40 units of lane from the next one.
  `test_cover_is_pieces_to_play_around_not_one_blob_in_the_middle`.
- **Terrain zones.** Each mirrored pair is painted from `PALETTES` round-robin, so a map carries two or three
  colours. With a single floor colour the camouflage gene was a constant; with zones it is a local tactic.
  `test_a_map_carries_terrain_zones_a_camouflage_gene_can_match`.

The concealment arithmetic the zones buy, from the shipped constants (`CONCEAL_DROP = 0.65`, `SIGHT = 700`),
for a body standing still so `fade = 1`:

| paint | surface | mismatch | conceal | resolved only inside |
|---|---|---|---|---|
| zone 0 (0.22, 0.72) | its own zone | 0.000 | 1.000 | 245 px |
| zone 0 | open floor (0.55, 0.35) | 0.350 | 0.300 | 564 px |
| zone 1 (0.72, 0.30) | its own zone | 0.000 | 1.000 | 245 px |
| zone 1 | open floor | 0.110 | 0.780 | 345 px |
| zone 2 (0.86, 0.55) | its own zone | 0.000 | 1.000 | 245 px |
| zone 2 | open floor | 0.255 | 0.490 | 477 px |

So paint matched to a zone halves the range at which a body can be resolved, and the same paint is a
liability on open ground: the gene now has somewhere to be right and somewhere to be wrong.

## v2 plan (agreed with the user, not built)

Five blocks. Each one is written as a lever, a cost and a way to falsify it, in the same style as the LLM
lane: no block lands without a measured nats-equivalent (here: win-rate or energy) at a known seed noise.

1. **Ballistics and armour.** Velocity drop over distance and impact-angle deflection, `d_eff = d *
   cos(theta)`, fitted as a one-line closed form (the project's own symbolic-regression route
   `bench/discover.py`), not an ODE. Krupp / De Marre penetration against a plate strength, and
   behind-armour blunt trauma: a stopped round still pays `0.5*m*v^2` into backface deformation, which
   staggers aim and drains stamina. Armour plates degrade, so sustained fire on one plate is a plan.
2. **Organ and limb trauma replacing flat HP.** Head/core at 2.5x crit bypassing the vest; torso punc-
   tures raise the passive metabolism drain from 1/s to 2.5/s; leg hits cut max speed ~40%, so a crippled
   bot must limp to cover or spend adrenaline. This makes hit *location* matter, which needs the shot to
   carry a body-part draw (deterministic from the world key, same rule as shot spread).
3. **Sensing and stealth.** A 1x64 ternary Conv1D polar retina over (depth, surface class, frame delta)
   replaces the hand-built visibility booleans; self-chosen camouflage `[brightness, contrast,
   stripe_freq]` read from a pre-round map preview, with optional energy-costly active shifting that only
   works while still; binaural acoustics (bearing, wall-muffled loudness, age) for footsteps, gunshots and
   masking, which is the non-cheaty version of "hearing".
4. **Psyche meters in 0..1.** Fear/suppression with a genetic courage and in-match habituation;
   adrenaline narrowing the field of view while numbing the limp; pain shock adding aim jitter after blunt
   trauma; panic versus trigger discipline; bloodlust for over-chasing wounded targets. These are state,
   not reward: they change the observation, never the score.
5. **Modes and classes.** 5v5 and Capture the Flag on the same fixed 1x64 retina input, plus three or four
   classes (medic, heavy, scout) expressed as different constant bundles rather than different code paths.

Order of work once v1 is settled: (1) hit location + degrading armour, because it needs no new sensing;
(2) the retina, because it changes the observation width and therefore every saved genome; (3) psyche;
(4) classes and CTF, which are mode plumbing on top of a working duel.

## v2 item 3, built: a vision retina and self-chosen camouflage

Built as a low-res **image**, not 24 independent distance readings and not a 1x64 Conv1D. The user's
constraint was "computer vision alike, if that's reasonable", and the cheap version of that is one ROW of
pixels: 24 angular samples across the 100 deg field of view, 4.2 deg apart, with four channels each
(depth/SIGHT, surface brightness, surface contrast, enemy flag). A body 12 px across at 300 px subtends
about one sample, so it appears as a short run of adjacent samples, and a first layer can learn a
silhouette, a corner or a gap. Concatenated at obs 128:224, so every field the bots already used keeps
its slot; the observation went 128 -> 227 wide, and `arena/nets.py` reads `env.OBS` instead of repeating
the literal, so a net cannot be left reading a prefix of the input.

**Camouflage is two genes**, `(brightness, contrast)`, painted on the body. The habitat's boxes and floor
carry their own palette (`geom.FLOOR_LOOK`, random per box), and concealment is
`clip(1 - mean|paint - ground| / 0.5, 0, 1)` while the body stands still, `0` once it moves. Detection
range becomes `SIGHT * (1 - 0.65 * conceal)`, so a matched, motionless body at 380 px is invisible while
the same body is seen at 245 px and any body that walks is seen at 700 px. Motion is the tell on purpose:
nothing on a duel map pays for standing still, so camouflage is an ambush, not a hiding place.

The retina also paints the enemy with **its own** camouflage, which is what makes "read the colour" a
learnable strategy rather than a hidden rule.

Measured, so the mechanic is not decoration:

| what | number |
|---|---|
| a statue 380 px from `Camper` in loud paint | 4.00 shots, 4.00 hits per round |
| the same statue painted the floor palette | **0.00 shots**, 0.00 hits per round |
| `observe()` cost, 16 bodies | 1.615 ms, of which the retina is **19.1%** (0.167 ms walls, 0.141 ms palette) |
| generation time, 24 genomes, filtering phase | 1.6-2.0 s (was 1.6 s) |
| tests | 34 pass; 4 new ones pin the sample run, the conceal range, the mixed-list paint and the loud refusal of an old champion file |

Two silent bugs came out of building it, both fixed and pinned: `run()` read camouflage off the policy
LIST, so in `[bot, Camper()]` the scripted opponent (which has no paint) turned the whole fallback off and
camouflage did nothing at all; and `evolve.main` still asserted `OBS == 128`, which aborted a finished
12-generation run with the champion already saved. The assert now checks the invariant that matters,
`OBS == nets.IN`.

Deliberate shortcuts, each named in the code: only the nearest enemy is drawn in the retina (true in
every duel; upgrade to a per-candidate cast when roles arrive), and there is no frame delta channel (it
would need a per-agent previous frame and a second observation buffer for a signal the depth run already
carries).

## v2 additions I would make: fear with a body, and what it costs to have one

The user's ask: semi-realistic, more "mental", fear that degrades aim, randomness in movement, a way to
cope with fear, and suppression fire as a 5v5 lever. Design rule first, because it is the one that keeps
this from becoming Dwarf Fortress: **an internal meter is only worth its state bits if it decays**. A
meter that saturates is a constant, a constant is not information, and the bot will learn to ignore it.
Every meter below is therefore (a) driven by events in the world, (b) drained by a time constant, and (c)
visible to the bot in its own observation block — never added to the score.

### Fear, and the three things it may do

- **What raises it.** A round passing within `R_SUP` and landing behind cover raises fear by
  `SUP_GAIN` even when nothing is hit (that is suppression fire, and it is why it can pin a bot without
  killing it); a hit taken raises it more; an ally dying raises it most; the zone closing raises it slowly.
- **What drains it.** `f' = -f / tau_f`, `tau_f = (1 + 4*courage) * BREATH_TAU`, where `courage` is a gene
  and `BREATH_TAU` is modulated by the breathing pattern below. Habituation: the same event type counts
  `1/(1 + n_seen)` after the first time, so a bot that survives two flanks stops panicking at the third.
- **Three effects, and only three,** so each one can be measured separately:
  1. **Aim:** `sigma_aim = SIGMA_AIM * (1 + 3f)`, multiplied by a tremble term that peaks at the top of an
     inhale (below). Fear makes aim worse exactly the way it does for a person: a widening cone.
  2. **Movement randomness:** a slow correlated noise term (Ornstein-Uhlenbeck, `rho ~ 0.9`) added to the
     two move outputs. Correlated on purpose: white noise looks like a seizure, OU noise looks like
     hesitation, and it dies out with `f` so a calm bot walks straight.
  3. **Tunnel:** the turn cap and the usable field of view narrow with `f`. High fear means "I cannot look
     behind me", which is what makes a flank a plan rather than a coincidence.

### Breathing: the cope mechanic, and why it is not decoration

The bot gets a breath target `0.3 .. 2.0 Hz` as a fifth output (one more float on an existing head). The
breath phase is a real oscillator in the body state, and it does three jobs at once, which is what makes
it a *decision* instead of a stat:

1. **Fear decay** scales with how well the current breath rate matches `0.1 Hz` (slow, steady, exhaled
   long): a bot that slows down recovers composure faster.
2. **Tremor** is largest at the top of an inhale and smallest at the natural pause after exhale — the
   marksmanship habit of firing on the respiratory pause, encoded as `tremble = A * sin(2*pi*phase)^2`.
3. **Stamina** recovers faster at a high breath rate, and sprinting spends stamina. So fast breathing buys
   legs and costs aim and composure: a genuine trade, not a tuned knob.

This is the "478 breathing" idea in its measurable form: not the technique, just a pattern generator with
a per-minute rate that the bot chooses. There is literature on slow-paced breathing and autonomic
recovery, and on the respiratory pause in shooting; I will read it before quoting any number from it, and
none of the constants above is claimed to come from it.

### Semi-realistic ballistics, kept to closed forms

- **Drop:** `v(d) = v0 * exp(-d/lambda)`, so energy and therefore damage fall as `exp(-2d/lambda)`. One
  constant per weapon, no integrator.
- **Obliquity:** penetration energy scales with `cos^2(theta)` and effective plate thickness with
  `1/cos(theta)`, so armour is beaten as `cos^3(theta)` — the one line that makes "shoot from the side"
  a real tactic.
- **Behind armour:** a stopped round still delivers `(1 - pen/threshold)` of the energy as blunt trauma:
  a stagger (movement input lost for 0.2 s), a fear spike, stamina drain. This is why armour is not a
  binary "immune" and why suppression works on an armoured bot.
- **Degrading plates:** integrity per plate, `-1` per absorbed hit, penetration chance jumps below 40%.
  Sustained fire on one plate becomes a plan.
- **Location:** head / torso / arm / leg drawn deterministically from `(world key, tick, shooter)` — the
  same rule as shot spread, because a random draw inside the physics makes two evaluations of one genome
  disagree and that bug class cost this project a whole day.

### What this buys in 5v5, without touching a reward

Fear enters the observation, so pinning an opponent is worth something to the pinner only if the pinned
bot then misses: the tactic pays through the physics. Suppression + tunnel + obliquity armour give a team
three real plans (pin and flank, break armour from the side, bait into the closing zone) that fall out of
the same constants a duel uses. Classes then change only the constants (heavy = thicker plate, slower;
scout = faster, worse armour; medic = heals bleed at the cost of its own stamina).

### Cost, and the falsifier for each piece

| piece | new state | falsifier |
|---|---|---|
| fear + aim cone | 1 float + decay | win rate vs ancestor moves outside seed noise; if not, null and record it |
| correlated move noise | 2 floats of OU state | a calm bot's path length must not change >2% (it is meant to act only under fear) |
| tunnel (turn/FOV) | 0 extra | a flanker's win rate must rise; if the bot never flanks, the mechanic is inert |
| breath | 1 output + phase | slow-breathing bots must beat fast-breathing bots at equal energy, else it is a stat |
| drop + obliquity + BFD | 2 constants per weapon | side-on armour shots must win more than frontal ones at equal range |
| degrading plates | 1 float per plate | a two-bot pin must beat a one-bot pin on an armoured target |
| location | 0 (deterministic draw) | leg hits must reduce distance travelled per round |

Each piece lands behind a `Rules` flag so a null can be reverted without archaeology, and preflight gains
one check per meter (a meter that never leaves 0, or never decays, fails the check — that is the same
stuck-sensor class as the friction bug that froze every body).

## The first evolution that had camouflage: it did not learn it, and the reason is measurable

160 generations, pop 64, seed 7, log `logs/arena/evolve_retina.log`, champion `_tmp/arena/champion20.npz`.
It stalled at generation 131 (40 generations with no new best, exit 4), best fitness 61.22, gates random
50% / camper 0%. The retina is live, but the result is the same shape as before: **the bottleneck is the
search, not the sensors**. Two numbers say what the search did with the new lever.

The champion's paint moved from the seeded white `(1.00, 1.00)` to **`(0.511, 0.741)`**. The floor palette
is `(0.55, 0.35)`, so brightness converged to within 0.04 of the true value and contrast walked 0.39 the
wrong way, to a value *louder* than the floor it is hiding on. That paint is not a near-miss, it is worth
nothing, and the statue probe measures it (`_tmp/arena/camo_payoff.py`, 24 rounds, statue at 380 px with
the Camper as shooter):

| paint | shots at the statue | hits |
|---|---|---|
| `(1.00, 1.00)` seeded white | 4.00 | 4.00 |
| `(0.55, 0.35)` floor palette | **0.00** | **0.00** |
| `(0.511, 0.741)` champion20 | 4.00 | 4.00 |

The mechanism is arithmetic, not mystery, and the pay-off is a **cliff whose threshold is now measured**
(`_tmp/arena/camo_cliff.py`: a still statue against the Camper, 24 rounds; after the camper's approach the
engagement distance is 416 px):

| paint | mean mismatch | conceal | detection range | shots on the statue |
|---|---|---|---|---|
| `(0.55, 0.35)` floor palette | 0.000 | 1.00 | 245 px | **0.00** |
| brightness off by 0.35, `(0.90, 0.35)` | 0.175 | 0.65 | 404 px | **0.00** |
| contrast off by 0.39, `(0.55, 0.741)` | 0.196 | 0.61 | 429 px | 4.00 |
| champion paint `(0.511, 0.741)` | 0.215 | 0.57 | 441 px | 4.00 |
| brightness off by 0.65, `(1.20, 0.35)` | 0.325 | 0.30 | 563 px | 4.00 |

Detection range is `SIGHT * (1 - 0.65 * conceal)` with `conceal = 1 - mism/0.5`, so the range crosses the
416 px engagement at `conceal = 0.406`, i.e. **mean mismatch 0.19**. Two things follow. First, the champion
missed by 0.025 of mismatch — a quarter of the plateau — not by a hair: an earlier reading of "within 0.03"
was a brightness-only arithmetic slip and is wrong. Second, the pocket is **wide** (any mismatch below 0.19
pays identically) and the champion's own mutation kernel plus `CAMO_JUMP = 0.1` can cross into it easily,
so reachability is no longer the explanation. The real reason camouflage does not evolve is in the
fitness: **being unseen is never paid for**. A body that is not shot saves nothing in this economy unless
it is also doing something that earns, and the statistic that would reward it (shots taken per round) is
not in `_score`. Until a fitness term reads "was I hit", the gene is neutral, and a neutral gene drifts.
That is a design decision, not a bug: it is the user's call whether the arena should pay for stealth
directly or whether being still must be made worth something physically (e.g. no metabolism while still).

### Two plumbing defects behind that verdict, found and fixed

Both were silent and both would have made the question unanswerable rather than wrong:

- `arena/evolve.py::save_champion` wrote the eight weight arrays and nothing else, so **the paint gene was
  dropped on save**. `load_champion` builds `Genome(np.random.default_rng(0))`, whose camo is a fixed
  default, so `champion20.npz` and `champion22.npz` both read back the *same* fake value
  `[0.5107, 0.7410]`. That value is `deterministic default from rng(0)`, not a paint any run produced; the
  identical number across two seeds is the tell. Fixed: `camo=best.camo` is saved and restored when present
  (`tests/test_arena_env.py::test_a_champion_keeps_its_paint_across_save_and_load`, which also pins that a
  file from before the gene existed still loads).
- the run summary `logs/arena/evolve_camojump.jsonl` did not carry the champion's paint either, so the
  160-generation run that had the cliff-crossing mutation kernel (`CAMO_JUMP = 0.1`) **cannot answer "did
  camouflage evolve" in either direction** — the record is gone. Fixed: the final record now contains
  `"camo": [...]`.

### Is the gate reachable? The scripted ladder, measured

The pass condition asks a champion to win 65% against the camper, and a champion has never measured above
25%, so before blaming the search the opponent's own strength has to be a number. Round robin of the four
scripted policies, 12 curriculum-style maps, 360 ticks, scored exactly as `evolve.gates` scores
(`_tmp/arena/gate_check.py`):

| A | B | A wins | energy margin (A−B) |
|---|---|---|---|
| wander | random | 0.42 | +1.9 |
| wander | chaser | 0.25 | −57.9 |
| wander | camper | **0.00** | −52.8 |
| random | chaser | 0.08 | −10.8 |
| random | camper | **0.00** | −19.8 |
| chaser | random | 0.92 | +9.5 |
| chaser | camper | **0.17** | −10.4 |
| camper | random | 1.00 | +20.4 |
| camper | wander | 0.83 | +31.4 |
| camper | chaser | 0.83 | +26.9 |

So the ladder is ordered (wander ≈ random < chaser < camper) and the camper is **not** invincible: the chaser
takes 17% of its rounds. The 65% gate therefore asks for a policy clearly better than the chaser, which is a
real target rather than an impossible one — but it also says the search has to climb two rungs at once
(approach under cover, then aim before firing), and every evolution measured so far has climbed none. The
honest summary stands: the sensor, the economy and the gates are all measured; what is missing is a search
that can find approach-then-aim from a fitness that only counts energy at the end.

### Where the behaviour actually is: nobody closes the distance

The gates demand a win, the ladder says the win requires closing under cover, so the first thing to measure
is whether anything in this world ever closes. Traced against the camper on 6 curriculum maps, 360 ticks,
mean range over the round (`_tmp/arena/approach.py`):

| policy | mean range | share of ticks with the enemy in sight (700 px) | shots per round |
|---|---|---|---|
| random | 537 px | 1.00 | 19.0 |
| chaser | 613 px | 0.70 | 0.0 |
| champion22 (retina + camo build) | 636 px | 0.59 | 6.3 |

Every policy fights at 537-636 px and none of them closes to the 245-441 px band where the camouflage
measurement says concealment starts to pay. That closes the loop on the earlier section: the paint gene is
neutral not because the sensor is wrong or the cliff is unreachable, but because **the approach phase it
belongs to is never entered**. The camper is the reason: it tracks perfectly and has zero spread at any
range, so closing is strictly bad — the fight is decided at long range, in the open, where nothing else the
genome can do matters. Two candidate fixes, both design decisions rather than tuning: give the scripted bots
a reaction delay and a small aim jitter (a bot property, so evolution's job does not change), or make cover
and concealment decisive at long range by raising `CONCEAL_DROP`. Neither is implemented, and the honest
status is: **the world is measured, the fitness is reliable (rho 0.87 across disjoint map sets), the sim is
deterministic (rho 1.00 on a repeat), and the missing piece is a behaviour the current opponents make
irrational to learn.**

### The reaction-delay hypothesis, measured and falsified

The fix suggested by the range trace was to make the scripted bots human: hold their action for a few ticks
and wobble their aim. `scripted.Delayed(policy, react, jitter)` implements exactly that (a 6-tick hold is
0.2 s at 30 Hz), and the ladder was re-measured over 12 curriculum maps, 360 ticks:

| match | instant, no jitter | react 6 ticks, jitter 0.02 rad |
|---|---|---|
| chaser vs camper | 0.33 | **0.17** |
| random vs camper | 0.00 | 0.00 |
| wander vs camper | 0.17 | 0.33 |
| chaser vs wander | 0.75 | 0.75 |
| camper vs random | 1.00 | 1.00 |

Pacing did not help the bot that closes the distance; it hurt it. So the camper's dominance is NOT "instant
tracking"; it is the combination of a stationary target holding a firing line with a spread (0.06 rad) that
is small against a 12 px body at any range. The chaser still wins one duel in three, which is the useful
part of this table: the 65% gate is reachable by a trivial scripted policy, so the gap is the learner's, not
the world's. `Delayed` stays in the module (tested, two tests) as the recorded refutation rather than as a
default: the world was not changed.

### Concealment is unpaid, measured (2026-12-01 17:4x, `arena/probe_conceal.py`)

The question "should the fitness pay for being unseen" has a cheaper answer than a fitness term: hand the
best champion perfect paint and see whether the duel pays it. Same genome, three camo genes, energy walked
out with, 5 map seeds x 4 rounds x 4 maps, paired deltas against the champion's own evolved paint:

| opponent | as-is | matched paint (0.55, 0.35) | mismatched (0.2, 0.8) |
|---|---|---|---|
| random | -41.16 | -43.25 (**d -2.09 +-0.75**) | -42.45 (d -1.29 +-1.14) |
| camper | -46.42 | -47.81 (**d -1.39 +-0.67**) | -46.03 (d +0.39 +-0.60) |
| chaser | -45.48 | -45.53 (d -0.05 +-1.11) | -45.41 (d +0.07 +-1.01) |

Perfect concealment is worth **negative** energy against two of the three opponents. The mechanism is in the
rule, not in the search: `conceal` is nonzero only when `speed < 0.15 * MAX_SPEED`, so the trait pays only to a
body that stands still, and a body that stands still loses the energy economy it was selected on. No fitness
term can push a gene whose payoff is negative when handed out for free -- so "pay for being unseen" is closed
as a design change, and the camo gene stays as a sensor-side feature (the retina can read paint) rather than a
lever. Fixing it would mean concealment that survives movement, which is a different game, not a tuning knob.

## Where the next step lives

Next steps for this lane are items in `docs/PLAN.md` (Part 12), priced in minutes with the question each one
settles. The 2026-12-01 handoff note that used to carry them is deleted; the state it recorded is in the
sections above and in the plan.
