# HANDOFF -- state at 2026-11-27 00:05, written for a fresh session

Repo `J:/ai code gen/FLOAT_OPS`, working tree clean, HEAD `469901e`. Read `AGENTS.md` first, then
`docs/INDEX.md` -> `docs/SKELETON.md` -> one offset read. Standing rules that cost real time to learn:
one GPU job at a time, quote a run's cost in minutes before launching, dry-run a new arm for 20 steps
first, `encoding="utf-8"` on every read/write, no unasked runs, no emoji, ASCII docs, and a run's
numbers go into `docs/MEASURED.md` + `NOTES.md` with a command that reproduces them.

## Goal, unchanged
Minmax a small-LLM stack on speed / nats / training VRAM / artifact bytes on a 4 GB GTX 1650 SUPER
(TU116, cc 7.5, NO tensor cores). End state (m03033) a <=1B English-only model that scores on
benchmarks; do not publish yet (m09546). Shipped artifact stays `model_ref_codes.npz` 7.451 MiB =
512-batch protocol 1.5050 nats = 0.5159 BPB. The user has not decided between shipped / free scale
refit 1.4845 (`_tmp/w15.npz`) / rank-2 delta 1.4802 (`model_ref_delta_r2.npz`), and the shipped name
must not be overwritten unasked. Latest standing directive (m18512): derive as many closed forms as
possible, then build a "MegaAlgo" that improves every axis (PLAN Part X); for ternary, measure the
training process itself rather than trying new architectures.

## RUNNING RIGHT NOW -- do not launch a second GPU job
One chain of sequential bash watchers in `_tmp/`, each waiting on the previous `*_done` marker. The
GPU is at 99% / 2767 MiB and the process is `_tmp/a_ref.sh`:

1. `_tmp/a_ref.sh` -- `bench.rule_screen --rules grad --grad-c 0.1119 --rung reference --steps 2930
   --boundary 0.5 0.95 --boundary-s 0.05 --seeds 1 --train data/shards_full` -> `logs/a_ref.json`,
   marker `_tmp/a_ref_done`. Three arms at ~1395 s each; started ~22:52, so done ~00:40.
   FIRST ARM ALREADY LANDED AND IT IS A RESULT: `logs/a_ref.log` printed
   `grad val 10.0641 (mean of 1) 1395 s/arm` -- the `a=0.95` boundary DIVERGES at the reference rung
   on TinyStories, the third corpus to reject it (wt2 small -0.1219, TinyStories small +7.9958).
   Only `a=0.5` ships. The remaining arms (a=0.5) are the reference-rung confirmation.
2. `_tmp/rep4.sh` -- waits `a_ref_done`, then `python -m bench.patch_delta --artifact _tmp/w15.npz
   --only tables --rank 2 --steps 400 --out _tmp/delta_tables_r2.npz`, marker `_tmp/rep4_done`.
   (Repair idea 4: the delta patch restricted to the embedding/pos tables.)
3. `_tmp/gctrl.sh` -- waits `rep4_done`, then `bench.rule_screen --rules adam --rung micro --steps 700
   --seeds 3 --boundary 0.9315 --boundary-s 0.05 --g-ctrl 13 --g-ctrl-s 0.05 --train
   data/shards_wt2 --out logs/gctrl.json`, marker `_tmp/gctrl_done`. 0.9315 is the constant amplitude
   that equals G = 13 at the measured micro p = 0.043, so this pair isolates the CONTROLLER from the
   gain itself. Gate: does holding G beat the equal-G constant by ~0.05 nats.
4. `_tmp/muon2.sh` -- waits `gctrl_done`, then `bench.muon2 --budget 240 --seeds 2 --rung micro --train
   data/shards_wt2 --valid data/shards_wt2_valid --out logs/muon2.json`, marker `_tmp/muon2_done`.
   EIGHT arms x 2 seeds x 240 s = ~64 min: `adam`, `muon_stock5`, `muon_refit4`, `muon_refit5`,
   `muon_refit5_half` (lr 0.5), `muon_wide5`, `muon_refit4_r2`, `muon_refit4_r4` (reuse the polar for
   2 or 4 steps). Markers already present: a200, a_curve, a_small, a_ts, ab, cliff, gain, grad_table,
   s_confirm, s_small, sweep.

After `muon2_done` the GPU is FREE. Nothing else is queued.

## The three things to do first in the new session
1. Read `logs/a_ref.json`, `_tmp/delta_tables_r2.npz` (score with `python -m bench.score <file>
   --batches 512`), `logs/gctrl.json`, then `logs/muon2.json`. Judge muon2 at EQUAL WALL CLOCK
   against the `adam` arm in the same file, never against a step count.
2. Whatever lands, write it into `docs/MEASURED.md` + `NOTES.md` in the same session, with the command.
3. Then pick the next axis from "Open objectives" below.

## Muon, second pass (the work of the last turn) -- all measured, committed
- One Newton-Schulz iteration is EXACTLY `f(s) = a s + b s^3 + c s^5` per singular value, so quality
  is the pair (coefficient triple, step count). Stock `(3.4445, -4.7750, 2.0315)` band over
  s in [0.01, 1] at 1..5 iterations: 0.9656 / 0.8816 / 0.5999 / 0.3182 / **0.3182** -- the fifth
  iteration is dead. Refits: 3 steps 0.4462, **4 steps (3.1874, -4.4350, 2.1379) 0.1206**,
  5 steps (2.6734, -3.2237, 1.5486) 0.0290; directions within 1% of unit singular value stock5 2.2%
  vs refit5 60.8%. Wide-domain refit on [3e-3, 1] (3.9% of the real spectrum sits below 0.01 s_max):
  5 steps (3.2096, -4.4112, 2.0839) band 0.1231. Cubic-only family (c = 0) CLOSED: refits to a
  sign-flipped a and stalls at 0.6281.
- Cost is counted MACs: `2 r^2 c + r^3` per iteration per weight => five iterations are 7.2% of a
  training step at micro, 13.9% small, **20.6% reference**, which matches v1's measured +23% step
  time. So fusion and batching save launches and NO MACs (`train_step` 204 ms with GPU-busy 196 /
  CPU-busy 197). A four-step refit is 16.5% of a step.
- Sketched polar CLOSED: `Q g^T P^T`, polar in k x k, lift `Q^T u P` gives cosine 0.000 to the exact
  polar at k = 32/64/128 on real weights scaled to sigma_max = 1, against 0.60-0.88 for one NS
  iteration and 0.91-0.99 for three. The polar factor is full rank, so no low-dim sketch holds it.
- Context: v1 Muon was -0.1877 nats (sd 0.0027) at equal STEPS and 23% slower per step, and Tied at
  equal wall clock. What the second pass can change is only the arithmetic, in two directions:
  fewer iterations at equal accuracy (refit4, 80% cost) and recycling the polar every k steps
  (reuse, which buys steps at equal accuracy). The reuse arms are the untested part.

## Other laws written this session (all in docs/MATH.md tier 0 / tier 1)
- `0.27` boundary is one hump in `G = (1+a)/(1+a(2p-1))`: optimum G 11-16, cliff above ~21 where the
  code-flip rate falls 100x (collapse, not churn: bnd_a1.0 G=23.26 flip 0.0004 val 6.1905). Near the
  optimum one scalar orders arms to 0.0165; far from it the spread reaches 0.05. Never extrapolate the
  corner: a = 1.0 costs +0.204.
- `0.29` threshold mass grows LINEARLY in steps, `p(s=0.05) = 0.05946 + 3.863e-7 t` over 0-85k (rms
  0.0032), beating sqrt, log and power. G falls 7% over 90k at a=0.5 and 31% at a=0.9315 -- the
  measured reason an aggressive amplitude walks out of its band by itself.
- `0.28` Muon MAC count (above). `0.26` permutation resolution / tool power: power is a property of the
  effect SHAPE, not the tool (ridge 1.00 linear, 0.00 interaction); RuleFit priced at 5,580 s.
- `bench/tel_pairs.py`: pairwise products never beat the additive telemetry model (0.0914 vs 0.0806
  leave-one-arm-out), so the interaction blind spot hides no channel; the ceiling is arm count.

## Rules that stopped me from wasting a run (keep them)
- Quote the price of every tool call before a suite: measured s/fit ridge 0.001, tree 0.73, gam 0.035,
  **RuleFit 8.47**. A suite with no printed estimate got killed twice at `timeout 1800`.
- `bench/rule_screen` takes NO `--valid` (the valid dir follows from `--train`); three tables died on
  that flag. `--seeds` is a COUNT. `from trainer.configs import RUNGS` does not exist -> import from
  `bench.rule_screen`.
- `trainer/qat.py::ternary_boundary` raises above a = 1 and its forward value is EXACTLY
  `ternary_ste`'s -- only the backward is rescaled -- so an amplitude change never invalidates a
  shipped artifact, and an out-of-range a is caught free by `bench/qat_guard.py::boundary_ok`.
- A knob is only identified in a table where it is the ONLY thing varying: the same two boundary knobs
  read t -0.18 / +0.05 inside the 156-row cross-rule matrix and t -17.8 / +12.4 in the designed sweep.
- `grad_c` is a DEAD knob under adam (`RuleAdamW` ignores c unless the rule is grad/aug); 32 arms were
  once spent on it. `bench/knob_sweep.py::check_live` refuses that combination.
- An arm's schedule SHAPE does not transfer between rungs (`ramp_a` micro -0.0942 -> small -0.0040, 24x
  smaller); a schedule VALUE does.

## Open objectives (carried, in rough order of value)
1. Ship decision: shipped 7.451 MiB / 1.5050 vs free scale refit 7.451 / 1.4845 (`_tmp/w15.npz`) vs
   rank-2 delta 7.576 / 1.4802 (`model_ref_delta_r2.npz`). User has not decided.
2. Judge the four queued results above and write them up.
3. Under the new goal: the four open derivations in `docs/PLAN.md` X.4 -- why the hump sits at G 11-16;
   the law by which a corpus sets p; a pricing law that needs no HVP; a zero-byte repair finer than
   gamma. Plus Part X MegaAlgo assembly once the levers stop moving.
4. Deferred: asymmetric K8/V4 KV, reference-rung SwiGLU, RoPE, T13.8 checker, T13.13 extra-corpus
   scoring, T2.6 depth placement, T13.1 post-hoc int4, T13.6 tensor-core GEMM, grouped-GEMM MoE,
   lm_eval on a bigger model, doc-boundary masking, T9.1 escape rows, T8.5 memorisation harness.
5. Kaggle stays stopped (quota until Monday). Any push runs `--batch 4` per rank: a global batch of 16
   cost +0.25 nats at equal tokens, measured.
