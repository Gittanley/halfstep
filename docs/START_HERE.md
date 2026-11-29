# START HERE (one screen, for any agent, including a tired one)

**What this repo is.** A 7.45 MiB ternary language model (`model_ref_codes.npz`, 1.5050 nats on
`data/shards_valid`) plus the measurement rig that produced it: rungs (micro / small / reference), an
instrument per lever, and the laws in `docs/MATH.md` that those instruments established. The goal is to
improve four axes at once -- nats, bytes, VRAM, step time -- and to be able to predict each.

**Run this first, every session, before touching anything:**

```
python -m tools.check          # fast gates -> one VERDICT line, ~10 s
python -m tools.check --full   # adds skeleton freshness + the fast suite (~5 min), once per round
```
`--full` is the round-end check. Do not regenerate `docs/SKELETON.md` or run the suite after every edit.

`VERDICT PASS` means: data manifests present, artifact non-empty, generated docs fresh, queue valid, no
run-log of repeated NO RESULT, lint clean, fast suite green. If it fails, fix that gate before GPU work --
each gate exists because a specific failure already happened here.

**The five rules that cost real time to learn.**

1. Static analysis before paying. A wrong `--val` path burned 46 minutes of GPU and produced a flat,
   plausible table. Read the flag, grep the default, then run.
2. One GPU job at a time. Two trainers on this 4 GB card slow both 2-3x and the numbers still look real.
   The scheduler (`tools/sched.py`) enforces it; do not start a second `tools.jobs run` by hand.
3. A metric must see a known positive before its null is believed. Every screen ships a positive control.
4. A delta below the gate is a null. Do not rerun with other seeds looking for a win.
5. Regenerate `docs/SKELETON.md` once, at the end of a round; the round-end `tools.check --full` proves it.
6. A run that continues after a wrong flag is a bug, not a convenience. `bench/data_guard.py` refuses a
   train/val corpus mismatch (and stops the shell chain), argparse refuses unknown flags, and the
   `silent` gate hunts `parse_known_args`, `except: pass`, `|| true` and unguarded commands in scripts.

**Where the truth lives.** `docs/MEASURED.md` = what was measured, with protocol and se. `docs/MATH.md` =
closed forms, each pointing at its measurement. `docs/PLAN.md` = what is open, priced, with a gate.
`docs/GRAVEYARD.md` = levers measured and refused, with the number that refused them. `docs/SKELETON.md` = every function signature with line
numbers; read it instead of the source when you only need to know what exists.

**How to do one unit of work.**

```
python -m tools.check                              # green? (~10 s)
python -m tools.sched add muon-time --seeds 2       # registry job: cost and gate come from tools/jobs.py
python -m tools.sched add --raw '["python","-m","bench.rule_screen","--rules","grad","--steps","700"]'                          --kind gpu --seeds 3       # raw command: preflight + price, no --cost needed
python -m tools.sched plan                          # confirm the order and the reason
python -m tools.sched start                         # supervisor takes the GPU lock
python -m tools.sched status                        # failed/done with rc, verdict and log path
```

`add` is the all-in-one submit: it refuses a train/val corpus mismatch, imports the target module (a
SyntaxError or missing import never reaches the GPU), refuses a `--flag` that module does not define, and
prices the run from the measured step time of its `--rung` (reference 495 ms, small 371, micro 16). It
refuses to guess: a command with no `--steps` needs `--cost`. Two consecutive failures pause the queue.

**What is currently the best-known recipe** (measured, see `docs/PLAN.md` Part X): adam + boundary controller
at `G = 16` (`a_max 0.98`), -0.1803 nats at equal steps; the boundary lever is permanent (-0.0988 at 60k
steps, 33% fewer steps to target); Muon is a wall-clock tie, not a win; artifact bytes are at the corner
(7.451 MiB, one-pass scale refit buys -0.0205). Ship decision on `_tmp/w15.npz` is the user's.

**Do not**: overwrite `model_ref_codes.npz`, delete `.gpu.lock`, edit numbers inside `docs/MEASURED.md`
(append a section with the protocol instead), or trust a summary over the file it summarises.
