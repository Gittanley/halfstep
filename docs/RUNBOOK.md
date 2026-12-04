# Runbook: how to continue this repo without breaking it

This project measures and improves a small language model on one 4 GB GPU. Everything expensive is
already written; what is left is launching runs and reading one number. This page is the whole loop.

The state of knowledge lives in three files, in this order:

1. `docs/MEASURED.md` - every measured result with its protocol and its gate.
2. `docs/GRAVEYARD.md` - levers that were measured and refused, with the number that refused them.
3. `docs/PLAN.md` - the priced plan for every open item (Tier N, gate, cost).

## The loop

```
python -m tools.jobs doctor            # GPU, free VRAM, GPU lock, data files, git state
python -m tools.jobs next              # the order to spend GPU time in, with the command for each
python -m bench.control_cache report   # what control training is already paid for, and its spread
python -m tools.jobs list              # every pending job, its cost in minutes, its gate
python -m tools.jobs run <job> --dry   # 20 steps, 2 seeds: does the command run at all (about 1 min)
python -m tools.jobs run <job> --yes   # pay the quoted minutes and write the local run log
```

`run` prints the cost before it starts and refuses to start without `--yes`. It holds the GPU lock, so
a second job cannot start. It appends one row per launch to `docs/RUNLOG.md` (kept local, not in the
repo) and one JSON line to
`logs/results.jsonl`, and it writes the full output to `logs/<job>-<stamp>.log`.

The last block of a real run is the only thing that matters:

```
== RESULT t12.6-gqa
  int_15m    mean 5.1234
  gqa2_15m   mean 5.1101
  paired vs int_15m    -0.0133  (sd 0.0140, se 0.0081)
  gate     promote at >= 0.02 nats paired better than int_15m
  VERDICT  FAIL: -0.0133 against a -0.020 gate
  next     record the number in the plan, close T12.6, leave the flag off
```

Follow `next`. That is what the verdict means.

## Rules that exist because they were broken

1. **Quote the cost before launching.** `run` does it. Never start a horizon you have not costed.
2. **One GPU job at a time.** Two trainers on this card slow both 2-3x and the numbers still look
   plausible. The lock enforces it; do not delete `.gpu.lock`.
3. **Dry-run every new command.** A 1-minute dry run finds the typo; a 40-minute arm does not.
4. **`NO RESULT` is not a result.** If the verdict says no number was parsed, read the log and fix
   the command. Never record a made-up value, never rerun with different seeds to "get a win".
5. **A delta below the gate is a null, not a candidate.** The gates are 0.02 nats paired for screens,
   0.005 for an artifact. Effects smaller than that are inside the noise floor and stay there.
6. **Relative rates, not absolute.** This box is shared; the core clock moves 458-1854 MHz between
   runs. Compare two arms in the same session, and never quote a tok/s from a single run.
7. **A change that alters the artifact needs the 512-batch protocol.** `bench.artifact_metrics` with
   `--batches 512`; the 16-batch number is 5x coarser and must not be used to ship anything.

## Jobs on the board

| job | cost (3 seeds) | what it settles |
|---|---:|---|
| `t12.6-gqa` | 49 min | is `n_kv=2` (-12.5% params) free at reference scale |
| `t12.6-gqa4` | 49 min | same at `n_kv=4` |
| `f1-variance` | 53 min | does the wide model's +0.18 penalty fall at 8.2M tokens |
| `f2b-3pass` | 138 min | already answered: 2.0128, the compute law holds |
| `ship-emb4` | 1,251 min | embed4 QAT retrain; the artifact decision, local GPU |
| `ship-combo` | 1,140 min | combo retrain (4 layers, depth 8); the other artifact decision |
| `verify` | 1 min | ruff plus the fast test subset |

`ship-emb4` and `ship-combo` are the only jobs that change what ships. Neither may start unasked.
On Kaggle the same two commands cost about 3.1 h each instead of 20 h, and Kaggle has 30 GPU-hours a
week: prefer Kaggle for anything over 3 h.

## Adding a job

One record in `JOBS` in `tools/jobs.py`:

```python
"my-job": Job(
    name="my-job",
    what="one line: the question this settles",
    stages=[["python", "-u", "-m", "bench.my_bench", "--seeds", "{seeds}", "--steps", "{steps}"]],
    tokens_per_seed=15e6,     # for the cost line
    rate=15385.0,             # measured tok/s of the nearest known rung
    gate="promote at >= 0.02 nats paired better than the base arm",
    next_pass="what to write where if it passes",
    next_fail="what to close if it does not",
    block=_paired_gate(0.02, "base_arm"),   # or leave block=None to just run it
),
```

`{seeds}` and `{steps}` are substituted; `--dry` forces 20 steps and at most 2 seeds.

## Kaggle: the long runs, 30 GPU-hours a week

What a week, a month and two months of that quota actually buys is estimated in
the free-tier plan kept outside the tree (params, tokens, VRAM wall, data mix for the general-purpose
model).

The ship jobs are 20 h here and about 3.1 h on Kaggle's two T4s, so prefer Kaggle for anything
over 3 h. `kaggle-ship-combo` and `kaggle-ship-emb4` upload the code dataset and push the kernel.
`kaggle-retrain-levers` is the one that changes what ships: one epoch of the reference rung with the
searched gradient rule and a tight ternary code boundary (`--opt rule_grad --boundary 0.5 0.05`),
6.2 GPU-hours of the 30. A CLI push is queued rather than started, so its stage command is meant to
be copied into a kernel launched by hand.

```
python -m tools.jobs run kaggle-ship-combo --yes     # upload code, push the kernel, print the slug
python -m tools.kaggle_drive status                  # queued | running | complete
python -m tools.kaggle_drive logs                     # the kernel's own output, tail it
python -m tools.kaggle_drive fetch                    # exports into kaggle/out/
```

Out-of-domain, so a TinyStories artifact cannot look good by memorising its own corpus. The 1.3 MB
wikitext-103 test split is sharded with the shipped tokenizer into `data/shards_wt103`
(448,547 tokens, 0.3476 tokens/byte), and `bench.score` reads the tokens-per-byte from its manifest:

```
python -u -m bench.score model_ref_codes.npz --shards data/shards_wt103 --batches 80
```

Then score what you fetched, never the training loss:

```
python -u -m bench.artifact_metrics kaggle/out/<file>.npz --batches 512
```

**These two jobs refuse `--dry`.** A push starts a real run immediately and the Kaggle CLI has no
cancel command, so a dry run would spend 3 GPU-hours to test a typo. Test the local twin instead
(`trainer.train` with the same flags for 20 steps, which is what `ship-combo --dry` does), then push.

Before pushing, check the attached datasets are current: `upload --code-only` refreshes the code
(`trainer/`, `bench/`, the `.cu` files) but never the 775 MB shard dataset. If `data/shards_full`
changed, run `python -m tools.kaggle_drive upload` once, which takes about 20 minutes.

## When something goes wrong

| symptom | cause | action |
|---|---|---|
| `another GPU job holds .gpu.lock` | a real job is running | wait, or `nvidia-smi` to confirm and let it finish |
| a screen says `reused N of M seed-runs` | that is the cache in `logs/controls.json` working; force a re-train with `--fresh` (screens run with determinism on, so a reused row is exact) |
| `doctor` says a data file is MISSING | it was never built | see `trainer/data.py` and the plan; do not retrain into a missing corpus |
| CUDA out of memory | batch too large for 4 GB | add `--act-ckpt`, keep batch 8; batch 32 needs checkpointing |
| loss becomes NaN | GPU overclock, not the code | reset clocks, resume from the previous checkpoint (a checkpoint written after the NaN is worthless) |
| step time suddenly 3x slower | two jobs, or thermal throttling | check `nvidia-smi`, rerun alone |
| a test fails after an edit | the fast subset covers the bug | fix it before spending GPU minutes |
| the number looks too good | one seed, or the short horizon | check the printed `se`; re-run with 3 seeds before believing it |

## What not to do

- Do not retune a knob that already came back below the gate twice. It is a null; it stays a null.
- Do not delete or rename `model_ref_codes.npz`, `ck2.pt` or `data/`. They are the artifact, the
  masters and the corpus; nothing regenerates them cheaply.
- Do not edit `docs/MEASURED.md` numbers. Append a new section with the protocol instead.
- Do not run two jobs "because they are short". The card does not know they are short.

## Launching the levers retrain by hand (the CLI push queues forever)

The kernel now takes its config from `kaggle/kernel/cfg.json` inside the code dataset when no
push-time literal is injected, so a UI launch is enough:

1. `python -u -m tools.kaggle_drive upload --code-only` refreshes the code dataset including that
   cfg.json. This starts no run; it only publishes a dataset version.
2. Open `https://www.kaggle.com/code/<you>/floatops-tinystories-qat`, attach
   `<your-kaggle-user>/tinystories-shards` and the code dataset, accelerator `GPU T4 x2`, and press Run All.
   The kernel prints `config {...}` first: check it says `rule_grad`, `boundary [0.5, 0.05]`, `int`.
3. ~3.1 h. The output artifact is `/kaggle/working/ck.pt`; download it, then
   `python -m bench.fisher_quant --ckpt ck.pt --write model_ref_codes.npz --write-top 0.30 --rank fisher
   --batches 512` and `python -u -m bench.score model_ref_codes.npz --batches 512`. Ship only if it
   beats 1.5050 by more than 0.0053.

`export` is `none` in cfg.json on purpose: fp16 masters of a ternary-QAT model are not deployable,
and the table has to be written by the fisher_quant path above, from the checkpoint.

A rejected push exits 0. `kaggle kernels push` on a spent quota prints "Kernel push error: Maximum weekly
GPU quota of 30.00 hours reached" and returns 0, so `tools/kaggle_drive.py` checks the text
(`_refuse_push_error`) and now raises with the refresh time from `python -m kaggle quota` rather than
printing "pushed". Measured 2026-12-04; `tests/test_kaggle_drive.py` pins it.

### Proving the hand launch before spending quota

`python -u tools/kaggle_dry.py --from-cfg --steps 6` stages a fake `/kaggle/input` with
`kaggle/kernel/cfg.json` attached as the code dataset and shrinks only the cost (tiny rung, 4-step
batch, 1 GPU), so it exercises the exact path a "Run All" takes. Verified output: the kernel found the
config through `find_cfg()`, trained 6 steps and wrote `ck.pt`. The argv the real launch builds is

  --rung reference --shards <data> --steps 47000 --qat acts --log-every 50
  --save-every 2000 --gpus 2 --batch 8 --int --act-ckpt --no-deterministic
  --opt rule_grad --boundary 0.5 0.05

checked by calling `train_argv(cfg, ...)` directly, so the levers cannot be silently dropped.

### The two hand-launchable configs

- `kaggle/kernel/cfg.json` - the levers (`--opt rule_grad --boundary 0.5 0.05`) plus `n_kv 2` plus the
  combo body (`layers 4, depth 8, share_attn`): 13,509,632 params, artifact ~5.6 MiB at emb8. The
  depth-sharing penalty was +0.0191 at 12.0M tokens and is unmeasured over a full epoch, which is what
  this run settles. A plain-GQA variant without depth sharing is kept as `kaggle/kernel/cfg_gqa.json`
  for attribution; `find_cfg()` looks for `cfg.json` only.
- `kaggle/kernel/cfg_combo.json` - the same levers plus `n_kv 2` on the combo body (`layers 4,
  depth 8, share_attn`), 13,509,632 params against 29,639,680, artifact 5.6 MiB at emb8 instead of 7.45. The
  penalty at 12.0M tokens was +0.0191; over a full epoch at reference scale it is unmeasured.

`find_cfg()` looks for `cfg.json` only, so launching the combo variant means shipping `cfg_combo.json`
under the name `cfg.json` in the code dataset (or renaming it in place before a push). Verify either
path with `python -u tools/kaggle_dry.py --from-cfg --steps 6` after the swap.
