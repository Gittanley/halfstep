# Audit — arena lane, 2026-12-01

Scope: `arena/` (the lane `docs/HANDOFF_ARENA.md` names) plus the arena tests, later widened to the whole
repo. **Every finding except 13 (withdrawn: my probe was wrong) and 20's original defect (the kernel was
already correct; its missing test is now written) is FIXED in the tree**, with the check that pins each fix
recorded in `## Fix wave (2026-12-02)`. The `## Nukeproof hardening` section records what the hardening wave
changed and what it still cannot prove.

## What this repo does

`halfstep` is a research repo: a 30M-parameter language model with ternary body weights, trained from
scratch on one consumer GPU, with every training lever measured in held-out loss and wall-clock. The
`arena/` package inside it is a separate side lane: a headless 2D shooting-game simulator where a ternary
"net genome" evolves under an energy economy instead of a reward function.

Load assumed: one person on this machine. `arena.evolve` runs on the CPU (4 worker processes is the
default), the pygame viewer runs 2 to 4 bodies, and the GPU work in the rest of the repo is idle and
unrelated. So nothing here needs to survive many users at once; the risks are silent wrong numbers, not
fan-out. The whole evolution is a single-process, single-box job.

## Must fix

1. **The bootstrapped champion is saved without its `ws` row, so it never turns or fires**
   (`arena/bootstrap.py:205-220`)
   - **What this is:** `quantise(..., exact_head=True)` puts the bearing-to-turn law and the fire-window
     law in the fp32 skip row `ws`, then `main()` writes the file.
   - **Problem:** `np.savez_compressed` in `main` writes `w1 g1 b1 w2 g2 b2 w3 b3 camo gen fitness` and
     **not `ws`**. `load_champion` keeps `ws = 0` for files that lack it, and `b3[3] = -39.0` is saved, so
     the shipped trigger is `0 + 0 - 39 < 0` and the turn row is `0`. Verified on the file:
     `sum|ws| = 0.0`, and a perfectly aimed target at 140 px gives `trigger 0.0, turn 0.0`. This is the same
     bug the handoff records for `save_champion`, still live on the bootstrap path: the reported
     `random 1.00 / camper 0.75 / chaser 0.75` and "fires 0 shots" were measured on a body that cannot
     fire, so those gates say nothing about aim.
   - **Fix:** add `ws=g.ws,` to that `savez_compressed` call. One line. Regenerate
     `_tmp/arena/champion_imit.npz` and re-run `--eval-gates`.
   - **If we skip it:** the next evolution starts from a body with no bearing readout, and any aim number
     measured from it is void.

2. **Two shooters that fire the same tick can both hit the same corpse** (`arena/env.py:195-220`)
   - **What this is:** `_fire` picks the targets for a whole volley at once, then loops over the shots.
     `_kill` sets the victim dead, but the loop keeps going with the target list it computed before.
   - **Problem:** the second shooter's `dealt = min(DAMAGE, hp)` is negative (hp is already below zero),
     so `stats["damage"]` records a negative number, the shooter is *charged* energy for the shot, and
     `_kill` runs a second time and pays `KILL_BONUS` again. Measured with two attackers and a 10 hp victim
     in one tick: `hp -40`, `kills [1, 1]`, `damage [10, -15]`, both attackers paid, and the arena ended
     with more total energy than it started with. Reachable in `play2v2` and `play2v1` (two bots on one
     side), and in any future 3-or-more-body group. Evolution itself only runs 1v1 duels, so the training
     numbers are not affected.
   - **Fix:** inside the loop, `if not self.alive[target]: continue` before `dealt = ...`. The health and
     energy of a body killed earlier in the same tick then stay untouched.
   - **If we skip it:** a 2v2 game pays double for one kill and can mint energy out of nothing; the
     MAP-Elites behaviour key also reads these corrupted `hits`/`shots`.

3. **The "5.7 degree" fire window fires at 37 degrees off** (`arena/bootstrap.py:163-165`)
   - **What this is:** the exact-head trigger is one linear readout,
     `gain*(cos(bearing) - FIRE_COS) + 1*visible + gain*FIRE_RANGE*(1 - range)`.
   - **Problem:** the range slack is multiplied by the same `gain` as the angle term, so at 140 px it is
     worth `160` while a 37 degree aim error only costs `200*(0.80-0.995) = -39`. Measured on
     `quantise(..., exact_head=True)`: trigger fires at 0, 5, 10, 20 and 37 degrees of aim error at 140 and
     350 px, and only misses at 37 degrees at 560 px. The comment claims a 5.7 degree window; the law is
     really "fire whenever the target is visible and nearer than 0.8 SIGHT", which is the over-firing the
     handoff is trying to remove.
   - **Fix:** stop scaling the range slack by `gain` and raise the angle weight, e.g.
     `g.ws[3] = (0.0, 1000.0, -4.0, 1.0)`, `g.b3[3] = -1000.0*FIRE_COS + 4.0*FIRE_RANGE`. That keeps the
     visible gate and gives a ~6-7 degree window at every range.
   - **If we skip it:** the "exact law" is not exact, and a fixed champion will spray again, so the next
     measurement blames evolution for a bug in the teacher.

4. **The viewer never gives the champion its camouflage** (`arena/view.py:272-303`)
   - **What this is:** `Arena.camo` is only written in `Arena.run`, from the policy object. The viewer
     calls `arena.observe()` and `arena.step()` directly and never calls `run`.
   - **Problem:** `arena.camo` stays at the constructor default `(1, 1)` = maximally mismatched, so in the
     window and in `--headless` the champion fights in the wrong colours. Verified: `view._setup(champ,
     "play2v2", "champion", 3)` returns an arena whose camo is `(1,1)` for all four rows even though the
     genome's camo is `(0.55, 0.35)`. The body is resolved at full `SIGHT` instead of at
     `SIGHT*(1-0.65*conceal)` and obs slots 226:229 are wrong, so the viewer does not show the physics the
     bot was selected under, and a headless score is not comparable to `gates`.
   - **Fix:** in `_setup`, after building `policies`, set `arena.camo = np.stack([...])` from each
     policy's `camo` (fall back to `(1, 1)` for `Human`). Same loop the arena already does in `run`.
   - **If we skip it:** every hand-played or headless check is against an unseen-me mechanic.

10. **The round-end gate is red: a renamed `Arena` argument is still passed by a committed test**
    (`zoo/arena_law.py:36`)
   - **What this is:** `zoo/arena_law.py::collect` builds `aenv.Arena(geom.Habitat.open_arena(rng),
     n_agents=n, seed=seed + r, cells=0)`, and `tests/test_zoo_arena_law.py` runs it.
   - **Problem:** cell income was removed from the env, and `Arena.__init__` (`arena/env.py:70-77`)
     now takes only `habitat, n_agents, seed, teams, world_keys`. `python -m tools.check --full` reports
     `tests FAIL  fast suite failed: 5 failed, 787 passed, ... in 813.03s` and `VERDICT FAIL: 1 of 11
     gates (tests)`; the two reproducible failures are `TypeError: Arena.__init__() got an unexpected
     keyword argument 'cells'` in `test_zoo_arena_law.py::test_the_closed_form_is_the_sim_on_wall_free_rows`
     and `::test_a_ternary_net_beats_the_naive_guess_on_the_same_bytes`. `arena/` is untracked while
     `zoo/arena_law.py` is committed, so nobody saw the break.
   - **Fix:** delete `, cells=0` (one line), then confirm the law still matches the sim, which is what
     those two tests check.
   - **If we skip it:** the round-end gate cannot pass, and the closed-form table in `docs/LINEUP.md` is
     not being recomputed at all.

11. **A four-arm job's gate reads the first arm, not the arm it names** (`tools/jobs.py:105-118`)
   - **What this is:** `_paired_gate(threshold, arm_wanted)` picks the `paired vs <arm_wanted>` lines and
     returns its verdict on `rows[0]`.
   - **Problem:** `tools/jobs.py:39` captures only the base name (`paired vs (\S+)`), and
     `bench/rule_screen.py:250` prints one `| paired vs adam: mean ...` line per non-adam arm in `res`
     order (`[adam, grad, adam_bnd0.5s0.05, grad_bnd0.5s0.05]` when `--boundary` adds arms,
     `bench/rule_screen.py:377-392`). So `t15.6-ref` (`tools/jobs.py:208`, `--rules adam grad
     --boundary 0.5`, gate `_paired_gate(0.05, "adam")` at `tools/jobs.py:243`) decides "promote the
     combination" from **grad vs adam**, and the printed PASS would carry the combination's name while
     the combination itself failed. The gate text also asks for "beat both single arms", which no single
     delta can express, so that clause is unenforced by construction.
   - **Fix:** match the compared arm too (`^\s*(\S+).*?paired vs (\S+):` and `_paired_gate(threshold,
     arm, base)`), pass `arm="grad_bnd0.5s0.05"`; keep "beats both" as a printed row for the human.
   - **If we skip it:** a promotion decision is made on a number belonging to a different arm.

12. **`KV B/token` halves the cache of the depth-shared artifact** (`bench/artifact_metrics.py:103`)
   - **What this is:** `kv_bytes_per_token(cfg, n_kv=None)` returns
     `2 * cfg.layers * heads * (cfg.d // cfg.heads) * 4`, printed as `KV B/tok`, `KV@512`, `KV@4096`.
   - **Problem:** `TinyLM` keeps one K/V per depth step (`trainer/model.py:399 for i in range(self.depth)`,
     `self.depth = cfg.depth or cfg.layers`), but the formula counts unique layers. `read_cfg(
     'model_combo_kaggle.npz')` gives layers 4, depth 8, n_kv 2, heads 8, d 512, so the table prints
     4096 B/token where the artifact's cache is 8192 — a 2x understatement of the one number the column
     exists to show.
   - **Fix:** `2 * (cfg.depth or cfg.layers) * heads * (cfg.d // cfg.heads) * 4`.
   - **If we skip it:** the KV line published for the combo artifact is wrong by 2x.

15. **`--depth` does nothing unless `--layers` is also given** (`trainer/train.py:206`)
   - **What this is:** `--depth` is the number of depth steps that reuse the block stack
     (`ModelCfg.depth`, looped at `trainer/model.py:399`).
   - **Problem:** the override sits inside the layers branch:
     `if args.layers: cfg = dataclasses.replace(cfg, layers=args.layers, depth=args.depth or args.layers)`.
     Probe: `_parser().parse_args(["--shards","x","--depth","12"])` then `_build_model` gives
     layers 8 depth 0 (the plain reference body); `--layers 8 --depth 12` gives 8/12. A depth arm
     trains the 8-deep default while its command, log and job name say 12. This is the silent-flag
     class `_refuse_silent_flags` (`trainer/train.py:465`) exists for, and nothing refuses it.
   - **Fix:** `if args.layers or args.depth:` and `depth=args.depth or (args.layers or cfg.layers)`.
   - **If we skip it:** any depth arm is a duplicate of the baseline, so its delta is a null by
     construction and costs the full horizon to learn that.

16. **A `sched add` that lands inside a supervisor tick is silently dropped** (`tools/sched.py:126-160`,
    saved over at `tools/sched.py:441`)
   - **What this is:** the queue file is the only state; `load()` reads the whole document and `save()`
     writes the whole document.
   - **Problem:** `_atomic_write` makes each document consistent but never merges. Probe on a throwaway
     queue: supervisor tick does `doc = load()`; a CLI `add` appends id 2 and saves; the tick's
     `launch()` saves its older `doc`; the next `load()` holds only entry 1, while the CLI already
     printed "queued id 2". Two racing adds also read the same `next_id`, so both claim one id and
     `_reap`'s `next(e for e in doc["entries"] if e["id"] == eid)` then finishes the wrong row. The
     window is one tick (5 s) per `load`, so this is any `add` made while a job runs.
   - **Fix:** hold a lock file across load-modify-save (`msvcrt.locking` on win32, `fcntl.flock`
     elsewhere), or make `save()` re-read and merge entries by id with `next_id = max(...)`.
   - **If we skip it:** a queued experiment vanishes with a log line that says it was queued, and
     duplicate ids make `kill`, `tail` and `rm` act on a row that is not the one named.

17. **StepMask schedules restart from step 0 on a resume** (`trainer/loop.py:313`, `:336`, `:341`, `:352`)
   - **What this is:** `--step-mask-anneal`, `--step-mask-reach`, `--step-mask-follow` and
     `--step-mask-g` all compute the amplitude from `self.step_n`, the wrapper's own counter.
   - **Problem:** `state_dict()` returns only the inner optimizer's dict and there is no
     `load_state_dict`, so `step_n` never round-trips. Probe: save at `step_n = 50`, reload, and the
     counter is 0; `lr_at(0, tiny) = 6e-05` against `lr_at(50, tiny) = 0.003`. A run resumed at step 200
     restarts the `anneal` countdown and reads `follow`/`reach` off the warmup LR while the real
     schedule is on its cosine tail.
   - **Fix:** carry `step_n` through `state_dict`/`load_state_dict` (save `{"step": self.step_n}` next
     to the inner dict), or derive it from the global step passed into `step()`.
   - **If we skip it:** every resumed step-mask arm measures a different amplitude than the one its log
     claims, so its result cannot be paired with the arm it continues.

21. **`--rot` crashes on the two configs whose weights are not packed as one `qkv`/`w1`**
    (`trainer/rotate.py:87`, `:89`)
   - **What this is:** rotation rewrites `b.qkv.weight`, `b.w1.weight`, `b.w2.weight`, `b.wg.weight` in
     place, which assumes every block is the plain three-matrix block.
   - **Problem:** with `n_kv < heads` (`--n-kv`) `Block` builds `q`, `k`, `v` separately, and with
     `n_experts > 1` (`--experts`) it builds `self.moe` and no `w1`/`w2`. Neither attribute exists, so
     startup dies. `python -m trainer.train --rung tiny --steps 2 --rot --experts 4 --shards
     data/shards_full` -> `AttributeError: 'Block' object has no attribute 'w1'`; `--rot --n-kv 1` ->
     `AttributeError: 'Block' object has no attribute 'qkv'`.
   - **Fix:** refuse the combination in `rotate_model` (`cfg.n_experts > 1 or (cfg.n_kv and cfg.n_kv <
     cfg.heads)`), with the two flags named in the message; rotate `moe`/`q,k,v` only if such an arm is
     ever wanted.
   - **If we skip it:** a rotation x MoE or rotation x GQA arm dies at startup with a traceback that names
     neither flag.

22. **`--rot` is not a reparameterisation under `--pos-enc rope`, nor under `--subln`**
    (`trainer/rotate.py:87-94`)
   - **What this is:** the module docstring and `tests/test_rotate.py` promise the rotated model computes
     the same function, and the measurement stack treats `--rot` as free.
   - **Problem:** `hb3 = _blk(hh, 3 * heads)` (`trainer/rotate.py:73`) rotates q/k head blocks, but RoPE
     applies a position-dependent rotation per head that does not commute with `hh`; and `--subln`'s
     `sn1`/`sn2` per-channel gains are neither folded into the weights nor rotated, unlike `ln1`/`ln2`
     (`fold_ln_gains` at `:39` handles only `ln1`/`ln2`). Probes: `ModelCfg(rot=True, pos_enc="rope")`
     -> max|logit diff| 1.447e-04 at init (grows with training); `subln` with gains drawn
     uniform(0.5, 1.5) -> 4.17e-03 on mean logsumexp. Plain, alibi, swiglu and qk_norm are equal to
     6e-10, which is why the single test passes.
   - **Fix:** refuse `cfg.rot` with `pos_enc == "rope"` or `subln` in `rotate_model`; folding the subln
     gains is the alternative if the lever is needed.
   - **If we skip it:** `--rot --pos-enc rope` trains a model that is not the one its seed and its
     unrotated control describe, and nothing in the suite notices.

28. #### `trainer/inttorch.py:221` `int_linear` hands CPU pointers to a CUDA kernel
**What this is** The ternary integer linear has no device guard, while its sibling `int_linear8` does.
**Problem** `int_linear(torch.randn(8, 8), torch.randn(12, 8))` (CPU tensors) reaches
`intgemm_forward_dev` with CPU pointers and dies with `CUDA error: an illegal memory access was
encountered`; the CUDA context is then dead for the rest of the process, so every later arm in the
same Python process fails with `rc=2`. Any analysis script or test that forgets `.cuda()` takes the
whole run down, and the stack trace points at the next CUDA call, not at this one.
**Fix** `if not x.is_cuda: return F.linear(x, w)` after the shape check, exactly like
`int_linear8` (`trainer/inttorch.py:206`). Pinned by
`tests/test_oracle_inttorch.py::test_a_cpu_input_does_not_poison_the_cuda_context`.
**If we skip it** One CPU tensor cancels a GPU session with an error nobody can trace back.

## Should fix

24. **`tools/judge.py` silently drops most arms, and an unknown `--control` falls back to the first one**
    (`tools/judge.py:43`, `tools/judge.py:67`)
   - **What this is:** the tool prints "the command, each seed's arm values, and the deltas against the first
     arm or an explicit control" so a number can be pasted into `docs/MEASURED.md` without retyping.
   - **Problem:** `arms()` keeps only names in `("base", "wide", "deep", "fp32", "ternary", "control")` or
     starting with `muon`, so every other arm is discarded without a word. Real queue logs carry `alibi`,
     `lslope`, `gqa2`, `swiglu`, `q8`, `q4`, `int_dw`, `lion_lr10`, `rope`, ... Commands: `python -m
     tools.judge 154` (log holds `base` and `alibi`) prints two `base` rows and no `alibi`, i.e. a partial
     table that looks complete; `python -m tools.judge 173` (log holds `alibi`, `alibi_ctx1024`,
     `alibi_ctx2048`) prints "no val lines found -- read the log by hand". Separately `base = next((v for n,
     v in rows if n == args.control), rows[0][1])` at `:67` silently compares against the first arm when the
     named control is absent: `python -m tools.judge 146 --control gqa2` prints `base 4.7928 +0.0000`, so
     the reader sees a delta against `base` while believing it is against `gqa2`.
   - **Fix:** drop the name allowlist (keep only the `final val` special case) and `raise SystemExit(f"control
     {args.control} not in this log: {names}")` when `--control` is set and missing.
   - **If we skip it:** the tool built to stop mislabelled numbers from reaching the docs omits arms silently
     and mislabels its own baseline.

5. **`--rounds` on `python -m arena.evolve` does nothing** (`arena/evolve.py:441`, overwritten at
   `arena/evolve.py:259`)
   - **What this is:** the CLI advertises `--rounds` ("rounds per habitat per genome").
   - **Problem:** `Rules.rounds` is reassigned from `rounds_early` / `rounds_full` inside the generation
     loop before any scoring, so the value from the flag is never read. `--rounds 4` and `--rounds 1`
     produce the same run. Confirmed by reading every write of `rules.rounds`: the loop at line 259 is the
     only one that survives.
   - **Fix:** either delete the flag and its `Rules(rounds=...)` argument (smallest), or set
     `rules.rounds_full = args.rounds` so the flag means what it says.
   - **If we skip it:** someone tunes the round count, sees no change, and concludes rounds do not matter.

6. **The two must-fix arena bugs have no test** (`tests/test_arena_env.py`)
   - **What this is:** 38 tests cover the observation, the economy, determinism and sharding.
   - **Problem:** none of them round-trips `bootstrap.main`'s saved file, and none fires two shooters into
     one body in one tick. Those are exactly the two bugs that shipped, and both are silent (a file with a
     missing row, an energy count that is 5% too high).
   - **Fix:** two small tests. (a) build a genome, save it through the bootstrap `main` path (or assert the
     saved key set equals `Genome.KEYS`), load it, compare `ws`. (b) the 4-agent two-shooter setup used
     above: assert `stats["kills"].sum() == 1` and no negative `damage`.
   - **If we skip it:** both bugs can come back on the next edit of either file.

13. **WITHDRAWN — the original probe was wrong.** `TensorSource.gen` is a `torch.Generator`
    (`trainer/sources.py:34`), which does have `get_state`/`set_state`; only `ShardSource` holds a numpy
    generator and it already uses `bit_generator.state` (`trainer/sources.py:60-64`). Re-probed:
    `next_batch` returns `(2, 8)`, `state()` returns `['kind', 'gen']`, and a `set_state` round trip
    reproduces the same batch exactly. No defect here.

14. **The fast suite is not reproducible, and it is 30x slower than documented**
   - **What this is:** `python -m tools.check --full` runs `tests` with the fast `-k` filter.
   - **Problem:** that run reported `5 failed, 787 passed ... in 813.03s (0:13:33)`; the immediate rerun
     of the same filter reported `2 failed, 3 passed ... in 24.27s`, and the 3 that passed are tests
     that failed minutes earlier on the same tree — so 3 failures are interference or timing, not code.
     `AGENTS.md` quotes 26.5 s for this subset; I did not find why the gate run took 813 s.
   - **Fix:** name and quarantine the 3 transient tests (they are the ones that passed under `--lf`)
     before trusting any "suite green" claim; investigate the 813 s separately.
   - **If we skip it:** the round-end verdict changes between runs, which is the same as having none.

18. **`code_stamp()` cannot see a change to the update rule** (`bench/control_cache.py:60`)
   - **What this is:** the cache key carries a hash of `CODE_FILES`, so banked controls go stale when
     the code that decides the numbers changes.
   - **Problem:** `CODE_FILES = ("trainer/gctrl.py", "trainer/qat.py", "trainer/loop.py",
     "trainer/model.py")`. `trainer/steopt.py` holds `RuleAdamW` and every `_make_*` rule, so changing
     a rule leaves the stamp identical. Probe: `code_stamp()` = `d85a6912e5c1` before and after
     appending a line to `trainer/steopt.py`.
   - **Fix:** add `"trainer/steopt.py"` (and `trainer/data.py` and `trainer/eval.py`, which decide the
     sampled batches and the val number) to `CODE_FILES`.
   - **If we skip it:** a `rule_*` arm is answered from rows produced by a different rule, which is the
     exact failure `code_stamp` was added for on 2026-11-27.

19. **Two controller arms that differ only in `--g-ctrl-s` share a cache key and an artifact path**
    (`bench/rule_screen.py:184`, `:171`)
   - **What this is:** `_arm_rows` keys the control cache on a signature and `_tag` names the artifact.
   - **Problem:** `run(...)` is given `g_s=args.g_ctrl_s` (`bench/rule_screen.py:225`) and the bump
     width changes the numbers, but `g_s` is not in the `control_cache.signature(...)` call (`:184`) nor
     in `KEY_FIELDS` (`bench/control_cache.py:26`), and `_tag` names the file
     `"{rule}_gctrl{g_target}"` (`:171`). So `--g-ctrl 1.0 --g-ctrl-s 0.05` and `--g-ctrl-s 0.5` in one
     screen reuse the first arm's rows and overwrite its artifact.
   - **Fix:** pass `g_s` to `signature(...)`, add it to `KEY_FIELDS`, and put it in `_tag`.
   - **If we skip it:** a width sweep reports one width twice and reads as "width does not matter".

20. **Nothing checks the fused rule kernel against the rule it implements** (`trainer/steopt.py:130`)
   - **What this is:** on a contiguous fp32 CUDA tensor, `RuleAdamW.step` dispatches to
     `rulestep.step` (a ctypes CUDA kernel, `trainer/rulestep.py:49`, `MODES` = adam/grad/aug) and
     skips the torch implementation at `trainer/steopt.py:145-154`, which is the definition of the rule.
   - **Problem:** `grep -rn rulestep tests/` finds nothing: no test compares the two paths, while every
     `--opt rule_grad|rule_aug` arm on GPU is produced by the kernel. A wrong bias-correction denominator
     or a different decay order in the kernel changes every rule number and no gate sees it. The three
     GEMM kernels have bit-exact tests; this one does not.
   - **Fix:** one test that steps both paths 3 times from the same weights, biases and `wd` and asserts
     `allclose(atol=1e-6)`.
   - **Measured 2026-12-01 (so the risk is bounded, not proven bad):** the two paths were stepped 3 times
     from the same tensors on this GPU, n=4096, every mode — adam `max|dp| 3.58e-07` (rel 2.2e-07),
     grad `2.38e-07` (1.3e-07), aug `3.58e-07` (1.8e-07), with `|dm|, |dv| <= 7.2e-07` on p of order 1.9.
     That is `-use_fast_math` sqrt rounding, so the kernel is not silently wrong today; what is missing is
     the test that would notice the day it becomes wrong.
   - **If we skip it:** the repo's central claim (rule X beats AdamW) rests on an untested kernel.

29. #### `trainer/inttorch.py:206` the kernel's shape contract is refused by a bare reshape error
**What this is** `T % 4 != 0` reaches the wgrad kernel, which returns `rc=1` with an EMPTY error
string; `N % 4 != 0` reaches `pack_t`, which raises `shape '[8, 1, 4]' is invalid for input of size 48`.
**Problem** The module documents only `K % 4` in its `shortcut:` line, and neither failure names the
dimension that is wrong: `T1 N4 K4` printed `intgemm_dw_dev failed rc=1: no error`, `T8 N6 K8`
printed a reshape error from `trainer/inttorch.py:101`. Both are contracts, so both must be said once
at entry.
**Fix** `_check_shape(x, w, dw_int)` raises `ValueError` naming the offending width
(`input width 6 is not a multiple of 4`, `output width 10 is not a multiple of 4`, `the integer wgrad
needs a token count that is a multiple of 4, got 6`). Pinned by
`tests/test_oracle_inttorch.py::test_the_kernel_contract_is_refused_by_name`.
**If we skip it** A wrong-width arm dies with an error that reads like a bug in the packer.

## Nice to have

7. **Dead code: 19 lines that nothing calls** (`arena/env.py:431-438`, `arena/scripted.py:132-140`,
   `arena/nets.py:130-131`, `arena/preflight.py:30`)
   - **What this is:** `Arena._in_zone`, `Arena._zone_dist`, `scripted.a_round_is_won`,
     `scripted.assert_angle_step_is_positive`, `Genome.nbytes`, `preflight.EMPTY`.
   - **Problem:** grepped the whole tree (code, tests, docs, `_tmp` scripts): each name appears only at its
     own definition. `observe()` computes the zone fields vectorised, so the per-agent helpers were left
     behind.
   - **Fix:** delete those six names.
   - **If we skip it:** a reader has to check whether they are used before touching the zone code.

8. **The last-seen marker in the viewer tests the wrong body** (`arena/view.py:152`)
   - **What this is:** the grey ring shows where the player last saw an enemy.
   - **Problem:** the condition is `not vis[1 - human_row]`, which only names the enemy in a 1v1. In
     `play2v2` / `play2v1` the other three rows exist, so the ring appears or disappears with an ally or
     with an arbitrary body.
   - **Fix:** hide the ring when any body of the other team is visible:
     `not vis[arena.team != arena.team[human_row]].any()`.
   - **If we skip it:** a cosmetic wrong readout, no game effect.

9. **`arena/env.py:9` documents the observation as 128 floats**
   - **What this is:** the module docstring says "Observation layout per agent is OBS = 128 floats".
   - **Problem:** `OBS` is 227 after the retina was appended (`RETINA0 = 128`, `RETINA = 96`, plus 3).
     Anything written against the docstring reads the wrong width.
   - **Fix:** say 227, or drop the number and point at `Arena.observe`.
   - **If we skip it:** the next reader trusts a stale width.

23. **`push_out` resolves only one box per pass, so a body can end a tick inside cover**
    (`arena/geom.py:72-114`, called once at `arena/env.py:186`)
   - **What this is:** the docstring says "Resolve circle-against-box penetration, all boxes at once" and
     `_move` calls it exactly once per tick.
   - **Problem:** each pass resolves the single deepest penetration per agent (`argmax` over `touch`,
     `argmin` over `inside`) and then stops. When the chosen exit lands in another box, that box is never
     considered. Probes: 19,105 random non-degenerate box/point placements leave the circle still
     penetrating in 1.18% of cases, worst 12.0 (a full `RADIUS`) for src `(65.5, 28.5)` -> dst
     `(55.9, 28.5)` with boxes `[[45.7,27.4,56.5,35.1],[28.4,9.8,62.1,38.6],[67.9,19.4,95.0,50.8]]`, i.e. the
     `inside` branch teleports across a wall into two other boxes; on 60 `Habitat.sample` maps x 400
     points, 17/24000 (0.07%, worst 1.95) and on `Habitat.open_arena` 10/24000 (worst 12.00). Live play is
     clean: 8 x 600 ticks of 16 random-action bodies in `Habitat.sample` -> 0 of 75,466 live agent-ticks
     penetrating, because physics never moves a body deep into cover in one tick and habitat generation
     keeps a 40-unit lane between pieces (`arena/geom.py:211`).
   - **Fix:** loop the push until clear, bounded: `for _ in range(4): px, py = push_out(...); if not
     penetrating: break` inside `push_out` (keeps the vectorised pass, costs nothing when clean).
   - **If we skip it:** only a future teleport, respawn or hand-built map can put a body inside cover, and
     then it walks through walls and `blocked()` disagrees with its position.

25. **`python -m tools.timer report` crashes once a task was estimated at 0 minutes**
    (`tools/timer.py:139`)
   - **What this is:** the timer that calibrates estimates, so the next estimate can be multiplied by the
     measured ratio.
   - **Problem:** `ratios()` skips rows whose `est_min` is 0 (`if r.get("est_min") and r.get("actual_min")`),
     and `report()` then calls `statistics.median(overall)` unconditionally: one `start --est 0` followed by
     `stop` makes every ratio vanish and `report` dies with `StatisticsError: no median for empty data`.
     `--est` is a plain `type=float`, so 0 is accepted. Proved with the two functions on `rows = [{"task":
     "t", "kind": "coding", "est_min": 0, "actual_min": 1.2}]` -> `ratios` `[]` -> `median` raises.
   - **Fix:** `start` rejects `est_min <= 0`, or `report` prints "no estimates to calibrate" when `overall` is
     empty.
   - **If we skip it:** the calibration tool itself dies with a traceback and the history stays unusable until
     the row is hand-edited.

26. **Vulture sweep: 83 dead function lines, 9 dead constants, 3 dead branches** (`vulture 2.16
    --min-confidence 60`, every hit re-checked with ripgrep across code, tests, docs, `wasm/`, `kaggle/`)
   - **What this is:** code that only its own definition references.
   - **Problem:** dead functions, each grepped with `rg -F` and found at its definition plus `docs/SKELETON.md`
     only (SKELETON is generated from the definitions, so it is not a caller): `bench/dedup.py:158`
     `bucket_report` (26 lines), `trainer/determinism.py:59` `assert_gpu_reproducible` (14), `bench/mathlab.py:351`
     `_attn_inputs` (13), `bench/sysmodel.py:80` `fit_loss` (11), `bench/tel_mine.py:42` `_ridge` (5),
     `bench/repair_reach.py:41` `scores_from_log` (4), `wasm/export_model.py:78` `int8_rows` (3), `zoo/wrt.py:93`
     `to_tokens` (3), `bench/tokenizer.py:32` `encode_file` (2), `bench/tool_controls.py:51` `_ridge` (2).
     Dead constants, one reference each: `arena/bootstrap.py:30` `NEAR`, `arena/env.py:31` `HITSCAN`,
     `bench/alloc.py:23-24` `KAPPA_MUON`/`KAPPA_ADAM`, `bench/data_guard.py:22` `TRAIN_FLAGS`,
     `bench/knob_law.py:25` `GATE_LOCATE`, `bench/law_check.py:27` `TOL_LAW`, `bench/train_once.py:79`
     `BY_NAME`, `bench/trit_pack.py:22` `BITS_PER_TRIT`, plus `arena/preflight.py:30` `EMPTY` from finding 7.
     Dead branches: `bench/lmeval_suite.py:67` and `wasm/bundle_page.py:62` are `... if False else ...`
     ternaries (the live arm is the one that runs, so both are behaviour-neutral), `bench/muon_shape.py:95` has a
     `return 0` after `return main(...)`. Kept on purpose: `NEAR` and `HITSCAN` document a teacher radius and a
     projectile decision in their comment.
   - **Fix:** delete the ten functions and the seven leftover constants; keep `NEAR`/`HITSCAN` comments by moving
     them into the code they describe. Delete the two dead ternary arms and the trailing `return 0`.
   - **If we skip it:** ~100 lines of decoy code around every `bench/` file that already has a real `_ridge` or
     `fit_loss` path.

27. **`tests/test_p_decay.py:12` never asserts the amplitude it fits**
    (`tests/test_p_decay.py:9-13`)
   - **What this is:** the only test of `bench/p_decay.py::fit`, the fitter behind the persistence-decay law.
   - **Problem:** it builds `y = p_inf + a*exp(-rate*t)`, then asserts `got_inf`, `got_rate` and `rms`, while
     `got_a` is unpacked and never checked (vulture: unused variable `got_a`, 60% confidence). A `fit` that
     returned a decade-off amplitude with a right floor and rate would pass. Concrete: `fit` returning
     `(p_inf, a*10, rate, 0.0)` passes all three assertions.
   - **Fix:** `assert abs(got_a - a) / a < 0.25`.
   - **If we skip it:** the law's amplitude column is unguarded by any test.

## Falsifier: the exact (decodable) decode path, 2026-12-02

Question: can this repo's ternary byte LM be decoded within the Hutter Prize clock (1e9 bytes in 50 h on
one core = 5,556 B/s), and at what bpc? Answer: the bpc mystery was a bug (finding 30, fixed); the clock
is 8.6x out of reach at this model size, which is now measured rather than assumed.

**Finding 30 (FIXED, Must fix) `trainer/model.py:265` `cached_static` and `:285` `cached_chunk` drop the
ALiBi distance term.** Both built a boolean causal mask (`allow = arange(ctx) <= off`) and fed it to
`scaled_dot_product_attention`, while `_fwd`/`cached` add `-_slopes()[h] * (qpos - kpos)`. Every rung in
`trainer/configs.py` uses `pos_enc="table"`, so `tests/test_kv_cache.py` passed on all of them and nothing
reached the alibi case. Measured on `_tmp/enwik8_d384_30k.pt` (d 384, 6 layers, ctx 512, alibi) at prefix
lengths 32/33/64/100: max |logit diff| **5.57 / 5.08 / 5.32 / 6.40** against the uncached forward, while
`forward_cached` (the dynamic path) read 6.7e-06 / 1.7e-05 / 4.3e-06 / 1.1e-05. That is the whole reason
`zoo/byte_lm_archive.py --exact` coded 5.3020 bpc where the windowed path read 1.1855. Fix: build the same
bias `_alibi` builds, masked to `-inf` above the diagonal. After it, both paths read **9.5e-06 / 1.3e-05 /
4.3e-06 / 1.0e-05**, the one-step bpc equals the windowed bpc exactly (5.2631 == 5.2631 on a cold 128-byte
slice), and `tests/test_kv_cache.py::test_static_cache_carries_the_alibi_distance_term` pins it (the same
file's chunk test only ever ran on `table`).

Throughput, one CPU core, ctx 512, `forward_cached_static`, batch = independent windows:

| engine | batch | ms/step | B/s |
|---|---|---|---|
| PyTorch fp32 | 1 | 8.90 | 112 |
| PyTorch fp32 | 32 | 79.3 | 403 |
| PyTorch fp32, 4 threads | 32 | 53.5 | 599 |
| `wasm/hst.c` int8 (Node) | 1 (tied to the wasm build) | 1.56 | **643** |

Gate is 5,556 B/s, so the shipped C kernel is 8.6x short at 6.3 M parameters, and throughput scales with
parameter count: fitting the clock with this architecture needs a model of ~0.7 M parameters, which cannot
reach the 0.86 bpc a pure neural net needs (our 6.3 M parameters reach 1.50). Verdict recorded in
`docs/HUTTER.md` (deleted 2026-12-04; the numbers stay in `docs/MEASURED.md`): the decoder is fixed and no longer the blocker; quality per parameter is, by roughly an
order of magnitude, and the two constraints (clock, bpc) cannot both be met by scaling this model down.

Falsifier scripts: `_tmp/falsify_decode.py` (parity + one-step bpc + rate), `_tmp/fake384.npz`/`.bin` (same
shapes with LayerNorm, because `wasm/export_model.py` refuses `norm="rms"`: `KeyError: 'blocks.0.ln1.bias'`
at `wasm/export_model.py:134`, which is a real gap for any future rms export but is not a bug in a shipped
path). Verified: `pytest tests/test_kv_cache.py tests/test_model_lslope.py tests/test_model_subln.py
tests/test_wasm_export.py tests/test_export.py -q` -> 34 passed, then 7 passed after the new test.


## Checked and clean (do not re-audit)

- `tools/sched.py`: reconcile saves the doc when it notes anything (`:417`), `launch` persists
  `running` + `adopted=False` before spawning (`:443-461`), `_start_ready` re-reads and counts live
  children before every launch (`:780-800`), the per-write temp name is in place and
  `tests/test_sched.py::test_concurrent_writers_never_lose_an_entry` covers a truncated temp file. The
  remaining lost-update window is finding 16, not this.
- `trainer/loop.py` optimiser math matches the Muon reference (`m.mul_(momentum).add_(g)`, then
  `upd = newton_schulz5(g + momentum*m)`): no bias correction in the 1-D/Adam fallback (Muon's
  documented behaviour), NS normalises by the Frobenius norm and transposes when `size(0) > size(1)`,
  `lr_at` reaches full LR at `step == warmup` and floors at `min_lr_frac`.
- `trainer/qat.py`: `ternary_ste` returns exactly `quantize_ternary`'s grid with identity gradient,
  even-level codes are half-integers (`round(scaled-0.5)+0.5`) and `absmax_ste` clamps to
  `2**(bits-1)-1` levels, matching what export stores. Its `ef` cache keyed on `w._version` would go
  stale under a fused kernel write, but `train.py` never enables `ef` and no rung sets `tied=False`,
  so the tied-head asymmetry (a non-tied head would be ternarised by `apply_qat`, the tied one stays
  fp32) is unreachable today.
- `trainer/model.py`: the MTP term is aligned (`out2[:, :-1]` against `targets[:, 1:]`, one token
  further ahead than the base `head_nll(out, targets)`), `new_cache` allocates one K/V per DEPTH step
  and `forward_cached` loops `i % cfg.layers`, `chunked_ce` and `mtp` are mutually refused in
  `ModelCfg.__post_init__`.
- `trainer/data.py`: `Shards.batch` samples shards proportional to length and never crosses one,
  `usable = sizes > seq_len + 1` so `y = data[idx+1]` is always in range, and `open_shards` prices the
  RAM cache before loading. `trainer/eval.py::eval_loss` is token-weighted and restores `train()`.
- `trainer/steopt.py` torch path is covered by `tests/test_steopt_rules.py` and
  `tests/test_rule_math.py`; the CUDA kernel path is finding 20.
- `tools/jobs.py::_parse` sums every pytest count in the log, which would mis-gate a multi-stage job
  that runs pytest twice — no registered job does (`verify` runs ruff then pytest), so not a finding.
- `trainer/export.py`: refuses `pos_enc=lslope` with a `SystemExit`, stores `meta_cfg`, handles the alias
  and the `mtp.` exclusion, and `verify()` round-trips the artifact.
- `trainer/train.py:465::_refuse_silent_flags` still guards `--boundary`, `--dampen`, `--ns-steps` and
  `--step-mask*`; the new `final val` print (`:701`) does not match the `SEED_VAL` regex
  (`tools/jobs.py:40`), so parsing is unaffected.
- `make_optimizer` (`trainer/loop.py:207-209`) sends only `p.dim() >= 2` to weight decay, so lslope's 1-D
  `log_slope` is not decayed.
- wasm v3 header parity holds: `wasm/export_model.py:110-112` writes `<7i` version 3 then
  `<4i` tied/swiglu/emb_bits/alibi, `wasm/hst.c:96-97` refuses `version != 3`, the alibi slopes
  `fexp(-8.0f*(h+1)/n_heads*0.6931472f)` equal the model's `2.0**(-8.0*h/heads)`, and all four callers
  check the returned byte count (`wasm/prose_eval.mjs:40`, `wasm/bench.js:33-34`, `web/halfstep.html:175`,
  `web/index.html:94`).
- `bench/kv_int8.py`'s wrapper now forwards `orig(x, offset)`; `kaggle/kernel/train.py:194-195` forwards
  `--pos-enc`; `torch.load` uses `weights_only=True` everywhere except bench one-offs loading their own
  checkpoints.
- Hypothesis properties that hold (throwaway probes `_tmp/hypo_props.py`, `_tmp/hypo_props2.py`):
  `unpack_ternary(pack_ternary(w))` keeps codes and gamma with the sign of every weight and gamma > 0;
  `unpack_lut_word` agrees with `unpack_codes`; q158 pack/unpack round-trips for 1-12 x 1-40 shapes;
  `unpack_bitcos(pack_bitcos(c)) == c`; `trainer/export.py` re-export is idempotent (MEASURED:2111 holds);
  `TinyLM` is causal (full-logit prefix == short-context logits) for pos_enc table/rope/alibi x
  {plain, swiglu, subln, qk_norm, n_kv=1, share_attn, n_experts=2}; `Shards` sample keeps `y == x+1`;
  `lr_at` never exceeds base lr (steps inside warmup legitimately sit below `min_lr_frac`, by design).
- `ruff check .` with the project `ruff.toml` is clean; `--select ALL` statistics are style-only
  (ANN001 3807, S101 1580, D103 1345, T201 1297, UP031 1185, PLR2004 859), so no bug rule is disabled.
  `pyright` is not installed on this box, so no type-check pass was run.
- Observed, not findings: `tools/kaggle_drive.py:180,185,198` `read_text()` without `encoding=`, on
  `kernel-metadata.json` and `train.py` only; `kaggle/out/` and `kaggle/fresh/` are near-duplicate copies
  of `trainer/` (~17.5k lines), the largest single lean candidate in the tree.

- `zoo/midi_render.py::render` unpacked `(tick, pitch, vel)` while `bench/midi_corpus.parse` yields
  `(tick, note, vel, duration, channel)`, so every render died on `ValueError: too many values to unpack`.
  Fixed to read the 5-tuple and to use the note's own duration (capped at 2 s, never shorter than `hold`);
  pinned by `tests/test_midi_render.py`.
- `trainer/qat.py::QATLinear.quantised` recomputed the ternary grid on every decode step: 81% of the
  decoder's 69 ms/byte (`cProfile`, `logs/prof_exact.log`). Cached per `weight._version` under `no_grad`,
  6.7x faster, archive bytes identical; pinned by
  `tests/test_qat.py::test_inference_caches_the_grid_and_invalidates_on_a_weight_change`.

## Tool sweep (2026-12-02): bandit, pyright, vulture, hypothesis

Ran over every Python file in the repo except `_tmp/`, `data/`, `_sched/`.

- **ruff 0.16.10** with the project `ruff.toml`: clean. `--select ALL` shows only style rules (ANN001 3807,
  S101 1580, D103 1345, T201 1297, UP031 1185), so no bug-bearing rule is switched off.
- **pyright 1.1.414** over `trainer arena tools bench zoo wasm`: 313 errors in 270 files, dominated by
  `reportArgumentType` 92, `reportCallIssue` 43, `reportAttributeAccessIssue` 42, `reportOptional*` 74.
  Triage of the crash-shaped ones found two real bugs (21, 22) and one false positive per file elsewhere:
  `arena/geom.py:224` `spawns` unbound needs `tries=0`, `trainer/rotate.py:130` `a` is only read under
  `if caught`, `zoo/cifar.py:156` needs `--epochs 0`, `bench/{p_decay,scaling,compress_ref,fn_price,
  discover,train_once,lmeval_suite,pattern_mine}.py` are one-off scripts off verified paths, and
  `trainer/model.py:400` "Tensor is not callable" is a stub artifact (`head_weights` is a plain method).
- **bandit** (`-x ./_tmp,./data,./.git,./_sched`): 1698 issues, **no true security finding**. Every class was
  opened, not just counted: B101 assert 1586 (tests), B603/B404 subprocess 60, B106 "hardcoded password" 19
  (all of them `next_pass="..."` prose kwargs in `tools/jobs.py`), B607 partial path 9, B614
  `torch.load(weights_only=False)` 9 (own checkpoints: `bench/{byte_price,checker,damage_ladder,mass_spread,
  p_closed,quant_damage,quant_physics,thresh_law,trit_pack}.py`), B324 sha1/md5 6 without
  `usedforsecurity=False` (`bench/control_cache.py:60`, `bench/dedup.py:62`, `bench/discover.py:317`,
  `tests/_nvcc.py:28,71`, `tools/kaggle_drive.py:35` — cache keys only), B311 random 5, B102 exec 2
  (`bench/mathdump.py:456,465`, self-generated `_tmp/math/*.py`), B310 urlretrieve 1 (fixed URL), B107 1
  (`bench/slope.py:58` `paired(base_token="bnd")`).
- **vulture** (`--min-confidence 60`, then 80): findings 26 and 27. At 80% only five hits, and three are false
  positives (`tests/conftest.py:6` `pytest_sessionstart(session)` param is required by pytest;
  `tests/test_ddp.py:67` `nprocs` is a `fake_spawn` signature; `bench/lmeval_suite.py:67` and
  `wasm/bundle_page.py:62` are behaviour-neutral dead ternary arms).
- **hypothesis 6.170.27** (`hypothesis.extra.ghostwriter`, `python -m hypothesis` has no `__main__` so the CLI
  form is unavailable): 6 generated modules, 27 tests, 12 fail and **every failure is an out-of-contract
  input**, i.e. no new bug: a scalar instead of a 4-tuple box, a 0-d `px` to `push_out`, 0-row arrays to
  `pack_codes`/`pack_ternary`/`pack_bitcos` (`ValueError: cannot reshape array of size 0 into shape
  (0,newaxis,4)`), `encode_value` outside `{-1,0,1}`, `unpack_lut_word` outside 0-255, and queue dicts
  missing `"entries"`/`"status"`. Hand-written properties hold: `unpack_ternary(pack_ternary(w))` keeps
  signs and gamma, `unpack_lut_word` agrees with `unpack_codes`, q158 round-trips, `TinyLM` is causal for
  every real config, `Shards` keeps `y == x+1`, `lr_at` never exceeds the base rate, and `export` re-export
  is idempotent.

## MEASURED.md damage assessment (2026-12-01)

Question: `docs/MEASURED.md` is 10,069 lines / 309 `##` sections / 652,909 bytes; how much of it do the
findings above invalidate? Method: a claim is damaged only if a RECORDED run took a buggy path, so each
finding was traced to the flags and scripts its sections cite, and the two paths the doc leans on hardest
(nan-checked kernels, rotation) were re-tested rather than assumed.

| finding | recorded claim it could touch | verdict |
|---|---|---|
| 1, 2, 3, 4, 8 (arena) | none in this file: `grep champion_imit` = 0 hits, arena numbers live in `docs/ARENA.md` | all bootstrapped-champion results in ARENA.md are void (they were measured on a genome that cannot turn or fire); 1v1 `arena.evolve` results are not affected |
| 10 `zoo/arena_law` `cells=0` | line 9718 zoo table | script is dead today (`TypeError: Arena.__init__() got an unexpected keyword argument 'cells'`); the table was measured before the kwarg was removed, so the numbers are historical and not reproducible until the one arg is deleted |
| 11 `_paired_gate` | job gates `t15.6-ref` (`tools/jobs.py:243`, `_paired_gate(0.05, "adam")`) | reads the FIRST `paired vs adam` line, i.e. `grad` (-0.1035) rather than `grad_bnd0.5` (-0.1607). Both pass the 0.05 gate, so no MEASURED number flips; the gate never checks “beats both single arms” |
| 12 KV/token | line 10042 shipped-artifact card | card is right (8 layers = 8 depth): 2 x 8 x 8 x 64 x 2 x 2 = 32,768 B/token. Only multi-depth artifacts (combo, loop4) are under-reported |
| 15 `--depth` | every depth citation (lines 420, 1256, 1428, 2321) | all four passes `--layers N --depth M` together, so none is affected; the bug bites only a future `--depth`-only arm |
| 17 StepMask resume | `logs/train_resume.log` (the hero run resumed at step 90,000) | that run is `--qat acts` with no step-mask flags, so no recorded number used the restarted schedule |
| 18, 19 control cache | the rule screens | banked rows in `logs/controls.json` carry `"code": "5b38bd749575"`; today's stamp is `d85a6912e5c1`, so nothing can silently reuse them now. The hazard is between two steopt-only edits, and no section is proven to rest on such a row |
| 20 fused rule kernel | 59 rule/controller sections | re-tested today (see finding 20): equal to the torch definition to 2.2e-07 relative. Not damaged |

Lane census of the 309 sections (title keywords, so approximate): rule/controller 59, quant/KV 42,
train/arch 37, speed/kernel 24, queue/tools 11, kaggle/remote 9, zoo 4, arena 1, other 122.

**Verdict on the doc:** two sections need an edit (the zoo table at 9718 cannot be re-run until finding 10
is fixed, and the ARENA.md champion results are void); one gate is wrong (11) without changing a recorded
number; one number is under-reported for non-shipped artifacts only (12). No MEASURED number was found
wrong by any of the 29 findings. The largest exposure — 59 sections resting on `rule_*` arms — was
re-tested and is clean to float noise. What remains is structural risk (an untested kernel, a cache key
blind to `trainer/steopt.py`), not a known-wrong measurement. This is not a proof for all 309 sections:
122 are unclassified by lane and none were re-derived.

## Nukeproof hardening (2026-12-02)

Protocol: no `if`/`try` added to a hot loop; correctness carried by contracts, oracles, stateful fuzzing and
mutation testing. Tests live in `tests/`, throwaway harnesses in `_tmp/` (there is no `throwaway/` package
in this repo). Hypothesis budget is cuttable with `HYP_MAX` (e.g. `HYP_MAX=25 pytest tests/test_oracle_*.py`
runs the whole oracle set in ~12 s), because a mutation sweep pays that cost per mutant.

1. **Oracle tests (Layer 2).** `tests/test_oracle_q158.py` (spec-level pack/unpack vs `trainer/q158.py`),
`tests/test_oracle_packers.py` (`trainer/q158.py::pack_codes` vs `wasm/export_model.py::ternary_codes` — the
two independent packers must emit identical bytes), `tests/test_oracle_codec_and_sampler.py` (information-theoretic coder oracle: round trip plus
`len(blob)*8 <= bits + 40`, and a `RuleBasedStateMachine` over `trainer/data.py::Shards`: `y == x+1`, rows contiguous, a crop never crosses a shard boundary), and
`tests/test_oracle_geom.py` (scalar slab/penetration/circle oracles vs `arena/geom.py`, plus a pin test for
the ray tie rules). All pass. The sampler fake tokenizer must hand out GLOBALLY INCREASING ids, otherwise a
crop that straddles a shard boundary is invisible — a byte-valued fake cannot see it.

2. **Invariant violations found (all reported before the fix).**
   - `arena/geom.py::push_out` violated its contract (finding 23): one pass resolves only the deepest box, so
     a body pushed out of one wall lands inside its neighbour. FIXED: the pass body is now
     `_resolve_once(px, py, radius, b) -> (px, py, still)` and `push_out` repeats it at most 4 times, breaking
     when nothing is left penetrating. The break threshold is 1e-3 of depth, not "any overlap", because a body
     resting exactly at the radius reads as +1e-4 px of float32 penetration and would re-enter every tick
     (measured: 140.8 us/tick without the threshold, 103.0 with it, against 100.7 for the old one-pass code —
     so the loop costs ~2% and only when a body is actually squeezed).
   - 20,000 random placements: old code left 3 penetrating (worst 17.12), fixed code 2 (both are box layouts
     where no clearing position exists: two boxes closer than a body's 24-unit diameter). `Habitat.sample`
     keeps lanes of 40 (`arena/geom.py:216`), and 75,466 live agent-ticks in generated habitats show zero
     penetration, so the unreachable residue is a generator gate, not a resolver bug.
   - `ray_circles` had NO test at all: a `fx = cx - ox` -> `cx + ox` mutant survived the entire suite. Its
     oracle found two unstated rules the code relies on: a body centred on the shooter returns a NEGATIVE
     distance (`t = proj - sqrt(...)`), and a body exactly on the circle boundary is a miss. Negative distance
     is harmless because both callers only compare (`arena/env.py:236`, `arena/env.py:386`), so the oracle
     accepts point blank as "hit, distance <= 0" instead of claiming the code is wrong.
   - `ray_boxes` had no broadcast test: `lead = (1,)` -> `(2,)` survived, because every existing test cast one
     ray. FIXED by `test_ray_boxes_broadcasts_over_many_rays`.
   - Layer 3 stateful fuzzing: `tests/test_resume_contract.py` (checkpoint round trip, a resumed run
     reproduces the same losses, `StepMask` counter and source state) and the `Shards` state machine.
   - Layer 5 guards: `tests/test_numerical_guards.py` asserts finite loss, a live gradient on every 2-D
     weight, same-seed determinism, and that `FLOAT_OPS_STRICT=1` raises on a poisoned weight through
     `Annotated[int, Is[...]]`/beartype at the boundary.

3. **Production fixes in this wave** (beyond `push_out`):
   - finding 17: `trainer/loop.py::StepMask.state_dict` now carries `step_n` (and `load_state_dict` accepts a
     bare optimizer dict from old checkpoints), so a resumed step-mask arm no longer restarts its schedule.
   - `trainer/loop.py` raises `FloatingPointError("loss is not finite at this step ...")` when the gradient
     norm or loss stops being finite and `FLOAT_OPS_STRICT=1`.
   - finding 10: `zoo/arena_law.py:36` passed `cells=0` to `Arena`, which has no such argument, so both
     `tests/test_zoo_arena_law.py` tests died on `TypeError` and the round-end gate was red. Dropping the
     keyword fixed it (2 passed); the rest of `Arena`'s signature was already right.
   - finding 15: `trainer/train.py:206` applied `--depth` only inside `if args.layers:`, so `--depth 12` alone
     trained the rung's depth (0). Now `if args.layers or args.depth:` with
     `layers=args.layers or cfg.layers, depth=args.depth or args.layers or cfg.layers`, pinned by
     `tests/test_train_flags.py::test_depth_alone_is_not_dropped`.
   - `trainer/train.py::_refuse_silent_flags` refuses negative `--batch/--seq/--eval-every/--save-every`,
     `--thresh` outside [0, 1], and treats `--ns-steps 0` as a real arm instead of dropping it.
   - `tests/conftest.py::pytest_sessionstart` returns early when `FLOAT_OPS_SKIP_NVCC=1`: the three CPU GEMM
     verifiers cost 31 s per mutant, which dominates a sweep.

4. **Mutation testing (Layer 4).** `_tmp/mutate.py` tokenizes a target, flips comparisons/`and`/`or`/small int
literals one at a time, `compile()`s each mutant, runs a per-target pytest selection in a throwaway COPY of
the repo (`_tmp/mutrepo`, `HYP_MAX=25`, `FLOAT_OPS_SKIP_NVCC=1`), and restores both trees in a `finally`. The
copy is rebuilt for every target: a stale copy silently runs the OLD tests and its survivors mean nothing.
| target | mutants | killed | survived | timeouts |
|---|---|---|---|---|
| `trainer/q158.py` | 25 | 25 | 0 | 0 |
| `bench/codec.py` | 30 | 27 | 0 | 3 |
| `arena/geom.py` | 38 | 31 | 7 | 0 |
| `trainer/inttorch.py` | see below | — | — | — |

Timeouts count as detected (the mutant hangs the suite). All 7 `arena/geom.py` survivors are EQUIVALENT, not
gaps: three are `reshape(-1, ...)` -> `reshape(-2, ...)`, and numpy accepts any negative integer as the
inferred dimension (`np.zeros((4,)).reshape((1,-2)).shape == (1,4)`); two are `<` -> `<=` on
`np.abs(dx) < 1e-9`, which differ only when a direction cosine is exactly 1e-9; two are `perp2 > r2` ->
`>=` / `proj < 0` -> `<=` in `ray_circles`, which differ only for a ray exactly tangent to a body. Before the
oracle tests, `arena/geom.py` survivors included the real `cx - ox` sign flip and the broadcast lead — those
are now killed. (The sweep above ran before the last tightening of the circle oracle, which was widened to
skip the float32 tie region — a body centred on the shooter, |proj| < 1e-6, tangent circles — so the survivor
list is a statement about those inputs, not about untested code.)

5. **`trainer/inttorch.py` (the last Layer-2 hole).** `tests/test_oracle_inttorch.py` proves the oracle
itself with `torch.autograd.gradcheck` (on the float64 form of `x @ (codes*gamma).T` — the integer op is
piecewise constant, so gradcheck cannot be pointed at it), then compares the kernels against that spec:
forward against the quantised-operand matmul (< 1e-5), dX at quantisation level (< 5e-2), fp32 dW exact
(< 1e-6), `dw_int=True` (intgemm_dw_dev, previously pinned by nothing at all) against per-tensor-quantised
operands (< 1e-5) and against the fp32 matmul at real shapes (measured 1.34-1.49 e-2, gate 3e-2), the int8
head path (< 1e-5), and bit-level determinism of the integer path. The sharp invariant: with
`dy = e_n`, dX must equal `gamma_n * codes[n]` EXACTLY (0.0 for ternary, 7e-8 for int8) — that kills any
packing transposition, scale swap or lane reorder, which the wide quantisation tolerances cannot see.
The wgrad kernel needs `T % 4`, which the docstring did not say and the C guard reports as
`rc=1: no error`; `N % 4` surfaced as a bare reshape error from `pack_t`. Both are now refused at entry
(finding 29), and a CPU tensor is no longer fed to the CUDA kernel (finding 28).

## Fix wave (2026-12-02): what changed and what pins it

Ordered by the number the finding carries. Each line is the fix and the command that shows it works.

- **1, 3** `arena/bootstrap.py`: `save_genome()` writes `ws`, so a bootstrapped champion can turn on bearing
  and fire; the exact-head trigger separates the angle gain (`TRIGGER_GAIN = 1000.0`) from the range slack,
  which moved the window from 37 deg at 140 px to 5.8-7.4 deg at every range. Pinned by
  `tests/test_arena_env.py::test_the_exact_head_fires_only_inside_its_window` (5 angles x 4 ranges plus a
  save/load round trip).
- **2** `arena/env.py::_fire`: `if not self.alive[target]: continue` inside the volley loop, so a corpse is
  dealt `min(DAMAGE, hp)` once. Pinned by `::test_a_corpse_is_hit_at_most_once_per_tick`.
- **4** `arena/view.py::_setup`: the viewer paints `arena.camo` from each policy's `camo` (only `Arena.run`
  used to). Pinned by `::test_the_view_paints_the_genome_it_loads`.
- **5** `arena/evolve.py`: the dead `--rounds` flag is gone (it was overwritten from
  `rounds_early`/`rounds_full` before scoring).
- **7, 26** dead code deleted: 19 arena lines plus the vulture list — 10 dead functions (~83 lines incl.
  `bench/dedup.py::bucket_report`, `trainer/determinism.py::assert_gpu_reproducible`,
  `bench/mathlab.py::_attn_inputs`, `bench/sysmodel.py::fit_loss`), 8 dead constants
  (`bench/alloc.py` `KAPPA_*`, `bench/data_guard.py` `TRAIN_FLAGS`, `bench/knob_law.py` `GATE_LOCATE`,
  `bench/law_check.py` `TOL_LAW`, `bench/train_once.py` `BY_NAME`, `bench/trit_pack.py` `BITS_PER_TRIT`) and
  3 dead branches (two `... if False else ...` ternaries, one unreachable `return 0`). `ruff check .` clean.
- **8** `arena/view.py:152`: the last-seen ring tested the wrong row in 4-body modes.
- **9** `arena/env.py` docstring: OBS is 227, not 128.
- **11** `tools/jobs.py`: `_paired_gate`/`_horizon_gate` take an `arm` name, gate EVERY matching row and
  report the worst, and `PAIRED` captures the treatment from the line rather than assuming `adam`. The job
  registry pins `arm="grad_bnd0.5s0.05"` on `t15.6-ref`, `"grad"` on the horizon jobs and
  `"adam_bnd0.9315s0.05"` on the lever jobs. Pinned by 3 tests in `tests/test_jobs.py`.
- **12** `bench/artifact_metrics.py::kv_bytes_per_token` counts `cfg.depth` passes (8192 B/token for the
  combo artifact, not 4096).
- **14** the stale "26.5 s / full suite 74 s" claim in `AGENTS.md` is replaced with the measured 160 s subset
  and the named offenders (`test_mre_law` 76 s, `test_controller` 103 s train real runs).
- **16** `tools/sched.py`: a file lock (`locked()`) around every read-modify-write, `_update()`,
  `launch(eid)` re-reading the row under the lock and refusing one that is no longer queued, `finish(eid)`,
  and the CLI verbs. Pinned by
  `tests/test_sched.py::test_a_cli_add_survives_a_tick_that_read_the_queue_first` and
  `::test_concurrent_adds_never_share_an_id` (6 processes, ids 1-6).
- **18, 19** `bench/control_cache.py` stamps `trainer/steopt.py`; `signature()` merges screen-only knobs
  (`g_s`, `dev`, `opt`) so two widths cannot share a cache row or an artifact path.
- **20** `tests/test_rulestep.py` compares the fused kernel with the torch rule for `adam`/`grad`/`aug`:
  agreement 1.2e-07 to 2.4e-07 against an atol of 2e-06, while a wrong twin (grad vs aug) measures 1.5e-05.
- **21, 22** `trainer/rotate.py::require_exact` refuses `--rot` with `n_experts > 1`, `n_kv < heads`,
  `pos_enc="rope"` or `subln` before touching a parameter; `tests/test_rotate.py` pins all four refusals.
- **24** `tools/judge.py` prints every arm (the allowlist silently dropped alibi, gqa2, swiglu, q8, rope)
  and raises when `--control` names an absent arm.
- **25** `tools/timer.py::report` refuses to take a median of an empty set.
- **27** `tests/test_p_decay.py` asserts the fitted amplitude.
- **31** `wasm/bench.js` printed `params 29,639,680` for every model and derived its G-MAC/s from it, so a
  6.3M byte model was reported as 29.6M. It now reads `[magic, version, vocab, ctx, d, layers, heads, ffn]`
  from the HST2 header with a `DataView`; `node wasm/bench.js --model _tmp/fake384.bin` prints
  `params 6,301,440 -> 4.78 G-MAC/s` and `web/model.bin` prints 29,377,536. (`hst_layers(int)` in
  `wasm/hst.c:275` is a setter, not a getter, which is why the count has to come from the file.)
- **32** `tests/test_oracle_geom.py::test_ray_boxes_matches_the_scalar_slab_test` fuzzed float64 box coords
  against a kernel that receives float32: near a tangent (dx 0.0073 here) one ulp of a box edge is
  amplified by 1/|cos| = 136 and moved a hit by 2.4e-3, past the 1e-3 gate. The oracle now rounds the
  boxes to the same float32 values the kernel got. 3,000 examples pass.
- **PLAN T2's premise was wrong, not the code** (2026-12-02, while writing the T2 row): the plan said
  "E=1..5 at `small`, same shard order", but `trainer/data.py:149 Shards.batch` picks a shard by
  size-proportional `gen.choice` and draws random start offsets, so the loader has no epoch order to hold
  fixed and a second pass is statistically identical to the first. Recorded in the T2 row of
  `docs/PLAN.md` as a loader feature the curve needs, rather than silently measuring something else.

Round-end gate after the wave (see the `Not checked` tail for what was and was not executed).

Verdict: fix 1 first — every number measured from `champion_imit.npz` is void until the `ws` row is saved;
fix 10 in the same pass, because it keeps the round-end gate red and costs one line. In the harness lane the
three one-liners that unblock measurements come first: 15 (depth arms are silently the baseline),
17 (every resumed step-mask arm restarts its schedule) and 16 (the queue can drop a command), then 18 and
19 so a cached control cannot answer for code or a width it never ran, 21/22 so `--rot` refuses the
three configs it cannot rotate instead of crashing or silently changing the model, and 24 so the judging
step stops dropping arms. Per `MEASURED.md`
damage assessment above, no recorded number was found wrong; two sections need an edit.
Lean: -19 lines, -0 dependencies possible (plus ~17.5k duplicated lines in `kaggle/out|fresh/`), and ~100
more lines that vulture found dead — all of those are now deleted (findings 7 and 26).
Not checked: `kaggle/` beyond the `--pos-enc` forward, the `bench/` one-off scripts at runtime (they were
read, pyright'd, bandit'd and vulture'd, but not executed), `trainer/rulestep.py`'s kernel body (equal to the
torch rule in a 3-step, 3-mode, 4096-element probe; finding 20 is about its missing test), `arena/nets`
beyond the loader, the web page layouts, the 122 unclassified sections of `docs/MEASURED.md` (lane counts
and the table above come from titles and keyword greps, not from re-deriving the numbers), and `docs/`
beyond the arena pages and `LINEUP`. Ran
`python -m pytest tests/test_arena_env.py -q` (38 passed), the four probes in findings 1-4 and 8, the `--lf`
rerun in finding 14, the `read_cfg`/`kv_bytes_per_token` probe in finding 12, the `--depth` parse probe in
15, the stale-queue probe in 16, the `StepMask` save/load probe in 17, the `code_stamp` probe in 18, the rotation equivalence matrix and the
`--rot --experts` CLI crash in 21/22, and the 3-mode rule-kernel comparison in 20;
no evolution or training run was started.

## Fix wave 2 (2026-12-02, the training-2.0 range): bugs found while building the plan's parts

Not found by a sweep; each one bit while a plan item was being executed, which is why it is worth recording.

1. **`zoo/byte_lm_archive.py` indexed one past the array on an exact-size `--n`.** `--n 102399` on a
   102,399-byte file died `IndexError: index 102399 is out of bounds for axis 0 with size 102399` at
   `zoo/byte_lm_archive.py:190` in `enc_x.write(cum[sym], cum[sym + 1], total)`: the exact path needs one byte
   of lookahead to score the last symbol. Now `zoo/byte_lm_archive.py:174-177` clamps `args.n` to
   `tokens.size - 1` and prints `--n past the end: coding the first N bytes instead` rather than clamping
   silently. Pinned by
   `tests/test_zoo_archive.py::test_n_past_the_end_codes_the_whole_file_instead_of_indexing_off_it`.
2. **The QAT decoder recomputed every ternary grid on every step** (81% of 69 ms/byte). `QATLinear.quantised()`
   now caches per `w._version` when gradients are off; 100 kB exact went 6,395 s -> 1,198 s with
   bit-identical output. Pinned by
   `tests/test_qat.py::test_inference_caches_the_grid_and_invalidates_on_a_weight_change`. Trap recorded there:
   `.data.add_` does NOT bump `_version`, `copy_` does.
3. **`zoo/midi_render.py` unpacked 3-tuples from a 5-tuple** (`bench/midi_corpus.parse` returns
   `(tick, note, vel, duration_ticks, channel)`), so every render died. Fixed and pinned by
   `tests/test_midi_render.py`.
4. **`trainer/train.py` could not train any tokenizer but the rung's.** The vocab came from the rung alone, so
   a 32k shard would index past an 8k embedding. `--vocab` now widens the embedding and the tied head together
   (folded into the existing replace to stay under PLR0912). Pinned by
   `tests/test_train_flags.py::test_vocab_grows_the_embedding_and_the_tied_head_together`.
5. **`tests/test_midi_render.py` opened a wave file without `encoding=`**, which `tools/bench_lint --strict`
   and `tests/test_jobs.py::test_doctor_runs_the_bench_lint_and_fails_on_a_finding` both report. Fixed.
6. **`--pos-enc` defaulted to the table, which is 1.39 nats behind ALiBi** at equal steps
   (`MEASURED.md`, T4 control). Default is now `alibi`; `ModelCfg.pos_enc` deliberately unchanged so no
   checkpoint or test moved. Pinned by `tests/test_train_flags.py::test_the_cli_defaults_to_alibi`.
7. **Direct hub access is blocked from this box, and the failure is silent.** `bench/thirdparty.py` loaded
   eval sets only from the Hub, so the gate that produces our first published-comparable number could not run
   here at all. It now reads local copies from `--data-dir` (`_tmp/eval`), which are fetched once through the
   local proxy; `load_rows(task, data_dir)` falls back to the Hub when a file is absent. This is environment,
   not product code, but it decided whether P12.1 could be executed on this machine.

Not checked the same way as the first wave: items 1-7 were exercised by their own tests but not swept with
bandit/pyright/vulture again, and `bench/thirdparty.py`'s scoring path was verified against a model's
published number only, not against lm-eval-harness directly.
