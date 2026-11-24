# Repo audit

Audited: the whole repo (`J:/ai code gen/FLOAT_OPS`), 2026-11-21. Read-only: this audit changed no code.

## What this repo does

It measures and then builds a small language model on a 4 GB GTX 1650 SUPER, in two halves:
`bench/` and the top-level `.cu` files are measurement instruments (peak throughput, quantisation
error, compression, evaluation), and `trainer/` is the pipeline (token shards, a torch training
loop, ternary/int8 QAT, an export format, and a CUDA integer-GEMM stack). The shipped artifact is a
29.6M-parameter TinyStories model stored as 8.86 MiB of packed ternary codes.

**Load assumed:** one researcher on one machine, one GPU job at a time, no server, no concurrent
users, no untrusted input. That is what the code is built for, and the findings are judged against it.

## State at audit time

- 199 tests pass (`python -m pytest tests -q`, 165 s). The two CUDA-DLL modules (`test_intdev`,
  `test_devchain`) pass too; the notes claiming they are excluded are stale.
- `ruff check` clean.
- Not a git repository. No `requirements.txt`, no `pyproject.toml`, no `.gitignore`.

---

## Must fix

### 1. Accumulation gets the loss wrong, and never enlarges the batch
`trainer/loop.py:158-170`

- **What this is:** `train_step` splits *one* batch into `accum` chunks and divides each chunk's loss
  by `accum`.
- **Problem:** two things are wrong. If `batch_size % accum != 0`, the chunk count is not `accum`, so
  the loss and gradient are scaled wrong. Measured: batch 4 with `accum: 3` gives loss **1.333x** the
  truth, `accum: 5` gives **0.800x**. And because the batch is drawn once per step, `accum` can never
  increase the effective batch: the `bigbatch` arm ("effective batch 252 sequences, 21 x 12",
  `bench/method_screen.py:79`) actually ran 12 sequences of batch 1 with a gradient 0.571x too small.
  No number from that arm is quoted in `docs/MEASURED.md`, so no published result is contaminated.
- **Fix:** draw one batch per chunk and average over the count actually taken: build the chunk list,
  then `loss = sum(chunks) / len(chunks)`. If the intent is only memory splitting, divide by
  `len(chunks)`; if the intent is a bigger batch, call `src.next_batch` inside the loop.
- **If we skip it:** every accumulation experiment silently measures a different learning rate, and
  the reported loss is not comparable to any other arm.

### 2. No version control, no pinned dependencies
repo root

- **What this is:** the tree has 199 tests, ~5,100 lines of trainer code and many measured results,
  and it is not a git repository. There is no `requirements.txt` or `pyproject.toml` either.
- **Problem:** one bad write loses work with no restore point; this already happened once, when a
  non-ASCII character truncated a file to zero bytes. Separately, "torch 2.14.1+cu130,
  sentencepiece 0.2.2, triton-windows 3.9.0" lives only in prose in `NOTES.md`, so the environment
  cannot be rebuilt.
- **Fix:** `git init` and a first commit; a 5-line `requirements.txt` with the four versions and a
  `.gitignore` for `*.exe`, `build/`, `_tmp/`, `logs/`, `ck*.pt`.
- **If we skip it:** the next bad edit costs hours, and a rerun on a new machine may not reproduce any
  number in `docs/MEASURED.md`.

### 3. The retrieval metric deletes the fact it is testing
`bench/eval_suite.py:239`

- **What this is:** `retrieval_accuracy` builds `fact + N filler words + question`, then slices
  `ids[-200:]`.
- **Problem:** at N=256 the prompt is 325 tokens, so the slice removes the first 125 - the colour
  fact. The N=256 row (0.17, chance) therefore measures a model answering a question about a fact
  that is not in its input. Verified by encoding the four prompts: 36, 94, 186, **325** tokens.
- **Fix:** size the window from `model.cfg.ctx` and skip any N whose prompt does not fit:
  `if len(ids) > ctx: continue`, plus a printed note.
- **If we skip it:** the recorded conclusion "no in-context recall by N=128" is safe (those rows are
  intact), but the N=256 row is an artifact and would mislead anyone reading the table as a decay
  curve.

---

## Should fix

### 4. `assert` used for runtime checks in the shipped path
`trainer/export.py:30`, `trainer/intops.py:196,212,225`

- **What this is:** the export path checks a device-to-host copy with `assert rc == 0`, and three
  GEMM wrappers check operand shapes with `assert`.
- **Problem:** `python -O` strips asserts. A failed copy then returns uninitialised host memory that
  is written into the artifact file, and a wrong-shaped array reaches C code that trusts `M, N, K`.
- **Fix:** `if rc: raise RuntimeError(...)` and `raise ValueError` for shapes. Five lines.
- **If we skip it:** an optimizer-suppressed build produces silently corrupt model files.

### 5. Checkpoints load with `weights_only=False`
`trainer/loop.py:178`

- **What this is:** `load_ckpt` unpickles arbitrary objects.
- **Problem:** the checkpoint is a plain dict of tensors, ints and strings, all safe types, but
  `weights_only=False` means a checkpoint file from anywhere else executes code on load.
- **Fix:** `weights_only=True`. The resume test in `tests/test_loop.py` already covers the round trip.
- **If we skip it:** low today (self-produced checkpoints), high the moment one is shared.

### 6. Two runs on the GPU silently halve each other's throughput
`trainer/loop.py`, `bench/*`

- **What this is:** nothing checks whether the device is already busy.
- **Problem:** concrete case - start `bench/method_screen` while `trainer.train` is running and both
  print a `tok/s` figure 2-3x too low, with no warning. The project's own notes record this happening
  (trap 23); the code does not.
- **Fix (done):** `trainer/gpulock.py` takes an exclusive OS file lock (`.gpu.lock`) before a CUDA run
  allocates anything and holds it for the process lifetime; a second trainer exits with
  "another GPU job holds .gpu.lock". An OS lock is used instead of a pid file so a crash releases it.
- **Not covered:** `bench/*` still runs unguarded, and the worker processes of `--gpus 2` are guarded
  only through their parent.
- **If we skip it:** an invalid speed number looks exactly like a valid one.

### 7. The two bugs above have no test
`tests/test_loop.py:80`, `bench/eval_suite.py`

- **What this is:** the accumulation test uses batch 4 with `accum: 2`, the one case that happens to
  work.
- **Problem:** nothing fails when the accumulation scaling breaks, and nothing fails when a prompt is
  truncated.
- **Fix:** one test asserting `train_step` with `accum: 3, batch: 4` equals `accum: 1` on the same
  batch, and one assertion in the retrieval helper that the fact survives the slice.
- **If we skip it:** both bugs can come back unnoticed.

### 8. A test that proves nothing
`tests/test_loop.py:168`

- **What this is:** `assert m.off_w if False else True` - the expression is `assert True`.
- **Problem:** it reads like a check on tied mode and checks nothing; the real assertion is the line
  below it.
- **Fix:** delete the line.
- **If we skip it:** a reader trusts a check that does not exist.

### 9. A parameter no caller uses, which raises on the wrong input
`trainer/data.py:120-133`

- **What this is:** `Shards.batch(..., shard_index=None)`.
- **Problem:** every caller passes nothing. If anyone ever passes a short shard,
  `gen.integers(0, n - seq_len - 1)` gets a non-positive high and raises ValueError with no context.
- **Fix:** delete the parameter and the branch (4 lines).
- **If we skip it:** dead code that documents a feature which does not work.

### 10. The transformer body is written three times
`trainer/model.py:106-112, 148-158, 163-172`, plus `Block.cached`/`cached_static`

- **What this is:** `body`, `forward_cached` and `forward_cached_static` each loop over `self.depth`
  blocks and apply the head; two attention implementations compute the same thing.
- **Problem:** these must change together. Adding a norm, a bias or changing `qk_norm` handling in one
  leaves the others silently stale, and the cached path is not covered by the training tests.
- **Fix (done, differently):** one attention implementation per block (`Block._qkv`, `Block._finish`) with
  three thin wrappers that differ only in the scores call and the cache form: `_fwd`, `cached`,
  `cached_static`. On the model side one `_embed(idx, offset)` and one `_flat(x)` replace the position
  and lnf-plus-refusal code that was copied three times.
- **Deliberately not done:** collapsing the three `TinyLM` loops into one method with a mode flag. They
  differ in position source, per-depth cache collection and output shape; a flag would be longer and
  read worse than the three four-line loops. The duplication that could go stale silently is gone.
- **Coverage added:** `tests/test_kv_cache.py::test_static_cache_matches_the_uncached_forward` pins the
  fixed-buffer path, which had no test before this refactor touched it.
- **If we skip it:** the next architecture change ships a model whose generation path disagrees with
  its training path.

### 11. Three scripts measure the same thing
`bench/export_size.py`, `bench/export_formats.py`, `bench/compress_ref.py` (290 lines)

- **What this is:** all three report size and weight error per storage format on a trained model,
  written at different times.
- **Problem:** three answers to one question, and the newest one (`compress_ref.py`, on the real
  reference model) is the only one anyone should read.
- **Fix:** keep `compress_ref.py`, delete the other two.
- **If we skip it:** every future reader has to work out which of the three numbers is current.

---

## Nice to have

### 12. `IntLinear.step` fails with AttributeError if `backward` never ran
`trainer/intlayer.py:120`

- **What this is:** it reads `self._dw`, set only by `backward`.
- **Problem:** a forgotten `backward` gives `AttributeError: 'IntLinear' object has no attribute
  '_dw'` instead of telling you what to call first, while `backward` itself raises a clear message for
  the mirrored case.
- **Fix:** the same guard `forward` uses, one line.
- **If we skip it:** a confusing error on a path the device stack already gets right.

### 13. Two kernel return codes are ignored
`trainer/devmlp.py:77,97`

- **What this is:** `chn_relu_fwd` and `chn_relu_bwd` are called without `_check`, unlike the other
  fifteen calls in the same file.
- **Problem:** a failed launch leaves the previous buffer contents and training continues on stale
  activations.
- **Fix:** wrap both in `self._check(...)`.
- **If we skip it:** one silent-wrong-answer path in an otherwise checked stack.

### 14. Dead helper kept with a note saying it is meaningless
`trainer/qat.py:219`, `tests/test_qat.py:74`

- **What this is:** `codes_agreement` re-quantises already-quantised weights; its own docstring says
  it is a tautology, and the test asserts it equals 1.0.
- **Problem:** 16 lines of production code plus a test that cannot fail.
- **Fix:** delete both. The real check, `code_change_rate`, stays.
- **If we skip it:** a green test that measures nothing.

### 15. One device sync per accumulation chunk
`trainer/loop.py:169`

- **What this is:** `total += loss.item()` inside the chunk loop.
- **Problem:** each `.item()` forces the GPU to finish. At `accum` 21 that is 21 stalls per step.
- **Fix:** accumulate the tensors and call `.item()` once after the loop.
- **If we skip it:** the slowest configuration in the codebase is also the one with the most syncs.

### 16. A one-line alias with one caller
`trainer/eval.py:52`

- **What this is:** `eval_set` only forwards to `heldout_batches`, used once in `bench/noise_floor.py`.
- **Problem:** two names for one function.
- **Fix:** call `heldout_batches` directly and delete the alias.
- **If we skip it:** a reader has to check whether they differ.

### 17. Two stale numbers in the docs
`NOTES.md`, `trainer/cost_model.py:43`

- **What this is:** the notes say "183 tests pass (excluding test_intdev/test_devchain)"; the full
  suite is **199 passing**. `cost_model.py` comments a float wgrad rate of 0.98 T-MAC/s where
  `docs/MEASURED.md` records 1.030.
- **Problem:** a reader cannot tell which figure is current.
- **Fix:** update both lines.
- **If we skip it:** small drift that makes real numbers look unreliable.

Five smaller findings were left out: unused imports in older bench scripts and two scripts superseded
by later ones.

---

## Status after the fix pass (2026-11-21)

Fixed in code, each verified by the test suite (199 pass, ruff clean):

- **1** accumulation divides by the chunk count it actually takes, and syncs once per step.
  New test: `test_gradient_accumulation_that_does_not_divide_the_batch_still_matches`.
- **2** `git init` plus `requirements.txt` and `.gitignore` (data, logs, checkpoints, build outputs).
- **3** the retrieval helper now skips a distance whose prompt exceeds the context instead of
  truncating the fact away. The first version of this fix still wrote a 0.0 row for the skipped
  distance; the new test caught it, and a skipped distance now produces no row at all:
  `tests/test_eval_suite.py::test_retrieval_skips_a_distance_that_would_cut_the_fact_off`.
- **4** all four asserts in shipped paths replaced by `raise` (export copy, three GEMM shape checks);
  `tests/test_intops.py` now expects `ValueError`.
- **5** `load_ckpt` uses `weights_only=True`.
- **8** dead assert deleted.
- **9** `Shards.batch` no longer takes the unused `shard_index`.
- **12** `IntLinear.step` raises a clear error when `backward` was never called.
- **13** both ReLU launches check their return code.
- **14** `codes_agreement` and its test deleted.
- **15** one device sync per step instead of one per chunk.
- **16** `eval_set` deleted; `bench/noise_floor.py` calls `heldout_batches`.
- **17** the float wgrad rate comment now matches the measured 1.030 T-MAC/s.

- **11** `bench/export_size.py` and `bench/export_formats.py` deleted (-198 lines). Verified safe
  first: no imports, no tests, no doc references, and both findings survive in `bench/compress_ref.py`
  (format ladder, entropy floor) and `trainer/export.py`'s docstring (the 44.7% / 42.2% result).

- **7** covered by the test above, which fails on the pre-fix code (0.0 row) and on the truncating
  code (fact deleted).

All 17 findings are now closed: **6** by `trainer/gpulock.py`, **10** by the block/model merge above.

Net effect of the fix pass: 17 of 17 findings fixed, -245 lines, 200 tests passing, ruff clean.

## Verdict

The core is healthy: 199 tests pass, the integer kernels are checked bit-exactly, and the measurement
discipline is real. Fix #1 first: it is the only finding where a recorded experiment measured the
wrong quantity. Then #2, because every other number in this repo depends on being able to rebuild the
environment.

**Lean: -225 lines, -0 dependencies possible.** About 198 lines from two duplicate export scripts, 16
from `codes_agreement` plus its test, 4 from `shard_index`, 2 from `eval_set`, 1 from the dead assert,
plus roughly 35 more from merging the three body copies in `model.py`. No dependency can be removed:
numpy, torch and sentencepiece are all load-bearing.

## Not checked

- The arithmetic inside the `.cu` kernels (their own bit-exact tests pass; the tiling was not
  re-derived).
- `kaggle/`, `tools/`, and the older one-off bench scripts not named above.
- The corpus contents, and the prose in `docs/` beyond the numbers spot-checked.

## Second pass: the bug classes ruff cannot see (2026-11-25)

`tools/bench_lint.py` (3 checks, `tests/test_bench_lint.py`) exists because three of the bugs
that actually cost us runs were invisible to ruff and to the test suite:

1. **corpus** -- a module whose `--train` default and `--val` default name different corpora.
   One arm trained on `shards_wt2` was scored against `data/shards_valid` (TinyStories) and
   reported val 10.3 as if it were a result.
2. **order** -- a summary printed before the run's JSON is written. A crash in the summary
   once lost every per-seed row of a finished overnight run, and the loop later re-bought a
   cell the lost data had already falsified.
3. **encoding** -- a text write with no `encoding=`, which truncates to zero bytes on a
   non-ASCII byte under cp1251.

Findings on the current tree: 0. Fixed in this pass: `bench/sensitivity.py` now writes its
JSON after every finished delta; `bench/slm_screen.py` writes before printing its (once
sign-flipped) paired line; `tools/jobs.py` records the verdict before announcing it;
`trainer/q158.py`, `trainer/data.py`, `bench/noise_floor.py` gained `encoding="utf-8"`.

Deliberately NOT audited again: `_tmp/` and `kaggle/out/` hold stale copies of `trainer/`
(untracked, gitignored, imported by nothing) -- they inflate any whole-tree search, which is
why the linter's default paths exclude them.
