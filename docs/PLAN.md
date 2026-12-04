# The plan

One file. Every claim below points at a measurement, a formula, a log or a tool inside this repository —
never at another plan. Read `docs/START_HERE.md` first, then `docs/MATH.md` (the laws) and
`docs/MEASURED.md` (the protocol behind every number).

**Status legend.** `[x]` done and verified — the evidence is named on the line. `[ ]` open.
`[~]` open, but a measurement has changed the premise: read the note before starting.

**Ordering rule.** Measurements with no GPU (Tier 0) → measurements on the GPU that cost 30 minutes or
less (Tier 1) → cheap prototypes, CPU under ~2 h or GPU under ~1 h with a written gate → items backed by a
measurement or a formula that need hours or quota → speculative.

**Standing rules** (these are the ones that have already cost real time; keep them verbatim):

1. A claim carries its verification line — the test run, the log, the measured number — in the same answer.
2. No GPU job starts unquoted. Quote minutes first, run one GPU job at a time, and launch it through
   `python -m tools.sched add`. Two trainers on this 4 GB card slow both 2–3x and the numbers still look real.
3. A lever is worth buying only while `-g_step > b ln r` with `b = 0.572 ± 0.05` (MATH 1.29, 1.32).
4. `--int` selects dp4a kernels that quantise weights themselves, so it never combines with `--qat`,
   `--boundary` or `--g-ctrl`; `trainer/train.py::_refuse_silent_flags` raises instead of ignoring them.
5. Never edit a number in `docs/MEASURED.md` — append a section with its protocol. Never overwrite
   `model_ref_codes.npz` unasked. Never delete `.gpu.lock`.

---

# Part 1 — Done and measured

Everything in this part has its evidence in the repository. It is the baseline every open item starts from.

## 1.1 Harness and integrity

- [x] **Preflight gate** `python -m tools.check` — 8 fast gates (files, artifacts, queue, paused, runlog,
  lint, laws, silent) in ~10 s; `--full` adds skeleton freshness and the fast suite. Run the fast form
  before every commit, the `--full` form at the end of a round.
- [x] **Cross-corpus guard** — `bench/data_guard.py::guard(train, val)` raises on a corpus mismatch;
  wired into `bench/rule_screen.py`, `tools/jobs.py`, `tools/sched.py::_start_ready`. It closes the bug
  where 46 minutes of TinyStories arms were scored on wt2 and all landed at 10.06–10.07.
- [x] **Control cache** — `bench/control_cache.py::signature()` keys on `g_target` and `opt` and includes
  `code_stamp()` over `trainer/{gctrl,qat,loop,model}.py`, so an arm cannot silently reuse the wrong control.
- [x] **Scheduler** — `tools/sched.py` queue with one GPU lane (hard cap), CPU lanes from
  `--cpu-workers auto`, preflight, cost estimate, `reconcile`, `halt`/`offline`/`pause`, and per-write temp
  files. 27 tests in `tests/test_sched.py`, including `test_concurrent_writers_never_lose_an_entry`.
- [x] **Silent-failure sweeps** — gate `silent` scans `bench/`, `tools/`, `trainer/` for `parse_known_args`,
  `except Exception: pass|continue`, `|| true`, `set +e`, and python invocations in shell scripts without
  `set -e`. `trainer/train.py::_refuse_silent_flags` refuses `--boundary` without `--qat`, a `--resume`
  past its horizon, and `--int` combined with QAT levers (`tests/test_train_flags.py`, 5 tests).
- [x] **No console windows** — `tools/proc.py::run/popen` pass `CREATE_NO_WINDOW` on win32; every child
  process goes through it.
- [x] **Estimate timer** — `tools/timer.py start/stop/report`; first calibration: "formula ledger",
  estimated 45 min, actual 25.2 min (0.56x).
- [x] **Skeleton and index** — `python -m tools.skeleton` writes `docs/SKELETON.md` and `docs/INDEX.md`;
  `tests/test_skeleton.py` fails when they are stale, so they cannot rot.
- [x] **Data path** — `trainer/data.py::open_shards(out_dir, budget_gib=2.0)` caches corpora that fit and
  prints why. Measured: a cold memmap batch (8x512 of `data/shards_full`) costs **51.6 ms**, 25% of the
  204.3 ms reference step; cached it is **0.12 ms**.

## 1.2 Speed: the step is one line

- [x] **MATH 1.31b — two-term step time.** `t_ms = MACs/R + t0` with **R = 0.849 T-MAC/s** and
  **t0 = 32.4 ms** (AdamW 16 ms plus launch), `MACs = 3*params*B*T + 4*B*T^2*d`. Measured at the reference
  rung, batch 8, seq 128/256/384: 143.3 / 248.3 / 341.7 ms against 140.0 / 249.0 / 356.1 predicted
  (−2.4% / +0.3% / +4.2%), and the fit on those three lengths predicts the 512 point to **−5.4%**.
  Tool `bench/seq_scale.py`, `bench/step_cost.py::step_ms`.
- [x] **The attention term is unmeasurable here.** `4*B*T^2*d` is 1.2% of MACs at T=512 and 0.3% at
  T=128; its free coefficient fits to 0.000. No context-scaling claim above 512 exists.
- [x] **MATH 1.30 — optimizer step-time ratio.** `r = 1 + NS_chain_MACs/step_MACs`; predicted 1.139 for
  batched+no-emb Muon at the small rung vs **1.138 measured**.
- [x] **MATH 1.23 — Newton–Schulz is launch-bound.** 3 kernels and 0.45 TFLOP/s (24% of the 1.88 TFLOP/s
  cuBLAS fp32); batching same shapes into one `bmm` (18 → 5 launches) plus sparing the tied embedding
  (36.1% of NS flops) takes it to 1.72 TFLOP/s (91% of peak). `trainer/nsbatch.py`, `bench/ns_batch.py`.
- [x] **MATH 0.21 / 0.30 — step cost and byte price** in closed form.

## 1.3 The levers, in nats

- [x] **MATH 1.17 / 1.28 — the lnG law.** `LAW_COEF = (5.3711037, −0.0664872, 0.00896981)`, vertex
  G = 40.7. It is a LOCAL fit over G 9.2–12.0 and under-predicts above that by 3x, so the operating
  instruction is "raise amplitude until the cap or the cliff", not "solve the parabola".
- [x] **MATH 1.20 / 1.25 — the controller.** `a = a_max (G−1)/(G + 2p − 1)`, ceiling
  `G_max(p) = (1+a_max)/(1−a_max+2 a_max p)`. At `a_max = 0.98` the targets G = 16/13/11 are unreachable
  above p = 0.0529/0.0675/0.0816, and p drifts, so a pinned amplitude silently degrades (a 13-controller
  is a 9-controller at 90k steps). `trainer/gctrl.py::amplitude`.
- [x] **MATH 1.22 — the boundary lever is permanent.** 60k-step paired run: adam 2.0868 / 42,324 steps to
  target vs boundary 1.9880 / 28,254 steps = **−0.0988 nats, −33.2% steps** (`logs/lever_horizon60k.json`).
  The earlier "0.393 exponent" was a 3,000-step window artefact.
- [x] **MATH 1.26 — the cliff is indexed by bump mass p, not by corpus.** a=0.95 is best on wt2 (5.2495)
  and collapses the TinyStories small rung (10.30 vs 2.12), while **a = 0.5 is safe at every rung
  measured** and the controller is the transferable form.
- [x] **MATH 1.35 — the lever is linear in (G−1)**, `gain = −c(G−1)`, c = 0.015 ± 25%.
- [x] **MATH 1.35b — the bump mass is one exponential plus a floor.** `p = p_inf + A exp(−rate t)` fits
  every controller trace to 3.1% of p(0), rate 0.021–0.040/step (`bench/p_decay.py`). The floor is the
  steady state: p_inf ≈ 0.0032 (init, G=16), 0.0043–0.0045 (warm 90k, G=16) and **0.0144 at G=4**, i.e.
  strong amplification consumes the mass it amplifies. The 13x fall in the first 100 steps is this
  exponential, not two regimes.
- [x] **MATH 1.36 — the dead zone has exactly one optimum, t = 0.5.** With the exporter's fixed cells
  `dL/dt = (2t−1) f(t)`; verified on synthetic rows, the micro model at init (L = 0.4128) and
  `ck.pt-090000.pt` (L = 0.5866). `t` is not a tuning knob (`bench/quant_physics.py`).
- [x] **MATH 1.33 — a per-tensor or per-row controller is a no-op while the amplitude cap binds.**
  On `ck.pt-090000.pt` (p = 0.0905) every wrapped tensor already sits at a_max.
- [x] **MATH 1.34 — Muon and the boundary lever anti-stack.** Micro, paired: plain Muon 5.3417;
  Muon+boundary 5.3776 (**+0.0360, se 0.0017**); Muon+GCtrl 5.3686 (**+0.0269, se 0.0014**) against
  −0.1471 / −0.1803 under the STE rule. Mechanism measured: the bump rotates the STE gradient (cos 0.435)
  and amplifies it 2.29x, and after Newton–Schulz the two steps are 81° apart (cos 0.151).
- [x] **MATH 1.29 / 1.32 — the exchange law.** Equal-steps gain g becomes `g + b ln r` at equal wall
  clock; `bench/gain_curve.py::exchange`. b is a reading position, not a property of an arm:
  median **0.572 ± 0.05** over 393 curves; moving the fit window changes b by 0.099, a whole lever by 0.011.
- [x] **A fixed `a` is not a control (MEASURED 19:15, MATH 1.20 extension).** `G` drifts upward as p
  collapses under the arm itself (`dG/dp > 0`, p → 0 limit `(1+a)/(1−a)` = 3.0 at a=0.50, 99.0 at a=0.98).
  Warm-state fixed-a sweep falls monotonically (**−0.1124 at a=0.50 → −0.0283 at a=0.98**, 0.084 nats of
  drift damage) while held-G rises with target (−0.1118/−0.1190/−0.1241 at G=4/8/16). Opposite ordering ⇒
  sweep `G`, keep the controller, treat `a` as its actuator only.
- [x] **Oscillation dampening is null then harmful** (`--dampen`): +0.0020 at 0.5, **+0.0270 at 2.0** on the
  pinned-a warm arm. Refused; code and tests stay.
- [x] **MATH 1.38 — Muon's rung growth is not the gradient's condition number.** Edge grows 5.43x across
  rungs, the step-0 gradient's spectral spread grows 1.24x and its flatness shrinks 0.41x
  (`bench/spectrum_edge.py`, VERDICT FAIL).
- [x] **Muon's edge is a HORIZON effect, not a rung effect** (MEASURED 19:45, corrects an earlier Part 1.4
  line). At a fixed 700 steps the reference rung is the WORST Muon arm on record (per-matrix arm +0.0839 vs
  AdamW) while both large edges are 1332-step arms (-0.2733 small, -0.3796 reference). No rung law is
  quotable; arms queued separate horizon from arm definition (ids 57/58/59).
- [x] **MATH 1.37 — the loss curve has one regime.** `L = A + B s^−c`; every change point found by
  `ruptures` (PELT/RBF) is a segmentation artefact, and splitting the curve makes extrapolation 9–16x worse.
  CORRECTION (19:20): the exponent is window-specific — median c = 0.084 on the first 10% of a long curve and
  0.005 (grid floor) after that; across 330 curves between-experiment sd is 0.096–0.098 vs within 0.008–0.010.
  Quote c with its window and refit per experiment; never transfer the number.

## 1.4 Optimizer verdict

- [x] **Muon is the small-rung optimizer at equal wall clock.** Small rung, 1,332 steps, 2 seeds:
  AdamW 5.0168 vs Muon (batched, no-emb) **4.7435 = −0.2733 equal steps** (se 0.0112), `r = 1.138`, which
  law 1.29 turns into −0.199…−0.219; an independently time-matched pair measures **−0.159**.
- [x] **The edge GROWS with the rung**: micro −0.070, small −0.2733, **reference −0.3796 at equal steps
  (se 0.0263) / −0.2089 at equal wall clock** (1,332 steps, 2 seeds, `logs/sched/method_screen-id25-*.log`,
  MEASURED 18:15). `r = 1.348` measured against law 1.30's 1.206 prediction. Muon is the only lever whose
  worth increases with model size, so it is the recipe and nothing is stacked on top.
- [x] **Per-matrix Muon arms all lose** at equal wall clock; **batched + no-emb ties AdamW** at the micro
  rung (−0.0045); a 5th NS iteration buys −0.0004.
- [x] **The recipe rule**: `Muon XOR (boundary + GCtrl)` — confirmed at the reference rung (+0.1048 fixed
  bump, +0.0879 GCtrl(16), MEASURED 18:16).
- [x] **Muon works from a warm ternary-ish start too**: warm `ck.pt-090000.pt`, 700 reference steps,
  `--qat acts --fresh-opt` → 4.7265 against warm AdamW 4.8372 = **−0.1107** (`logs/sched/train-id46-*.log`,
  MEASURED 18:30). That is what the best controller arm buys from the same state, which is why the recipe
  is Muon alone and no lever is stacked on it.

## 1.5 Bytes, VRAM, quantisation

- [x] **MATH 0.30 — byte price ≈ 0.01 nats/MiB** (`bench/byte_price.py` reproduces the exporter's layout).
  Emb 8→6 bits 0.86 MiB / +0.0013 nats; 8→4 2.14 / +0.0246; 8→3 2.64 / +0.1267; 8→2 3.63 / +0.4187.
  Blocks: 25M int8 weights 23.4 MiB → **6.07 MiB packed** is the format floor.
- [x] **MATH 1.24 / quantisation damage** — emb 4/3/2 bits costs +0.0127/+0.0759/+2.9009 nats; relative MSE
  6.4e-5 / 2.1e-2 / 0.111 / 0.698 with a knee at rel MSE 0.11 (flat ~0.6 nats per unit rel MSE, then 7x steeper).
- [x] **The diagonal Fisher bound** `dL ≈ 0.5 Σ H_ii dw_i²` prices uniform bit widths (ratio 0.97–1.19 for
  emb/pos 8→4 and 8→3) and is **not allowed for mixed per-row masks** — it under-predicts by 1.7–6x
  (`bench/hess_bound.py --mixed`). Blocks carry 60.1% of Fisher mass, emb 36.0%.
- [x] **VRAM has four terms** (weights, activations, optimizer state, workspace) — MEASURED "VRAM four terms".
- [x] **Base-3 radix packing is worth 1.9% of the block payload, and there is nothing behind it**
  (`bench/trit_pack.py` on the real codes, zlib-9 both sides): 4 codes/byte 4.87 MiB → 5 trits/byte
  **4.77 MiB (−0.09 MiB)** against the H(p) floor of 4.75 MiB, i.e. 0.4% of headroom left and −1.2% of the
  7.45 MiB file. deflate on the 2-bit stream already reaches 1.025x H(p), so radix only buys the bytes not the
  speed: 5-per-byte decode costs a divide (or a 243-entry LUT) where 2-bit is shift-mask. Closed as a size
  lever, MEASURED 18:26.

## 1.6 Curves and uncertainty

- [x] **Inside one regime `L = A + B s^−c` with c = 0.194** (IQR 0.185–0.197 on curves ≥ 2000 points).
  Extrapolating from the first 25% to the last recorded point errs **2.3% of the curve's own fall** (p90 8.4%),
  against 16.3% for a log law and 11.9% for repeating the last point.
- [x] **A lever's GAP does not extrapolate** from early points (error 0.35 nats); the LEVEL does. The gap
  rises to ≈ −0.22 near step 500 then decays (`bench/curve_law.py::gap_form`).
- [x] **Two noise floors**: seed-to-seed sd of the final val **0.0107** (p90 0.0180); along-curve wiggle
  0.069. Any quoted difference inside one sd is unresolved, and that is said out loud.
- [x] **Slope law**: for a power law the local slope is `−dL/d ln s = c(L − A)`; within-curve correlation
  median 0.539, measured/predicted slope 0.898 (`bench/slope_law.py`).

## 1.7 Formula ledger and tool verdicts

- [x] **F1–F31** in `docs/OPERATORS.md` — expression, code location, tolerance, each covered by
  `tests/test_formulas.py` (16 tests). `bench/law_check.py` reports **"VERDICT PASS: 26 identities, 0 failed"**;
  `docs/LAWS.sexpr` is generated by `bench/expr_dump.py` and compared by gate `laws`.
- [x] **Elementary-function prices** (`docs/FUNCTION_PRICES.md`, `bench/fn_price.py`): replacing `rsqrt` in 17 norm
  modules with a bit-hack seed + one Newton step costs **+0.0000 nats** on the shipped artifact; `exp`,
  `log`, `sqrt` remain UNMEASURED and are marked so.
- [x] **26-tool toolbox verdict** (MEASURED "toolbox verdict"): pyoperon segfaults on Python 3.14 even on
  600 synthetic rows; `stumpy` costs 38 s on 200 points; `gplearn` produces unreadable bloat; symbolic
  regression prefers a wrong law in-sample (MEASURED "symreg prefers wrong law in-sample"); gradient
  boosters on curve features do not beat the power law.
- [x] **Telemetry does not pay**: the bounded sketch failed its gate (`logs/diag_gym` re-collect, 26 min GPU,
  +0.0032 nats at best); no telemetry channel adds to the loss curve's predictive content.
- [x] **Literature audit** — `docs/LITERATURE.md`: pass 1 (BNSL, Kumar precision-scaling, Yin STE, Muon,
  KIVI, BitNet, TTQ, oscillation paper) changed four scoped claims; pass 2 read 9 sources and left 20
  marked "not read — do not quote". What each source changed is listed in that file; the one that became
  code is P2.10.

## 1.8 Closed by measurement in the other direction

The refusal list lives at the end (Part 7). It is part of the plan: those items are decided, not pending.

---

# Part 2 — Measurements, Tier 0 (no GPU)

Cheapest first, and each one makes a later GPU run cheaper or impossible to misread.

- [ ] **P0.1 Checker bench** (`bench/checker.py` does not exist). Recompute every checkable F row from a
  live run or a recorded log and fail on drift, so a formula cannot silently separate from the code that is
  supposed to implement it. Cost ~90 min CPU. Gate: every checkable row reproduces its stated tolerance,
  and a deliberately broken copy of one formula fails the checker.
- [ ] **P0.2 Flip-rate bit allocation vs Fisher.** The diagonal Fisher bound is only valid for uniform widths
  (Part 1.5). The remaining question: at 4 bits, is the damage predicted by the weight flip rate rather
  than by `H_ii dw_i²`? Cost ~60 min CPU on `ck.pt-090000.pt`. Gate: predicts the recorded post-hoc 4-bit
  delta (+0.0127 nats) to within 20%; a model that only fits after per-array constants is a refusal.
- [x] **P0.3 Gradient noise scale (DONE 23:0x, first half).** `bench/gns.py` rewritten: the old two-draw
  estimator returned NEGATIVE `tr(Sigma)` on 3 of 60 micro steps; it now fits `E|G_B|^2 = |G|^2 +
  tr(Sigma)/B` as a line in `1/B` over four batch sizes with `--reps` independent draws each. Measured
  `B_noise` = **3.35** (micro, fresh init: `tr(Sigma)` 10.05, `|G|^2` 3.00) and **21.66** (reference,
  `ck.pt-090000.pt`: 296.97 / 13.71) -> the knee moves UP with training (MATH 1.42, MEASURED 23:0x).
  This retires the "unexplained" +0.188-nat batch-32 penalty: micro's knee is at 3.4. The ternary half also
  landed (`--qat acts`, 3 seeds): `tr(Sigma)` 14.90 vs 10.30 fp32 = **1.45x the noise at the same signal**,
  knee 4.99 vs 3.27 -> the STE is unbiased and noisier, and its knee is still below the batch in use, so the
  small rung's extra steps are a CURVE effect, not a noise effect (MATH 1.42, MEASURED 23:1x). Still open:
  the batch-16-on-T4 arm.
- [ ] **P0.4 One-step curvature (Hutchinson).** 40 min if it needs a GPU; the cheap half is the Fisher
  diagonal already in `bench/hess_bound.py`. Gate: predicted one-step loss change within 2x of measured on
  the artifact, for two different perturbations.
- [ ] **P0.5 ArmRecord.** No `bench/arm_record.py` exists, so each bench still prints its own format and a
  later reader cannot diff two runs mechanically. One JSON per run (rung, seeds, steps, flags, val curve,
  sec/step, peak VRAM, git sha, data manifest). Cost ~60 min CPU. Gate: every bench that trains writes one,
  `tools.check` validates the fields, and `bench/lever_time.py` can consume them.
- [ ] **P0.6 Paper assembly.** `docs/PAPER.md` is 447 lines and holds no final number table. Re-quote every
  number from `docs/MEASURED.md` and add a laws table generated from `docs/LAWS.sexpr`. Cost ~2 h CPU,
  zero new measurements. Gate: no number in the paper lacks a MEASURED section or a `logs/` path.
- [~] **P0.7 Gain(G) saturation and `p_inf(G)`.** Two forms fitted on the three warm arms (see P1.2);
  what remains is the falsifier, GCtrl(2), queued at 9 min. Fit
  `gain(G) = −g_max(1 − exp(−(G−1)/G0))` and `p_inf(G)` and write both into MATH 1.35/1.35b. Cost ~20 min
  CPU. Gate: the three-point fit must beat the linear `−c(G−1)` form on residual, or the linear form stays.
- [ ] **P0.8 Bounded telemetry, second attempt.** `bench/sketch.py` does not exist; the telemetry block in
  `trainer/diag.py` is built but unjudged. Needs one 22-min GPU re-collect at the Tier-1 boundary. Gate:
  beats curve+diag on held-out curves by ≥ 0.005 nats; the first sketch scored +0.0032 and closed.

---

# Part 3 — Measurements, Tier 1 (GPU, ≤ 30 min each)

One GPU job at a time, launched through the scheduler, priced in the queue entry.

- [x] **P1.9 ALiBi instead of the learned position table** — DONE and it is the largest lever we own:
  −0.2819 nats at 3,000 steps (21σ, id 148), −0.3653 at 1,332 steps (id 141), and it DELETES the
  512×512 table from the artifact (−0.25 MiB, 3.7%). Not an init prior: step-1 val is identical across
  table/rope/alibi (8.9932/8.9961/8.9993), so the gap is the cost of FITTING the table (MEASURED 12:0x).
  Stacks with GCtrl16 to −0.3521, keeping 72.3% of the sum of parts (id 149). The wasm kernel and the
  artifact format now carry it (version 3, parity 9.83e-07, MEASURED 12:5x).
  **Hero-pin caveat:** an alibi model has 29,377,536 parameters against the pinned 29,639,680 (-0.885%),
  because the 512x512 position table is gone. That is inside the user's "around the same" for a comparison,
  but it is NOT the exact pin, so an alibi hero needs the user's word (same rule as P3.1).
- [ ] **P1.12 Learned ALiBi slopes (`pos_enc="lslope"`, our own)** — 46 min GPU, id 152 QUEUED. ALiBi
  fixes each head's decay at 2^(-8h/H); nothing in the derivation says that sequence is optimal for this
  model, and the observed gap is dominated by dropping the table, not by the shape (MATH 1.56). So make the
  shape learnable: 8 extra parameters (`Block.log_slope`, slope = exp(log_slope), initialised exactly at
  ALiBi so the arm starts bit-equal, `tests/test_model_lslope.py` pins that). Still table-free. Gate:
  lslope beats fixed alibi by **>= 0.02 nats** at 1,332 steps on wt2, else the decay sequence is already
  saturated and stays fixed. Export refuses lslope loudly until a file format exists for the slopes.
- [ ] **P1.10 ALiBi at long horizon, micro rung, 60k steps** — 104 min GPU, id 150, RUNNING. Every other
  lever's gap decays 2-3x between step 700 and the ship horizon (MATH 1.22), so the claim "alibi is worth
  −0.28" needs the long-rung check. Prediction on record: the gap SHRINKS (a table gets better with
  tokens), so a 60k gap near zero falsifies the mechanism above.
- [ ] **P1.11 ALiBi on the TinyStories shards** — 46 min GPU, id 151, RUNNING. The 3,000-step result is one
  corpus (wt2); the shipped artifact trains on `data/shards_full`. Gate: alibi ≥ 0.15 nats better here too,
  otherwise the Kaggle run below is not worth its 3.4 h.
- [ ] **P1.1 Muon × boundary at the reference rung** — 25 min, DONE: anti-stack held (+0.1048 fixed bump,
  +0.0879 GCtrl(16) over plain Muon, MEASURED 18:16). Shipped recipe is `muon_batch_noemb` alone and the
  boundary/GCtrl levers belong to the STE arm.
- [ ] **P1.6 Muon over a LONG horizon (micro rung, 60k steps)** — 32 min GPU, 2 arms, added because every
  Muon number we own is 700-1,332 steps and the ship run is 90k. The micro rung is where Muon's edge is
  SMALLEST (−0.070), so it is the conservative place to ask whether the edge erodes with steps: if the
  spectral gain decays like a lever's gap does (MATH 1.22), the reference-rung −0.3796 would shrink at the
  horizon the artifact is trained to. Arms: AdamW and `muon_batch_noemb`, 60k steps, eval every 2k. Gate:
  equal-step edge ≥ 0.05 nats at 60k; a decay to a tie would make Muon a short-run artefact.
- [ ] **P1.7 NS iteration count vs the exchange law** — 18 min GPU, 2 arms, needs a `--ns-steps` flag on
  `trainer/loop.py::Muon` first (~20 min code). Muon's step is 1.348x AdamW's and law 1.30 says that is where
  two thirds of the equal-step edge is eaten; the NS chain is 5 batches, so 3 should move `r` toward 1.2.
  Gate: `-g(3 NS) > b ln(r3/r5)` with b = 0.542 (Muon's own), else the iteration count stays at 5.
- [x] **P1.8 Inference throughput of the SHIPPED artifact** — DONE (no new script: `bench/artifact_metrics.py
  --speed` was the right home). CPU fp32-dequant forward over a full batch-8 x seq-512 window: **1,683
  ms/window = 2,434 tok/s**, fp32 footprint ~115 MiB against a 7.45 MiB file (15.4x), nats 1.4866 +-0.0203
  in the same run. MEASURED 20:3x. GENERATION is a different number and is now settled too (MEASURED
  21:1x, MATH 1.31c): 5.40 ms/token = **185 tok/s** at batch 1, 1,082-1,318 at batch 8, 2,197 at batch 32,
  from a hand-captured CUDA graph with bit-exact parity. The 1.02 ms the model docstring quotes does not exist
  here -- inductor dies on a missing `omp.h` and the cudagraphs backend never replays (16.4 ms). Generation is
  98.6% dispatch overhead, so the remaining win is a fused decode kernel, not a cache or a compile flag.
- [x] **P1.2 Warm GCtrl at G = 8** — done, val 4.7182 = **−0.1190** on the 90k state (G=4 −0.1118,
  G=16 −0.1241). Gain saturates: hyperbola `−0.125 (G−1)/((G−1)+0.36)`, and `p_inf G^0.87` = 0.0483 is
  constant to 1.2% (MEASURED 2026-11-28 17:55, MATH 1.35).
- [ ] **P1.3 147M probe on Kaggle** — 9 min of quota. One capacity point for the size axis. Gate: beats the
  30M at equal tokens by ≥ 0.02 nats, otherwise capacity is not the binding constraint and the quota goes
  to P3.1 instead.
- [ ] **P1.4 Depth-sharing placement** — 30 min. Where the shared block goes (early/middle/late) at the
  reference rung; interacts with P3.1's byte projection.
- [ ] **P1.5 `a` at the cliff edge, one arm** — 9 min. a = 0.95 on the reference rung scored −0.0058
  (unresolved). Re-run paired with a = 0.9315 + GCtrl(16) on the same seeds to see whether the cliff costs
  the gain or only the last increment. Gate: a difference ≥ 2 sd.

---

# Part 4 — Cheap (CPU under ~2 h, or GPU under ~1 h with a written gate)

- [ ] **P2.1 GQA at the reference rung** — 49 min. Gate: ≥ 0.02 nats better, or halves KV bytes at equal
  nats; otherwise refuse it permanently.
- [ ] **P2.2 Variance term F1** — 53.5 min. Does the loss's variance term change the recipe ordering at the
  reference rung? Gate: reorders two levers by ≥ 1 sd.
- [ ] **P2.3 Memorisation A/B** — 61 min. Distinguishes a model that memorises from one that generalises at
  this corpus size. Gate: a measured held-out/train gap curve, not a single point.
- [ ] **P2.4 Document-length filtering** — ~1 h. Gate: ≥ 0.02 nats at the reference rung with the same
  token budget; else drop.
- [ ] **P2.5 RoPE, one arm** — ~2 h build + one arm. Prerequisite for P3.9 only. Gate: 1024-window prose
  distinct-5 clears the recorded floor; without it, the long-context item stays blocked.
- [ ] **P2.6 Combo × aug composition at the micro rung** — 16 min. Additivity was 90–93% for the pair that
  ships; the combo configuration has not been checked against `aug`. Gate: measured composition ≥ 0.85 of
  the sum of parts.
- [ ] **P2.7 EMA shadow-weight smoothing on the ternary path** — DEMOTED (measured reason, MEASURED 18:12).
  The EMA remedy in the QAT oscillation literature addresses weights oscillating across the quantisation
  boundary; our band drift is monotone in both regimes (p grows under plain training, collapses under
  amplification), so the EMA mechanism does not apply. Kept only as a cheap arm if the controller's mass
  collapse itself is ever blamed for a loss.
- [x] **P2.10 Oscillation dampening (`--dampen`)** — REFUSED, arms 49/50 done (`--dampen 0.5` 4.7630 vs the
  pinned-`a` baseline 4.7610 = +0.0020 null; `--dampen 2.0` 4.7880 = **+0.0270 worse**; MEASURED 19:15).
  Code stays (`trainer/qat.py::ternary_boundary(dampen=...)`, silent-flag guard, 2 tests).
  Original plan:
  Nagel et al. 2022's dampening term, `lambda * (w - Q(w))/gamma` added to the backward pass only, so the
  forward stays bit-equal to `ternary_ste` (`trainer/qat.py::ternary_boundary`, `tests/test_qat_dampen.py`, a
  silent-flag guard refuses it without `--boundary`). Arms: warm 90k state, 700 reference steps,
  `--boundary 0.9315 0.05 --dampen 0.5` and `--dampen 2.0` against the recorded pinned-`a` warm arm.
  Gate: `<= -0.03` nats beyond the pinned arm at the same seed budget; below that it is a null and the
  oscillation literature's remedy joins the refusals.
- [x] **P2.9 Does the bump mass keep emptying over a whole run?** — DONE, `bench/p_ladder.py`: it does not.
  p grows 0.0520 -> 0.0907 over 90k steps with accelerating drift, and `G_max(p)` at the amplitude cap
  falls 16.23 -> 10.01 (MEASURED 18:12, MATH literature note 6). This closes the "floor" question and
  explains the pinned-`a` bleed as the reduced headroom.
- [x] **P2.8 Quantisation damage against training length** — DONE, negative: `bench/damage_ladder.py` over
  all 19 checkpoints (MEASURED 18:05). Not monotone (max at 10k, min at 55k), late rise <= 0.0036 nats at
  3 bits vs a 0.0107 floor, so the published growth-with-tokens trend does not transfer to per-row-scaled
  embedding quantisation. Consequence: P3.2 cannot be justified by a growing post-hoc penalty.

## Own proposals (2026-11-28 18:40) — the formulas and algorithms I want that no paper supplied

Each one exists because a measured number in this repo is currently a FIT that could be a DERIVATION, or a
combo that is currently measured one pair at a time.

- [x] **P2.11 Interaction law (DONE 20:34).** `bench/compose_law.py` + `tests/test_compose_law.py`. Form:
  `gain(A+B) = g_A + g_B + kappa (1-cos) |g_A|`, with the cosine MEASURED (`bench.muon_shape` for Muon's
  orthogonalised step, the STE gradient cosine under AdamW), so `kappa` is the only free constant:
  **kappa = 3.167 under Muon, 0.956 under AdamW**, worst residual 4.5e-3 nats over four pairs (below the
  0.0107-nat seed floor). The anti-stack is therefore the SAME damage term the AdamW pairs already carry,
  3.3x amplified by the orthogonaliser, and kappa sits within 40% of Muon's measured 2.29x step-norm lift.
  Predicts the queued falsifier id 62 (`muon x bnd0.5`) at **+0.008 nats** vs plain AdamW. Recorded limit:
  one measured cosine and one `g_A` per family, so it is a one-parameter match, not a validated curve.
- [x] **P2.12b Reference-sheet intake (DONE 22:4x).** Four formula sheets transcribed row by row, each with a
  status (HAVE / PARTIAL / REFUSED / TODO) in `docs/REFERENCE_SHEET.md`. Landed the one real defect they name
  (`--init-std`, arms 76/77 in P1.9); priced the two ternary quantiser variants on the reported checkpoint
  (`bench/quant_axes.py`: -0.0015 / -0.0017 / -0.0043 nats, all under the 0.0107 floor -> refused, MEASURED
  22:4x); named the STE scale path's missing term as 5% of the coefficient on active codes. Live candidates
  left there, cheapest first: `r_w` and gradient-SNR diagnostics (`bench/gns.py` is unrun), speculative
  decoding with a prompt-lookup draft, and an add/sub CPU kernel for the artifact.
- [x] **P2.12 Mask the STEP, not the gradient (DONE 22:5x, both halves favourable).** `trainer/loop.py::StepMask`,
  flag `--step-mask A S`, 3 tests. Muon + step mask 0.9315/0.05 = **5.2231** vs AdamW base 5.5442
  (**-0.3211**, -0.1262 at equal wall clock) and vs plain Muon 5.6281 (+0.0839) and Muon + gradient bump 5.7329
  (+0.1887) -> the anti-stack is about the GRADIENT, not per-weight modulation (MATH, MEASURED 22:5x).
  Attribution landed: AdamW + the same mask = 5.5456 (**+0.0014, an exact null**), so the 2x2 is
  {AdamW: gradient -0.1328, step +0.0014} x {Muon: gradient +0.1048, step -0.3211} and each optimiser eats the
  lever on the side where it applies its own normalisation (new law 1.43, MEASURED 23:5x). Still open from
  this line: the 1332-step stack (id 80) and the band-width/amplitude arms (ids 86/87).
- [x] **P2.12c (CLOSED 2026-11-29: the step mask is a no-op on top of Muon -- plain Muon 5.2240 vs every mask
arm 5.2170..5.2300 at init-700, and warm-3000 is the same inside noise. The -0.32 that the mask was
credited with is Muon's own edge over AdamW. Suppressor form worse at every width. See MEASURED 05:4x.) The step mask's schedule follows the LR, not the clock (DONE 23:4x, verdict pending on 3 arms).**
  New law 1.44 from `bench/stepmask_sim.py` (pure arithmetic on `ck.pt-090000.pt`, 4 s): a mask flips a code
  only within `reach = eps_r(1+a)`, `eps_r = lr/gamma`, and the measured cosine drops `eps_r` 0.0349 -> 0.0035
  over 3000 steps, so a PINNED amplitude loses 10x of its reach and at the end cannot move a settled weight at
  all (0.0067 r-units against a band of 0.05). That kills the "late churn" mechanism with distances, and the
  gain decay it was meant to explain is shared by mask-free levers. Landed: `--step-mask-anneal N`,
  `--step-mask-g G` and `--step-mask-reach R` on `trainer/loop.py::StepMask`, all guarded loudly; arms id 88
  (anneal 1000), 89 (closed loop G=4) and 90 (constant reach 0.035, the physics schedule -- amplitude RISES)
  at 3000 warm steps, gate: beat the warm-3000 Muon control 4.3317 by >= 0.03 nats, all three ties = the mask
  is an early transient only. The reach law's falsifier is ids 91/92 (`--min-lr-frac 1.0`, mask vs no mask at
  constant LR, 64 min): if the gain is a schedule effect it survives the flat LR, if it is a horizon effect it
  does not.
- [x] **P2.12d MY OWN CONTROLLER: amplitude follows the LR (DONE 00:3x, arm id 93).** `bench/flip_law.py`
  (synthetic STE sandbox, 9 s, CPU) was built to design and rank controllers; it falsifies itself as a ranking
  tool (law 1.45: it prefers the step side under Adam, the trainer measures the gradient side) and leaves two
  usable facts: the shipped multiplier is `1-a = 0.069` on 93% of the weights (a suppressor), and a mask only
  acts inside `reach = (lr/gamma)(1+a)` (law 1.44). So the amplitude worth paying is proportional to the LR.
  Landed `--step-mask-follow A` (`a(t) = A*lr(t)/lr_peak`, no horizon, no target, one number) with a bit-equality
  test against a frozen mask; arm id 93 races the pinned control (4.3317), the anneal (88) and const-reach (90).
- [~] **P2.13 Refit the Newton-Schulz polynomial to OUR gradient spectrum.** PARTLY SETTLED: the refit-4
  coefficients at 4 iterations (`_ns4`) measured **4.7169 vs 4.7265 warm Muon (-0.0096) at 576 vs 607 ms/step**
  (id 61) -- cheaper AND better, -0.0396 at equal wall clock by law 1.29. Remaining: refit at 2-3 iterations. The (3.4445, -4.7750, 2.0315)
  coefficients are tuned for a generic spectrum; law 1.30 says the NS chain is the whole reason `r = 1.348`.
  Measure `svdvals` of the real per-matrix gradients (CPU, one batch each from `ck.pt-090000.pt`), then
  minimise `||P(S) - I||` over the *measured* spectrum for a 2- and 3-iteration polynomial instead of the
  paper's 5. Cost ~45 min CPU + one arm. Gate: `r` drops toward 1.2 at equal or better `g` on the small
  rung; a cheaper chain with the same step is a gain that costs nothing.
- [~] **P2.14 Derive the 0.87 instead of fitting it.** PARTLY SETTLED (MEASURED 19:37): the exponent is
  resolved to 0.87-0.95 by leave-one-out over four targets (0.914 fit), and the naive `p_inf*G` invariant is
  rejected (monotone residuals). What remains is the derivation itself, not the number.
  Original text: `p_inf * G^0.87 = 0.0483` is constant to 1.2%, but 0.87
  is a number we chose by regression. The boundary multiplier peaks exactly at the threshold, so mass leaves
  the band as a first-passage problem with a drift proportional to `(G-1)`: that predicts an exponent, and
  the prediction is checkable against the four measured arms. Cost ~40 min CPU, sympy + the recorded traces.
  Gate: a closed form within 0.1 of 0.87 with no free parameter; otherwise the exponent stays a fit and the
  MATH note says so.
- [x] **P2.15 Artifact bytes as a knapsack — DONE as an explicit frontier** (docs/SHIP.md "The bytes/nats
  frontier", MEASURED pieces from `bench/byte_price.py` + `bench/trit_pack.py`). The result is not one
  optimum but two answers: same bytes -0.0205 nats (w15 refit), or same nats and **-2.21 MiB** (w15 + 4-bit
  emb/pos + base-3 radix). Combined rows assume additivity and need one `bench.score` each.
  Original text: MATH 0.30 prices each group separately
  (0.001-0.048 nats/MiB) and the Fisher bound is only valid for uniform widths, so the frontier between
  bytes and nats is currently a table, not a curve. Solve `min Sum nats_g(b_g) s.t. Sum MiB_g(b_g) <= B`
  with the measured per-group prices and the reported `H_ii` masses: the Lagrangian gives `bits_g` in closed
  form and one frontier curve per budget. Cost ~45 min CPU, no GPU. Gate: at the shipped 7.45 MiB the
  allocation beats the shipped one on predicted nats, and the first arm at any reallocation must land inside
  the predicted band.
- [ ] **P2.16 Time-optimal sequence-length curriculum.** Law 1.31b says the step is `MACs/R + 32.4 ms` and
  the attention term is 0.3% at T=128 against 1.2% at T=512, and the curve law says the marginal nats per
  step fall as `c(L-A)`. Together they define `T(s)` that maximises nats per second: cheap steps early when
  the marginal gain is high. Cost ~1 h code + 2 arms. Gate: `>= 0.03` nats at matched wall clock, else the
  constant `T` stays and the curriculum joins the refusals.
- [ ] **P2.17 Schedule-free as the F26 test.** F26 (cosine decay) depends on `--steps`; the schedule-free
  iterate averaging removes that dependence (Defazio 2024). Cheapest possible implementation: keep AdamW,
  average `z` and `x` in the loop. Gate: at 700 steps it matches cosine to 0.01 nats AND at 350 steps it is
  not worse than the 700-step cosine arm by more than 0.02 — that is what "no horizon" has to mean.

---

# Part 5 — Backed by measurement or theory (hours, or quota; quote the price and the gate before starting)

Nothing here starts without a written gate and a stated cost. Two of these change the artifact and need the
user's word first.

- [x] **P3.1a The one-launch predictor** (measured, 2026-11-28 21:4x, MATH row 1.40, tool
  `bench/train_once.py`, tests `tests/test_train_once.py`): the hero budget is 29,639,680 params, one launch,
  each shard token seen once = **94,543 steps**. Endpoint = token law `0.6134 + 2.4417 D^-0.1514` plus one
  measured anneal constant (-0.1202) = **1.4837** against the shipped run's measured **1.4888** (out of sample
  across 368M -> 387M, -0.0051 nats). Levers priced in epochs at that budget: GCtrl(16) 2.95, bnd0.9315 2.59,
  gradient rule 2.02, Muon 24.3 (>= 3.6 doublings at the local slope). Refusal printed, not papered over:
  Muon is +0.0839 at 700 steps and -0.3796 at 1,332, so no extrapolation to 94,543 is attempted until the
  micro 60k pair (ids 51/52) anchors the horizon.
- [ ] **P3.1 Combo retrain** — 3.1 h, **changes the artifact**. Shrinks parameters ~53%; interacts with
  P3.2 on the same bytes. Needs the user's word before launch; the shipped file is 7.451 MiB / 1.5050 nats.
  HERO CONSTRAINT (user, 2026-11-28): the next hero run must stay at **exactly 29,639,680 params**; epochs and
  schedule are free. Any combo that shrinks params is therefore a separate artifact, not the hero.
- [ ] **P3.2 Embedding trained at 4 bits** — 3.1 h, changes the artifact. Post-hoc 4-bit emb costs
  +0.0246 nats (Part 1.5); the question is whether training at 4 bits recovers part of that. Gate: ≥ 0.96
  on `bench/coherence.py` and no more than +0.010 nats.
- [ ] **P3.3 `aug` at the TinyStories reference rung** — 3.1 h. Only if P2.6 shows it composes with the combo.
- [ ] **P3.4 SwiGLU reference confirmation** — 3.25 h. Gate: ≥ 0.02 nats; otherwise refuse.
- [ ] **P3.5 Alpha-transfer F3** — 105 min per seed, two seeds. Gate: transfer beats retraining from scratch
  by ≥ 1 sd at equal wall clock.
- [ ] **P3.6 Fused CUDA transformer step** — days of kernel work. The prototype, the VRAM law and the nats
  price already exist (`bench/graph_step.py`, `bench/vram_law.py`, `bench/ms_to_nats.py::gain`); the first
  step is a CUDA-graph capture parity run, which is already queued at 6 min.
- [ ] **P3.7 Pipelined tensor-core int8 GEMM** — days, and now priced by MEASUREMENT instead of a spec
  sheet: the Kaggle T4 probe (`docs/MEASURED.md` 20:26) ran our kernels at **0.93 T-MAC/s = 1.4% of the T4's
  65 T-MAC/s int8 tensor peak**, 55.1 ms of GEMM per step. At tensor-core rate the same GEMM is 5.7 ms and
  the whole hero run drops from **2.5 h (int, measured) to ~1.1 h** — 70x of headroom on the dominant term,
  the largest single speed item left in the project.
- [ ] **P3.8 Ternary QAT of a real fp16 checkpoint** — needs an fp16 checkpoint first; then the recorded
  bit-width damage curve becomes a training question rather than a post-hoc one.
- [ ] **P3.9 Long native context** — 4–5 h, blocked on P2.5.
- [ ] **P3.10 Dense 147M endpoint** — weeks of quota; only after P1.3 says capacity binds.
- [ ] **P3.11 The isotime sizing law — the one formula that decides the ship.** Every lever we price is a
  nats-per-step or nats-per-byte trade; none of them answers "at a FIXED number of GPU-seconds, is it better
  to widen the model, lengthen training, or improve the optimizer?". Law 1.31b makes the cost side exact
  (`t = MACs/R + t0`, so steps scale as 1/N) and the curve law makes the step side exact (`dL/ds = c(L-A)`),
  so what is missing is only the capacity side: `dL/d ln N` at fixed tokens. Two rungs give it (micro vs
  reference at matched tokens, which we already have as `logs/` arm pairs), and the ternary saturation term
  comes from MATH 1.24. Cost: ~2 h CPU to fit on recorded arms, then one Kaggle arm to hold tokens fixed at
  a third size. Gate: predicts the recorded reference-vs-micro loss gap at equal wall clock to 0.03 nats;
  once it does, the recipe question becomes an optimisation instead of a queue.

---

# Part 6 — Speculative

No measurement backs the mechanism here. Each item needs a cheap falsifier before it gets a GPU hour.

- [ ] **P4.1 QLoRA and GRPO** — both need a reliable decode loop, which is P3.6.
- [ ] **P4.2 Speculative drafter for decode** — decode is launch-bound at 9.4 ms/step; a drafter cannot pay
  until P3.6 exists.
- [ ] **P4.3 KV eviction / sliding window** — worthless at 512 context; only exists past P2.5.
- [ ] **P4.4 Cross-layer KV sharing (K8/V4)** — plausible byte win, unmeasured; falsifier: KV bytes and
  nats at the reference rung.
- [ ] **P4.5 Sparse experts at this size** — no measurement supports routing at 30M parameters.
- [ ] **P4.6 SubLN, differential or gated attention** — architecture guesses; each needs its own arm and a
  ≥ 0.02-nat gate to survive.
- [ ] **P4.7 Test-time compute / latent reasoning** — no harness exists; would need P4.1's decode loop first.

## Speculation fuelled by the recorded data (2026-11-28 18:45)

Every item below is an inference from numbers we already hold, not a guess from the literature. Each carries
the cheapest thing that could kill it, and a null is a result: the refusal list is 26 entries of data.

- [ ] **S1 The ternary quantiser self-organises to maximum code entropy.** The HARD zero fraction on the
  shipped codes is p0 = 0.33-0.36 (measured, `bench/trit_pack.py`), and H(p) peaks at p = 1/3, so the code
  stream is already at its entropy maximum — which is why 0.198 B/param came out as the floor for free. The
  SOFT bump mass meanwhile grows 0.0520 -> 0.0907 under plain training and collapses to 0.03-0.05 under the
  controller: two different p's, doing two different jobs. Speculation: any sparsity-inducing change (TTQ's
  learned cells, an explicit L0 penalty, pruning with fine-tune) must move p0 AWAY from 1/3 and therefore
  costs bytes as well as nats, so sparsity is a byte lever only when it is free in nats. Falsifier: one arm
  with an L1/L0 penalty, measure p0, H and the file size together; if the file grew while nats improved the
  trade is priced wrong everywhere in MATH 0.25.
  PREMISE CONFIRMED BY OBSERVATION (MEASURED 19:35): on all 19 checkpoints H = 1.583-1.585 bits against
  log2(3) = 1.58496, i.e. 99.94% of the ceiling all run long, and the zero fraction's drift 0.310 -> 0.350
  costs 0.001 bits/weight. The killer (an L1/L0 arm) still needs a `--l1` flag and one arm.
- [ ] **S2 The controller's floor is a model-invariant constant.** `p_inf * G^0.87 = 0.0483` is constant to
  1.2% across three G targets on ONE model. If the mechanism is a per-step flux balance (the bump pushes
  mass out of the band, the boundary re-supplies it) then the constant is a property of the dynamics, not of
  the width. Falsifier: GCtrl(16) at 147M for 9 min of quota; p_inf must land within 20% of 0.0043. Second
  half: the saturation constant `g_max = 0.125` may itself be `const / layers` (8 layers here = 1/8), which
  the depth 4 arm (`--layers 4 --depth 2`) would separate in one 9-min run at the same G.
- [x] **S3 Muon's edge is the gradient spectrum's condition number — KILLED (MEASURED 19:20, MATH 1.38).**
  The gradient's spectral spread barely moves across rungs (1.24x) where the edge moves 5.43x, and the
  flatness metric even runs the wrong way (0.41x). `bench/spectrum_edge.py` VERDICT FAIL. The capacity story
  is wrong; whatever Muon uses is trajectory, not start-of-run rank structure.
- [ ] ~~S3~~ (kept for the record:) The edge grows with rung (-0.070 /
  -0.273 / -0.380 for micro/small/reference) and Muon's only action is to flatten singular values. If the
  edge is `c_opt * ln(sigma_max/sigma_median)` then it is computable on CPU from one batch per rung, with no
  training at all, and it also predicts where the edge VANISHES (a gradient that is already flat, e.g. at
  init or under a tiny LR). Falsifier: measure the per-matrix `svdvals` of the first-step gradient at the
  three rungs; if the ratio does not order the three recorded edges, the capacity story is wrong.
- [ ] **S4 The nulls split into exactly two classes, and that is the useful law.** Every modulation of the
  STE gradient's MAGNITUDE PER WEIGHT (boundary kernel, dampening, GCtrl) helps that arm and is inert or
  harmful to Muon; every trajectory/scale change (schedule-free, NS refit, LR shape, Prodigy-style online
  control) is a DIRECTION change and should be null for the STE arm at a fixed budget. If true, the whole
  space collapses to a 2x2: pick the arm, then only one half of the toolbox is live. Falsifier: P2.17
  (schedule-free) must be a null under the STE rule and P2.13 (NS refit) must matter under Muon; one
  counter-example kills the dichotomy and it becomes an observation about three arms instead of a law.
- [x] **S5 The exponential `c = 0.194` is a property of the CORPUS, not the model — FALSIFIED AND REPLACED
  (MEASURED 19:20, MATH 1.37 correction).** `bench/corpus_c.py`: 330 curves, between-experiment sd of c
  0.096-0.098 vs within-experiment 0.008-0.010 (10-12x), so c belongs to the experiment, and with one
  labelled corpus pair in the tree corpus and rung cannot be separated. The sharper result: c is
  WINDOW-specific inside a curve - median 0.084 on the first 10%, 0.005 (grid floor) from 10% on - so
  0.194 is the first-quarter exponent of long curves. Every quoted exponent now carries its window.
- [ ] ~~S5~~ (kept for the record:) `dL/d ln s = c(L-A)` is a
  self-similar relaxation; if `c` is set by the data's novelty rate then two rungs on the same corpus share a
  c and two corpora do not - which would make every stopping rule portable across sizes and none across
  data. Falsifier: refit c per corpus on the recorded `logs/` curves (wt2 vs TinyStories, several rungs
  each); the corpus must explain more variance in c than the rung does. No GPU, ~30 min CPU, and it also
  tightens the seed-floor table.
- [x] **S6 The embedding frontier is frequency-shaped, not Fisher-shaped — KILLED, in the wrong direction
  (MEASURED 19:20).** `bench/hess_bound --mixed --rank all`: corpus frequency OVER-predicts the recorded
  mixed-arm saving 2.86 / 2.94 / 3.11 / 3.95 at 10/15/20/30% rows while Fisher under-predicts 0.56 / 0.39 /
  0.27 / 0.12, and the product ranking is bit-identical to frequency (Zipf dominates). Residue: the truth
  sits between them at sqrt(fisher*freq) ratio 1.30 / 1.12 / 0.99 / 0.80 - a hint, not a law.
  **Closed for good (MEASURED 20:2x):** the whole product family `mass * freq**(1/p)` was swept at
  p = 1/2/4/8/16 and every member is BIT-IDENTICAL to the plain frequency ranking (freq spans ~5 orders of
  magnitude, the Fisher mass ~1), so no multiplicative interpolation exists between the two scores; and the
  recorded mixed numbers (0.0009-0.0023 nats) are 5-12x below the 0.0107-nat seed floor, so the 1.7-6x
  "under-predicts" reading is a comparison of two noise-scale quantities. Any mixed-precision ranking has to
  be re-measured above the floor first.
- [ ] ~~S6~~ (kept for the record:) Fisher-ranked mixed masks
  under-predict the recorded saving by 1.7-6x, and emb carries 36% of the Fisher mass but 4.19 MiB of the
  7.45 MiB file. Speculation: what matters for a token's embedding precision is how OFTEN the token appears
  (the row's gradient is a sum over its occurrences), so a Zipf-/frequency-ranked allocation should track the
  recorded mixed-precision curve where the Fisher rank does not. Falsifier: rank rows by corpus token count
  from the shard manifest, apply the same 10/15/20/30% masks, compare predicted-vs-recorded on the four
  numbers `bench/hess_bound.py --mixed` already prints. Pure CPU.
- [ ] **S7 Replace the closed-loop controller with an open-loop schedule and keep the gain, drop the cost.**
  The controller's whole value is holding G while p drifts, and we now know p's drift exactly
  (`p_inf + A e^{-rate t}`, four traces, 3.1% of p(0)). So `a(t) = a(G(p(t)))` can be computed offline: the
  same amplification, no weight pass, and the measured 7-9% step-time cost of the boundary kernel
  (`lever_time.py`: r = 1.079) disappears - that is 0.037-0.07 nats of recovered budget, worth more than the
  difference between G = 8 and G = 16. Falsifier: one arm with the open-loop a(t) against the recorded
  GCtrl(16) trace at the same budget; within 0.01 nats and no extra step cost means the closed loop was a
  development tool, not the product.

---

# Part 7 — Refusals (measured negative — do not restart)

Each line is a decision. Reopening one requires a new measurement that contradicts the recorded number.

- **Export-time refit of the ternary row scale**: the least-squares scale `<w,q>/<q,q>` is the exact
  weight-MSE minimiser and costs **+1.92 nats** (1.53517 -> 3.45434 on the hero corpus); the trained scale
  sits at a quadratic minimum with +-3.4% tolerance. relMSE is not a nats axis. Closed (MATH 1.47).
- **Vocabulary 4096**: 0.16 BPB worse at equal tokens. Closed.
- **Lion** (lr/5, lr/10): +0.5799 / +0.3955 nats at equal steps. **SGD**: +2.2242. Closed.
- **QK-norm** +0.104, **2x LR** +0.311, **rank-96 emb** +0.614 nats. Closed.
- **a = 1.0 with s ≤ 0.1** loses 0.09–0.11 nats at equal wall clock. The boundary must be shaped by `a`.
- **Per-tensor / per-row GCtrl** is a no-op while the amplitude cap binds (MATH 1.33).
- **Per-matrix Muon arms** lose at equal wall clock; **a 5th NS iteration** buys 0.0004; **Muon + boundary**
  anti-stacks (MATH 1.34).
- **SDPA backend switch**: efficient is already the default; forcing math costs +11.9% step time.
- **Ranking embedding rows for a masked bit budget**: no composite score works (MATH "A masked bit budget
  cannot be priced by a ranking score"), and the recorded masked savings are 5-12x below the seed floor.
  Bit widths yes, row masks no, until one is measured at >= 0.03 nats.
- **`--compile` on short arms**: 4,513 tok/s at 60 steps vs 10,406 eager (inductor spends ~42 s compiling).
- **`--int` with QAT levers**: the dp4a kernels never reach the STE, so the flags are inert — now refused.
- **Self-distillation at equal size**: +0.0355 nats; nothing transferred. **QLoRA/GRPO**: blocked on a
  decode loop. **Gradient boosters, pyoperon, changepoints, stumpy** as law finders: measured above, they do
  not beat the power law (and pyoperon segfaults on this Python).
- **Closed-form bump mass** from a uniform or half-normal row density: −59%/−81% error. The controller keeps
  the weight pass.
- **Diagonal Fisher for mixed per-row masks**: 1.7–6x under-prediction. Uniform widths only.
- **Oscillation dampening** (`--dampen 0.5` / `2.0`): +0.0020 / +0.0270 nats on the pinned-a warm arm.
- **Corpus-frequency embedding ranking**: over-predicts the mixed-arm saving 2.86–3.95x where Fisher
  under-predicts 0.12–0.56x. Neither ranks the embedding frontier; the product is bit-identical to frequency,
  and every member of the family `mass * freq**(1/p)` is bit-identical too (MEASURED 20:2x). The recorded
  mixed curve itself (0.0009–0.0023 nats) is 5–12x under the 0.0107-nat seed floor, so it must be re-measured
  above the floor before any ranking is priced against it.
- **Gradient condition number as Muon's edge**: 1.24x across rungs against the edge's 5.43x (MATH 1.38).
- **Adam's beta2 as the boundary lever's decay clock**: predicted half-life 1000 steps from `1/(1-beta2)`,
  measured **3119 steps** on the 60k pair, and the exponential form ties a pure log (rms 0.1817 vs 0.1839),
  so neither the mechanism nor the decay shape is resolved (MEASURED 19:52).
- **A fixed amplitude sweep as a lever measurement**: it is a cliff sweep, 0.084 nats of drift damage; sweep
  the held-G controller instead (MEASURED 19:15).
- **Kaggle v24 artifact** 1.7731 vs the local 1.5050 at 1.52x the tokens — the cloud copy is behind, not ahead.

---

# Part 8 — Gates to copy into every new arm

1. Data guard first: `--val` must come from the same corpus as `--train`, or the arm refuses to start.
2. One GPU job; the scheduler enforces the lane, not the operator's memory.
3. Seeds: two for a screen, three only near a gate; pair by seed and quote se.
4. Noise floor 0.0107 nats (seed sd). A difference inside one sd is reported as unresolved, never ranked.
5. Price every lever at equal wall clock with law 1.29 before calling it a win; `r` comes from the same log.
6. Record sec/step and peak VRAM for every arm, or the price cannot be computed later.
7. One claim, one verification line, in the same answer — the test, the log, or the number.


## Our own algorithms, and what each one returned (2026-11-29 17:0x)

Everything here is code that exists because of this repo's measurements, not because a paper supplied it.
Each row is a verdict, so a later reader does not have to re-litigate it.

| own algorithm | file | measured return |
|---|---|---|
| **Batched Newton-Schulz** - group matrices by shape, one `bmm` per group (18 launches -> 5), spare the tied embedding (36.1% of NS flops) | `trainer/nsbatch.py` | NS 0.45 -> **1.72 T-MAC/s** (91% of cuBLAS fp32); step ratio r 1.35 -> 1.21; at equal wall clock -0.0396 nats (id 61) |
| **`muon_batch_noemb`** - the shipping optimiser: batched NS + tied embeddings on AdamW | `trainer/loop.py::Muon` | -0.3796 nats at reference rung/1332 steps (id 25); -0.2448 at init-3000 with `lr 0.01` (id 129) |
| **Open-loop amplitude controller** - `mass(t) = p_inf + (p0 - p_inf) exp(-rate t)` replaces the closed loop | `trainer/gctrl.py::GOpenLoop` | amplitudes match the closed loop to 0.2% (7 tests) and the warm-700 arm is 5.5e-5 nats from it (id 74): the controller needs no live measurement |
| **Follow-the-LR step mask** - `a(t) = A lr(t)/lr_peak`, derived from `reach = (lr/gamma)(1+a)` | `--step-mask-follow` | **NULL**: -0.0003 (id 96) / -0.0080 (id 93) / -0.0012 (id 90). The reach law is right; the schedule is below the seed floor |
| **Reach solver** - hold `(lr/gamma)(1+a)` constant instead of the amplitude | `--step-mask-reach` | null (-0.0061 id 97, capped +0.0059 id 98) but it produced the law that kills the late-churn story (MATH 1.44) |
| **Composition law** - `gain(A+B) = g_A + g_B + kappa (1-cos) abs(g_A)` with the cosine measured | `bench/compose_law.py` | kappa 3.167 Muon / 0.956 AdamW, worst residual 4.5e-3 nats; predicted the falsifier at +0.008, measured +0.0020 |
| **One-launch value predictor** - `nats = A + B D^-c` + anneal term, inverts to a token price | `bench/train_once.py` | one-epoch 1.4837 vs hero 1.4888 (-0.0051, out of sample); every lever becomes a token count (GCtrl16 = 1,144M tokens) |
| **Code rewrite** - fold a low-rank repair into the ternary codes | `bench/code_rewrite.py` | **CLOSED**: the correction reaches 0.020 of one code step, 38 of 25,165,824 codes flip, nats unchanged (MATH 1.46) |
| **Static cliff census** - predict a mask's worth from weight geometry | `_tmp/cliff_census.py` | **FALSIFIED**: 1.023x crossing share where the measured gain is -0.32, 1.326x where it is -0.016. Worth is an optimisation-path property |

What this table says about the stack: the levers that survive are the ones that change WHICH function the
optimiser applies (spectral normalisation, a mass-tracking amplitude); the ones that die are all per-weight
magnitudes on top of an already-normalised update. That is the commutation failure in MATH 1.43, and it is
also why the only never-null lever is GCtrl on AdamW.

---

# Part 9 — The compression lane (added 2026-12-01, not started)

The zoo asked whether ternary weights are a toy. Compression is the sharpest test: the archive is the score,
the model is part of the archive, and one core with no GPU must decode it. Two benchmarks matter and both run
**our binary on their hardware**, so every number here must survive a recompile elsewhere.

## 9.1 The two benches, as verified on their own pages

- **LTCB** (Matt Mahoney, `mattmahoney.net/dc/text.html`, updated 2026-11-29). Ranked by **total size = compressed
  enwik9 + a zip of the decompresser and every file it needs**. Options are chosen by Mahoney for best size;
  if no zip is supplied he builds one. Speed and memory are reported but **do not affect rank**. `Comp`/`Decomp`
  are ns/byte on *his* machines or an author's, footnote shows which. `Mem` is peak MB.
- **Hutter Prize** (`prize.hutter1.net`). Two official machines: **AMD Ryzen 7 @ 3.6 GHz (Linux)** and
  **Intel i7-1165G7 @ 2.79 GHz (Windows)**. One core, **no GPU**, ≤ 10 GB RAM, ≤ 100 GB disk, source included,
  runtime < `70,000/T` hours with `T` = Geekbench 5 single-core (≈1,300–1,400 ⇒ **50–54 h**) ⇒ **≈5,150–5,556
  bytes/s** to decode and the same again to compress. Money: `500,000 × (1 − S/L)`, record `L = 100,424,672`
  bytes (`fx2-cmix-T`), i.e. ≈ €4,980 per MB saved.
- Both machines have AVX2, so the decoder must pick it at **runtime** (`__builtin_cpu_supports("avx2")` +
  `__attribute__((target("avx2")))`) and still build and pass with plain `gcc -O2`. Never require `-mavx2`.

## 9.2 What is measured so far

| item | number | where |
|---|---|---|
| exact archive from the d384/6 byte LM (3,000 steps, 6.30M params) | 199,680 symbols → **42,598 bytes = 1.7067 bits/byte** | MEASURED "first REAL archive bytes" |
| coder overhead | **+0.00024 bits/symbol**, 4,000-symbol roundtrip exact, uniform 256-way = 8.0039 bits | `zoo/ac.py --check` |
| weights, 2-bit packed | 1.50 MiB ⇒ 0.0126 bpc of 1 GB ⇒ **total 1.7192 bpc** | same section |
| cost | 12.4 s forward + 5.6 s coding per 200k bytes | same |
| ternary SIMD kernel | **22.74 G-MAC/s = 9.2 MAC/cycle**, single core, Xeon E5-2620 v3 @2.4 GHz | `bench/ternary_matvec.c`, median of 3 |
| param budget at the prize clock | 24 G-MAC/s ⇒ 3.8M params; **40 G-MAC/s on a prize core ⇒ ≈7.2M params** | MEASURED "Hutter Prize clock" |
| mixing with adaptive order-1/2 counters (0 archive bytes) | **+0.0086 bits/byte (0.5%)** — a trained NN subsumes them | `zoo/mix_eval.py` |

## 9.3 Where there is a vacant row, and where there is not

Parsed from the LTCB table (enwik8 column, 2026-12-01):

| line | ratio | holder |
|---|---|---|
| record | 0.984 | fractal-zip (10 GB) |
| 3rd–5th | 1.170 / 1.193 / 1.196 | cmix (30.9 GB), nncp (7.6 GB), cmix-lex (9.4 GB) |
| **rank 10 cutoff** | **1.20** | 15.0 MB |
| best NN in the small band | 1.625 @ 10.8 kB/s | lstm-compress v3 |
| **best ratio at ≤ 32 MB RAM** | **1.663** | bsc (8 MB) |
| best ratio at ≤ 128 MB RAM | 1.643 | nanozipltcb (64 MB) |
| best ratio at ≤ 512 MB RAM | 1.459 | mcm (281 MB) |
| ours today | **1.4518 bpc** @ 2.6 kB/s, ~30 MB (30,000-step d384/6, MEASURED 07:5x) | this repo |

Consequences, stated so they are not re-argued:

- **Speed is never ours.** A 256-way-softmax NN cannot win a speed column at any ratio; classical CM at our
  ratio runs in megabytes/s. Do not spend compute chasing that column.
- **Top-10 overall (1.20) needs 70–100M params and A100-days** (megaByte class). Out of reach on 4 GB VRAM;
  possible only as a 3–4 week Kaggle P100 lane.
- **The vacant row is ratio-at-small-RAM.** We are 0.05 bpc behind the best compressor that fits in 32 MB, at
  1% of one epoch of training. Nothing published reaches 1.4–1.5 bpc below **281 MB** of RAM. A 7M-param
  ternary net carries its whole model in 1.5 MiB, so 30 MB total is the weapon, not the compromise.

## 9.4 The stages, cheapest gate first (each stage can kill the next)

| # | work | price | gate that kills it |
|---|---|---|---|
| **S0** | d384/6 at 30,000 steps (id 161) | **DONE: 1.551 bits/sample held-out, archive 1.4392 bpc, total 1.4518** | gate was ≥1.65 kills — PASSED with 0.20 spare |
| **S1** | bitwise coding: 8 binary decisions conditioned on the byte prefix instead of one 256-way softmax | **CLOSED — not built**, the whole quantisation gap is 0.0091 bits/byte (MEASURED 09:3x) | would have been −0.03; recoverable is 0.0091 |
| **S2** | 30M-param ternary byte LM (d512/8L, ctx 1024, ALiBi) — 1 epoch then 8 epochs | 4 h + 20 h GPU, or Kaggle P100 | **≤1.55** (beats the ≤32 MB record at 1.663) |
| **S3** | dynamic evaluation: adapt weights on the file being coded, bit-symmetric so the decoder does the same | ~4 h | −0.05 bits/byte |
| **S4** | PAQ-lite mixing: 6 sparse/skip/word contexts + logistic mixer + APM, stacked on the net's logits | ~1 day, the 20-year part | −0.05 bits/byte |
| **S5** | WRT-style word/dictionary transform | ~4 h | −0.03 bits/byte |
| **S6** | one self-contained `zoo/tnc.c` decoder (weights blob + coder + net, runtime AVX2 dispatch) validated **bit-exact** against `zoo/byte_lm_archive.py` | ~1 day | any non-zero byte difference |
| **S7** | submit to LTCB (Mahoney runs and publishes it); Hutter variant only if ≤7.2M params and ≤5,556 B/s | free | — |

Expected landing with S1–S5: **1.30–1.40 bpc at ~3 kB/s in ~30 MB** ⇒ the ≤32 MB row taken by ~0.25 bits, and
~0.06 behind mcm which needs 9x the RAM.

## 9.5 Refusals recorded for this lane

- **Order-1/2 counter mixing**: +0.0086 bits/byte. A trained NN already subsumes short contexts; only
  individually strong sparse/word/indirect models can pay. Do not retry with weak models.
- **Estimating an archive from a loss**: always code real symbols. The estimator flatters by 0.02–0.1 bits and
  hides coder defects (`zoo/ac.py --check` exists for that reason).
- **Non-bit-identical decoder**: a single differing byte invalidates the entry. S6's gate is exactness, not loss.

---

# Part 10 — Proving ternary is not a toy (added 2026-12-01, not started)

The question the whole repo answers is narrow and public: *does a ternary LLM train, keep training, and scale?*
Three claims must be defensible, each one a chart with a gate, not an adjective. Everything below is a lever
towards those three; nothing here is a new idea about quantisation, it is the missing evidence.

## 10.1 The three claims and the evidence each needs

| claim | what actually proves it | what we have today |
|---|---|---|
| **C1 — it trains on epoch 1** | hero 1.3956 nats at 6.83 MiB, reproduced by `tools.check` | done, shipped (`artifacts/v35_emb4.npz`) |
| **C2 — it keeps training past epoch 1** | an epoch curve E=1..5 at one rung, with the decay law and the fresh-vs-repeat distinction | **one point**: epoch 2 = −0.0161 vs epoch 1 (Kaggle v36, 1.3795) |
| **C3 — the gap to fp32 does not open with size** | ternary and fp32 at 4 sizes, equal tokens and steps, Δ(size) with a fitted exponent | **two points, and they close**: +0.0170 nats at 5.313M vs +0.0096 at 29.64M (MEASURED, GSM8K fp32 control) ⇒ Δ ∝ M^−0.32, i.e. +0.0031 nats predicted at 1B. Published anchor for the sign: BitNet b1.58 reproduces +0.0429 nats at 700M, +0.0036 at 1.3B, −0.0130 at 3B (HF `1bitLLM/bitnet_b1_58-xl` card, paper 2402.17764) ⇒ theirs decays at M^−4.0. Both shrink; ours shrinks far slower, so our 1B extrapolation is the pessimistic one. **Ladder measured at a converged horizon (3000 steps, ids 184/185/178)**: ternary beats fp32 by +0.0938 / +0.4140 / +0.7253 nats at micro / small / reference, i.e. the gap grows with size rather than closing (MEASURED 2026-12-01 15:5x). Caveat: fp32 runs the same LR ladder, and the ternary per-row scale is an implicit preconditioner (MATH 1.43), so part of the gap is tuning. Missing: still no point above 29.6M, and the 700-step points above are unpaired rungs of one arm family |
| **C4 — 1B is reachable** | three laws that bound a 1B run: bytes `0.198 B/param`, step `t = MACs/R + t0`, level `nats = c + a D^-b`, plus one anchor above 30M | laws exist at ≤29.6M; no anchor above it |

Anchors already measured, to be quoted rather than reinvented: `nats = 0.6134 + 2.4417 D^-0.1514` (D in millions,
**three points — a rung-local fit, LOO 0.17**), lever gains that grow with rung, the 0.0107-nat seed floor, and
the rung table (`tiny` 31 ms, `micro` 104 ms, `small` 334 ms, `reference` 459 ms per step).

## 10.2 The levers, cheapest gate first

| # | lever | price | gate that kills it | what it changes |
|---|---|---|---|---|
| **T1** | **fp32 vs ternary ladder**: 4 sizes × {ternary QAT, fp32} at equal tokens and steps, 2 seeds | **~50 min** (tiny 2 + micro 5 + small 17 + ref 20, plus evals) | ternary−fp32 gap must not grow with size; if it does, C3 is false and the release changes its wording. **The exponent is already bracketed: ours M^−0.32 (two rungs, +0.0170 → +0.0096), BitNet's M^−4.0 (three sizes, cited)** — T1 exists to turn two unpaired points into a ladder and to find whether the truth is near 0.3 or near 4 | the anti-toy chart, and the only honest source of a Δ(size) exponent |
| **T2** | **step curve, DONE 2026-12-02**: `small`, 30,000 steps (2 passes of the 90M enwik8 shard, 8,448 s), held-out 8.5873 -> 2.6978 (3k) -> flat to 15k -> **1.8495** (30k). A 3k horizon sits in the flat phase and understates final quality by 0.85 nats; the whole gain arrives in the LR decay phase. Numbers: `docs/MEASURED.md` 2026-12-02 11:2x. The repeat-token half is still open: `trainer/data.py:149` samples offsets i.i.d., so there is no epoch order to hold fixed (a pass-ordered loader is a feature, not a flag) | **3.2 h spent** |
| **T3** | **distillation** fp32 30M teacher → ternary student, on logits with temperature | 2 × 20 min screen, then 12 h hero-sized | −0.03 nats at the screen; below that, drop it (self-distillation at equal size already returned +0.0355) | BitNet's actual recipe; the likeliest large free gain |
| **T4** | **context 512 → 1024 → 2048** with ALiBi, reference rung, 1332 steps | 40 min/arm | quality must not regress and the artifact must stay legal (ALiBi has no table, so this is exactly the case it should win) | C4: sequence length is the first thing a 1B claim is asked about |
| **T5** | **shape law** at fixed params: base d512/L8 vs wide d768/L4 vs deep d384/L14 | done (id 174) | **CLOSED — null**: means 5.5275 / 5.5733 / 5.5851, seed sd 0.09 and the paired differences flip sign, so no shape wins on nats; throughput does differ (8,729 / 9,891 / 8,337 tok/s) | MEASURED 2026-12-01 10:5x |
| **T6** | **isotime sizing** (P3.11): tokens vs batch at fixed wall clock | 40 min | — | how many tokens an hour really buys, feeds every price above |
| **T7** | **int8 tensor-core GEMM (P3.7)**: Triton or inline PTX `mma.sync` int8, validated against the dp4a kernels | ~2 days coding, then Kaggle | bit-exactness vs `trainer/csrc` reference, then ≥5x step speed | **the only lever that makes 5 epochs and 100M+ affordable** (T4 probe: 55.1 ms/step = 1.4% of 65 T-MAC/s peak; projected 5.7 ms) |
| **T8** | **2:4 sparsity on top of ternary** | 1 arm + kernel work | accuracy loss under the gate at mask 0.5, then MACs/4 in the same kernel | the speed claim's kill shot: sub-1 MAC/weight |
| **T9** | **anchor above 30M**: one 100M-param ternary run, Kaggle P100, ctx 512 | quota (≈30 GPU-h/week) | must land within 0.02 of the token-law prediction for its size; otherwise the law is rung-local and C4 needs the caveat | C4's only real evidence above the rung we can train locally |

**Order of execution**: T1 + T2 first (both cheap, they are the two charts the claims rest on), T6 while they run,
T3 next (highest expected gain), then T4/T5, then T7 because everything after it is cheaper, T9 when quota
refreshes, T8 last.

## 10.3 1B, stated honestly

We cannot train 1B params on 4 GB. What can be published is a bound, not a run:

- **bytes**: `0.198 B/param` (entropy ceiling, `bench/trit_pack.py`) ⇒ a 1B ternary model is **~198 MB** on disk,
  and the decoder reads it as-is (no dequantisation pass).
- **speed**: `t = MACs/R + t0` with `R` measured per kernel. At 24 G-MAC/s single core a 1B model is ~2 G-MAC per
  token ⇒ ~12 tok/s; on a T4 at 60% int8 peak ⇒ ~400 tok/s. Quote the kernel's measured `R`, never the marketing peak.
- **nats**: `nats = c + a D^-b` at our rung, with the caveat that three points do not identify the law. T9 is the
  only way to make the extrapolation a measurement.
- **what makes the claim credible**: T7 (the step can be 5-10x cheaper), T1 (the gap does not open), T2 (epochs
  keep paying). Without those three a 1B sentence is arithmetic, not evidence.

## 10.4 The release, when C2 and C3 are on the page

Ordered by leverage, not by effort:

1. **HF model repo** `halfstep-30m-ternary`: `model_ref_codes.npz` (6.83 MiB), tokenizer, and a one-file numpy
   loader that reproduces a held-out logit to 1e-6. Weight bytes ARE the story.
2. **Landing page = the WASM demo already live** (`https://gittanley.github.io/halfstep-demo/`, 101 tok/s in a tab,
   `web/hst.wasm` 249 KB). It is the only claim of its kind on the internet.
3. **Technical report**, 6 pages, built from laws that already pass `tools.check`: 1.29 exchange, 1.39 composition,
   1.40 predictor, bytes 0.198 B/param, 9.2 MAC/cycle, plus T1/T2 charts. Every number carries its command.
4. **One checkable sentence**, the whole release in a line:
   *29.6M ternary params, 6.83 MiB, 1.40 nats held-out, one 4 GB GTX 1650 in 12 h, 185 tok/s batch-1 / 2,197 tok/s
   batch-32 on that card, 101 tok/s inside a browser tab.*
5. Then HN / r-ML, with the repo public and `python -m tools.check` green on a fresh clone.

Non-negotiables before any of that: no claim without its gate output in the same file, no chart whose data is not
in `docs/MEASURED.md`, and `model_ref_codes.npz` is never overwritten without the user's word.

# Part 11 — The <=32 MB class, proven (added 2026-12-02)

The plan already holds a better ratio in this class than any published entry (1.4991 vs bsc 1.663), and the
claim is still unproven for two reasons that are both engineering, not measurement: the decoder is Python + torch,
and no run has ever reported peak RSS. Neither needs GPU time.

## 11.0 What the class number actually is

| what | bytes |
|---|---|
| ternary weights, packed | **1.50 MiB** |
| fp16 weights (2 B/param, 6,301,440) | 12.02 MiB |
| int8 weights | 6.01 MiB |
| KV cache fp32 (ctx 512, 6 layers x d 384) | 9.00 MiB |
| KV cache int8 | 2.25 MiB |
| native floor, ternary + int8 KV | **3.75 MiB** |
| native floor, ternary + fp32 KV | **10.50 MiB** |
| native floor, fp16 weights + int8 KV | 14.30 MiB |

The 1,112 MB we measured is the torch runtime, not the model. Precision is not the obstacle: even fp16 fits the
class with the KV cache included.

## 11.1 W1 — native decoder (2-3 weeks, the load-bearing win)

`wasm/hst.c` is 330 lines and forward-only (`hst_init`, `hst_step`, `hst_logits`), already 643 B/s under node.
The win is a native binary that owns three things: that forward, a range coder, and the packed-ternary loader.

- **Gate:** `GetProcessMemoryInfo` peak working set < 32 MiB; the 200 kB sample decodes byte-exactly; logits match
  the torch path to 1e-5; one core.
- **Measured headroom (2026-12-02, `bench/ternary_matvec.c`):** one core reaches 21.4 G-MAC/s on the ternary
  matvec, but a whole decode step is 759 B/s for this model because fp32 attention over 512 positions costs a
  third of the MACs at a quarter of the int8 rate. So W1's target is ~8x the Python decoder, and cheap
  attention (int8 keys or a shorter ctx in the decoder) is what decides whether 759 can be pushed further.
- **Report:** bits/byte, artifact bytes, peak RSS in KiB, B/s, in one table row.
- **Refusal:** if peak RSS lands above 32 MiB, publish the class as <=64 MiB and say so. Do not shave buffers to
  hit a round number.

## 11.2 W2 — the in-tab demo (days, shares W1's build)

`wasm/bundle_page.py` already builds a page and `hst.c` already runs at 643 B/s in a tab. Add the coder so the page
compresses *and decompresses* text locally.

- **Gate:** 10 kB round trip in the tab, no network call, no server, no extension.

## 11.3 W3 — the decodable `--exact` number (hours)

Unblocked: the missing ALiBi distance term in `trainer/model.py::cached_static`/`cached_chunk` (audit finding 30)
is fixed, so the one-step cached path now matches a full forward to 1e-5. One number, stated with its byte count.

- **Gate:** `decode_archive` reproduces its input; one-step bpc equals windowed bpc within 1e-3 on the same prefix.

**DONE 2026-12-02** — `logs/enwik8_exact100k.log`:

    exact: coded 100,000 bytes -> 19,161 archive bytes = 1.5329 bits/byte (6395s, one cached step per byte)
    round trip: decoded 100,000 bytes, match True

1.5329 bits/byte, bit-exact round trip, 15.6 B/s each way (the whole file is 1.4991, so the first 100 kB
pays 0.034 for the short context). Against the Hutter clock of 5,556 B/s this is 356x too slow, which is
what W1 is for.

**Re-measured the same day after the QAT cache fix** (`docs/MEASURED.md` 15:2x): 1,198 s instead of 6,395 s,
**83.5 B/s**, archive still 19,161 bytes / 1.5329 bits/byte, round trip True. The old number was mostly the
decoder recomputing every matrix's ternary grid per byte. The honest gap to W1 is therefore **8x**, not 356x,
and the whole-step ceiling on one core for this model is 759 B/s (MEASURED 15:3x correction).

## 11.4 W4 — speed card (DONE 2026-12-02, `docs/MEASURED.md` 07:4x)

Measured, one command per row:

| path | B/s | ms/byte |
|---|---|---|
| WASM via node, shipped 29.4M `web/model.bin` | 114 | 8.7 |
| WASM via node, 6.3M byte model | 380 | 2.6 |
| torch CPU cached 1 thread, 6.3M | 15.1 | 66.4 |
| torch CUDA cached, 6.3M | 37.0 | 27.0 |

The kernel is **25x** the torch CPU path on the same weights. Commands: `node wasm/bench.js --gen 200`,
`PYTHONPATH=. python -u _tmp/w4_speed.py`. `bench.js` now reads params from the HST2 header instead of a
hardcoded 29,639,680 (audit finding 31).

## 11.5 W5 — determinism row (DONE 2026-12-02)

`--rung tiny --steps 40 --until 20 --device cuda`, run twice: all 20 loss lines byte-identical, 9.0133 ->
6.2142 both times. Pinned by `tests/test_determinism.py` (4 pass). Row: *same seed, same box, bit-identical
loss.*

## 11.6 W6 — the class comparison table (DONE 2026-12-02, cited)

enwik8 basis, totals include the decompresser, competitor figures read off
https://www.mattmahoney.net/dc/text.html (updated Nov 29 2026):

| program | enwik8 total bpc | peak mem | compress speed |
|---|---|---|---|
| gzip 1.3.5 -9 | 2.9187 | 1.6 MB | 9.9 MB/s |
| bzip2 1.0.2 -9 | 2.3231 | 8 MB | 2.6 MB/s |
| bsc 3.25 -b1000 -e2 | 1.6689 | 5,000 MB | 43 MB/s |
| **this net, 100 MB whole file** | **1.6249** | 1.5 MiB weights / 1.1 GB RSS | 4.0 kB/s |
| mcm 0.83 -x11 | 1.4650 | 5,961 MB | 2.5 MB/s |
| zpaq 6.42 | 1.4288 | 14,000 MB | 149 kB/s |
| nncp v3.2 | 1.2435 | 7,600 MB | 4.1 kB/s |

We beat bsc's best configuration and are 3.6x faster than nncp; we lose to mcm/zpaq/nncp, which use 6-14 GB.
The ≤32 MB class sentence still needs W1: the artifact is 1.5 MiB, the decoding process is 1.1 GB.

## 11.7 Order and the non-negotiable

W1 and W2 are one build, so they go together. W3 unblocks every "round-trip verified" sentence in the release.
W4-W6 are writing that only needs the commands re-run.

Carry over from 10.4: no claim without its gate output in the same file, and no chart whose data is not in
`docs/MEASURED.md`.

# Part 12 -- Training 2.0: the playbook run (2026-12-02)

Ternary V1.5 is what exists: ternary weights, QAT, int kernels, rung `micro`/`small`, 8,192 vocab, one 4 GB
card. Training 2.0 is the campaign below. Its full text, every gate and every borrowed competitor number live
in `docs/PLAYBOOK.md`; this part is the order and the budget.

## 12.0 The decision this part records

We do not pretrain a 130M from scratch as the product. Borrowed evidence: the best 270M-class model in the
world (Gemma 3 270M, 6T tokens) scores TriviaQA **15.4** and HellaSwag 40.9, and SmolLM2-135M (2T tokens)
scores 42.1 / 43.9 / 68.4. Knowledge at this size is capacity-bound, so a 30B-token run cannot win it. What a
small model can win is behaviour: format, tool calls, exact copying, error recovery. The product therefore
comes from adapting a strong base; the 9-week Kaggle campaign is spent on the research question that nobody
has -- from-scratch ternary vs QAT-of-fp16 at matched params and tokens.

## 12.1 P12.1 -- eval truth (1-2 days, first, not negotiable)

Reproduce **HellaSwag 42.1 / ARC 43.9 / PIQA 68.4** on SmolLM2-135M and **40.9 / 29.0 (ARC-c) / 67.7** on
Gemma 3 270M with our own harness within 2 points. We have no third-party eval today, only bits/token, so
until this gate passes no comparison in this repo is comparable to a published number. Gate output goes in
`docs/MEASURED.md`.

## 12.2 P12.2 -- tokenizer 32k (2-3 days)

8,192 vocab spends layers spelling names, and our arithmetic result says capacity goes to the parse. Train
32k BPE, then measure tokens/word, bytes/token, single-token entity coverage on held-out prose, and the
embedding cost at 4.245 bits/param. Kills itself if entity coverage does not move.

**Done 2026-12-02** (`docs/MEASURED.md`, "P12.2: the 32k tokenizer buys"): 8,192 -> 32,000 on the same 60 MB
of enwik8 moves bytes/token 3.03 -> 4.06, tokens/word 2.406 -> 1.799, and single-token coverage of common
capitalised words 11.0% -> **68.0%**. Embedding grows 4.72M -> 18.43M params (+7.3 MB at 4.245 bits/param)
against 25% fewer tokens for the same text. Gate passed; 32k is the flagship vocabulary. `--vocab 32000`
exists in `trainer/train.py`, and `bench/tokcard.py` is the tool to re-measure on a different mix.

## 12.3 P12.3 -- document masking (3 arms, ~6 h)

`trainer/data.py::Shards.batch` draws shard and offset independently, so documents are packed across and
there is no boundary to mask. `EpochShardSource` fixed the epoch definition, not this. Gate: masked vs not at
`small`, 6,000 steps, epoch order, 3 seeds, promote only above the paired sd (0.16-0.20).

**Not started, and the reason is arithmetic, not laziness (2026-12-02).** The arms as written cannot return
anything but a null: on enwik8 at `small` the whole-context difference has to beat sd 0.16-0.20 nats, and a
masking effect at 6,000 steps is a <=0.05-nat effect. Do this item only when it comes with a metric that can
see it: (a) a long-document set where cross-document attention is provably harmful, (b) 30,000+ steps so the
final-phase delta is comparable to T2's curve, or (c) an inference-time test -- masking changes what the model
can use, which shows up in per-document perplexity on held-out documents, not in a 6k-step average.

## 12.4 P12.4 -- arch and HP ablations (8-15 arms per Kaggle week)

One change per arm, 6,000+ steps, three seeds. Order: GQA vs MHA at our scale, RoPE vs ALiBi at ctx 1024,
`qk_norm` on/off, WSD vs cosine, LR sweep. Adopt their priors where they are already decided (GQA over MHA,
tied embeddings), verify them where our sizes differ. No weight-decay sweep: the effect is below this
harness's resolution.

## 12.5 P12.5 -- the tool grammar on a borrowed base (2-3 days, the product thesis)

SFT SmolLM2-135M-Instruct on the eleven tokens with the harness owning `<vars>`, `<obs>`, `<err>`. Gate: real
GSM8K with the tool above 0.02 with no HellaSwag regression. This is the experiment that decides the whole
"small model that thinks" story, because the measured 0.000 came from prose understanding, which 2T tokens
buys and 30B does not. Keep `<lean4>` out.

## 12.6 P12.6 -- ternarise (QAT, ~9 h)

`apply_qat` plus 0.5-1B tokens of STE fine-tuning with general-text replay. Budget: <= 0.02 nats at 4.245
bits/param, from the measured +0.0096 (29.6M) and +0.0170 (5.3M). FIRST SUB-STEP, before any quota is spent:
ternarise-then-continue `_tmp/alibi30k.pt` for 2,000 steps at the measured 4L optimum lr 0.7e-3 (45 min, free,
local GPU). Quantising with zero fine-tuning measured 0.9467 -> 3.6820 nats, so the route lives or dies on
whether the weights adapt back. Gate: <= 1.03 nats keeps the borrowed-base route alive; > 1.15 kills it and
P12.5/P12.6 fall back to the from-scratch 13-30M arm.

## 12.7 P12.7 -- RoPE + grouped K/V in the kernel (1-2 days)

`wasm/hst.c` has neither (`kv_arena` is full-width, `wasm/export_model.py:112` refuses `pos_enc == "rope"`),
so an adapted LLaMA-family base cannot run in a tab until they exist. Gate: logits parity vs PyTorch, then
in-tab tok/s and bytes/s written to `docs/MEASURED.md`.

## 12.8 P12.8 -- the research arm: 130M ternary from birth (19 Kaggle weeks, corrected 2026-12-04)

30B tokens, 32k vocab, document masking, the P12.4 recipe, 3 seeds. Gate: beat OPT-125M, GPT-Neo-125M and
Pythia-160M with CIs, and report the matched-token delta against P12.6's QAT arm. Budget, corrected: the
measured 67,742 tok/s is the 29.6M rung, and tokens/s falls ~1/params, so 135M is ~14,850 tok/s on 2x T4
fp16 -> 30B is ~561 GPU-h = **~19 weeks of the 30 GPU-h/week quota**, not 9. At 20B tokens it is ~12.5 weeks
and still 15x under Pythia-160M's 300B, so a 20B from-scratch 135M finishes behind a 2023 model and cannot
carry a "beat them" claim; it is recorded as a refusal in 12.10, not as a smaller version of this arm.

## 12.9 P12.9 -- publish (1 week)

Every number with its command, every comparison with a CI, every metaphor deleted. The release sentence is
about the artifact (69 MB, ternary, in a tab, verified tool use), never about Mamba-class world knowledge.

## 12.10 Refusals recorded for this part

- No 2T-token plan: 2T at 130M is ~580 Kaggle weeks, and the base can be borrowed instead.
- No MoE, no linear attention, no 1B: different projects, not levers at 135M.
- No DPO/GRPO: no reward data, and their accounts are mostly reward hacking at this size.
- No free-form long chain-of-thought: capacity fiction at 135M; the measured split is 84/84 parse, 0/84
  arithmetic.
- No from-scratch 135M as an answer to anything (added 2026-12-04): 20B tokens free is 12.5 Kaggle weeks
  and 15x under Pythia-160M's 300B, 300B is 40 months and 2T is 24 years. The 135M product is a borrowed
  base plus QAT (P12.5/P12.6), never a pretrain.
- No claim without its gate output in the same file.

## 12.11 Order

P12.1 -> P12.2 -> P12.3/P12.4 in parallel with P12.5 -> P12.6 -> P12.7 -> ship the product -> P12.8 ->
P12.9. Stages P12.1-P12.3 cost days; P12.5-P12.7 cost about a week and produce the shippable artifact;
P12.8 is the only multi-month item and it is the research claim, not the product. The loader (12.12) sits
before P12.5 and the 2,000-step decide arm (12.6, first sub-step) sits before any quota spend.

## 12.12 -- the borrowed base: the loader, the deciding arm, and the corrected clock (added 2026-12-04)

**The deciding arm, before quota.** P12.6's first sub-step above. 45 min on the local card, free, and it is
the only number the whole borrowed-base route is missing. Everything about SmolLM2-as-product is arithmetic
that already checks out; this arm is the one measurement that could still kill it.

**The loader, P12.5's missing first day.** `trainer/model.py` already expresses Llama geometry -- rope at
`trainer/model.py:147`, GQA via `n_kv` at `:110`, SwiGLU at `:120`, RMSNorm at `:114`, tied embeddings -- so
what is missing is parameter names, not architecture. `bench/hfmodel.py` is NeoX-only and float64. Map
SmolLM2-135M into `ModelCfg(vocab=49152, ctx=2048, d=576, layers=30, heads=9, n_kv=3, ffn=1536,
swiglu=True, norm="rms", pos_enc="rope")`; the fused `qkv` needs a GQA-aware split because the base carries
9 query and 3 KV heads separately. 1-2 days, CPU-cheap. Gate: logits match HF at <= 1e-4 on 256 fixed tokens.

**The clock, corrected.** Measured 67,742 tok/s is fp16 on 2x T4 at the 29.6M rung (`docs/MEASURED.md:8598`);
tokens/s falls ~1/params, so 135M is ~14,850 tok/s. Free local fp32 is ~1,611 tok/s at 135M. Per week the
free path buys ~1.8B tokens (local 168 wall h ~975M, Kaggle 30 GPU-h ~800M). Kaggle is 9.2x faster per clock
hour but the quota is the clock: 30 GPU-h/week on two cards is 15 wall hours = 9% duty, so 9.2x speed x 0.09
duty ~= local's 168 h/week, and the two land within 1.6x of each other on calendar for 20B tokens (12.5 weeks
Kaggle vs ~20.6 weeks local). P12.6 at 1-2B tokens is 19-37 GPU-h = 0.6-1.25 Kaggle weeks, or ~110-220 GPU-h
and day-scale wall time if ever rented.

**Sizes that make it worth the quota.** 135M = 28.3M embedding (49152 x 576) + 106.7M body. Body ternary at
1.58 bits + gamma ~= 21 MB, embedding at 8 bits = 28.3 MB -> **~50 MB artifact against 260 MB fp16**, and
local training fits the 4 GB card at ~2.8 GB (540 MB fp32 weights + 540 MB grads + 1.08 GB AdamW + ~0.6 GB
activations, batch 8 x ctx 512).

**Registered, and the one command it is.** `f135-tok` in `tools/jobs.py` is this probe: one
`tools.kaggle_drive push --rung smol135 --steps 60 --gpus 2 --amp`, 10-15 min of session wall time, gate
`>= 18,000 tok/s and peak VRAM < 15,000 MiB`, and `get("smol135")` is the 97,615,872-parameter body
(97,981,056 in torch at an 8192 vocabulary). It is blocked only by the quota, which refreshes
2026-12-05T00:00Z. The push guard now says so itself: measured 2026-12-04, `kaggle kernels push` printed
"Kernel push error: Maximum weekly GPU quota of 30.00 hours reached" and exited **0**, so
`tools/kaggle_drive.py::_refuse_push_error` reads the text and raises with the refresh time instead of
letting the tool print a success line (`tests/test_kaggle_drive.py`).

**The blocked piece.** `wasm/export_model.py:117` refuses a rope checkpoint ("the wasm kernel has no rope path")
and `wasm/hst.c` has no grouped K/V, so the tab demo waits on P12.7 (~2-3 days). A position table cannot stand
in for RoPE -- RoPE is relative, a table is absolute -- so there is no shortcut here. Until P12.7 lands, the
ternary 135M runs in PyTorch on CPU and GPU, just not in a browser.

## 12.13 -- P12.7 in the kernel: the contract, written before the C (added 2026-12-04)

The size of the change, measured, so the next session starts decided instead of exploring: `native/` is 342
lines (`wasm/hst.c`) and rope + grouped K/V touch six places, none of them the math of a ternary matvec.

1. **Header v5.** `wasm/hst.c::hst_init` accepts 3, 4 or 5; v5 appends two ints after the v4 block:
   `rope` (0/1) and `n_kv` (0 = one per query head). Layout, counted from `hst_init`'s own offsets: magic
   + 11 ints for v3 (48 B total), + 12 for v4 (52 B), + 14 for v5 (60 B) -- `alibi` ends at 48 and `rms`
   at 52 in the v4 reader, which is where the 52 comes from. Nothing in `web/*.js` parses the header -- the pages `fetch` and call
   `hst_init` then read `hst_vocab`/`hst_ctx`/`hst_dim` -- so v5 is invisible to the tab. `wasm/bench.js:38`
   is the only other header reader and it is a test harness.
2. **Sections under GQA.** `TERNARY` in `wasm/export_model.py` is `("qkv", "proj", "w1", "w2")`; a GQA
   checkpoint stores `q` (`d x d`) and `kv` (`2*n_kv*hd x d`) instead of one `qkv`. Write five matrices in the
   order `q, kv, proj, w1, w2` when `n_kv != heads`, four otherwise, and have the kernel's init read the same
   count from `cfg.n_kv`. The per-row `gamma` and 2-bit codes are unchanged -- this is a packing decision,
   not a new quantiser.
3. **Arena.** `KV_FLOATS` is `2*8*512*512` (16.8 MB) and the check at `wasm/hst.c:122` is
   `2*n_layers*n_ctx*n_d > KV_FLOATS`. Under GQA the row width is `n_kv*hd`, so the check becomes
   `2*n_layers*n_ctx*n_kvd`, and the flags must be raised: 30 layers at ctx 512, d 576 is
   `2*30*512*576 = 17.7M` floats = **70.8 MB**, which overflows both the 16.8 MB arena and the current
   `--initial-memory=134217728` pair's comfortable room. `MAX_LAYERS 24` also has to become 32.
4. **Attention.** `attention()` indexes `k[t*n_d + head*hd + i]`; under GQA the row stride is `n_kvd` and the
   head is `kh = head * n_kv / n_heads` (9 query heads over 3 KV heads -> group of 3).
5. **RoPE.** Free-standing wasm has no libm (`wasm/hst.c:63-88` implements `fsqrt`/`fexp`/`ferf` by hand), so
   add `fsin`/`fcos` as a range-reduced polynomial (the existing `fexp` is the template) and precompute
   `inv_freq[j] = fexp(-(2j/hd) * 9.2103404f)` at init, `ln(10000) = 9.2103404`. Rotate only the current
   position: `q` after the projection and `k` before it is written into `kptr`, at `cur_pos`. Stored keys are
   already rotated, which is what makes a cache correct. Gate: `hd` must be even, else init returns nonzero.
6. **The parity harness.** `_tmp/midi_wasm_probe.mjs` + `_tmp/midi_parity.py` already do this for the MIDI
   artifact (max |diff| 2.007e-04 against torch). Repeat it on a **tiny random rope+GQA checkpoint**
   (`d=64, layers=2, heads=4, n_kv=2, ffn=128`, fixed seed, 208-token vocab) so a failure names one stage
   instead of a 97 MB model. Commit as `tests/test_wasm_rope_gqa.py` (skip without `node`/`zig`), gate
   **<= 1e-4** on the logits of eight fixed positions, and require the same argmax.

Refusal that stands until this lands: `wasm/export_model.py:117` raises "the wasm kernel has no rope path;
export a table or alibi artifact", and a position table cannot stand in for RoPE -- RoPE is relative, a table
is absolute. There is no shortcut here.
