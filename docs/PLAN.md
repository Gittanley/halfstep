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

- [x] **F1–F31** in `docs/FORMULAS.md` — expression, code location, tolerance, each covered by
  `tests/test_formulas.py` (16 tests). `bench/law_check.py` reports **"VERDICT PASS: 26 identities, 0 failed"**;
  `docs/LAWS.sexpr` is generated by `bench/expr_dump.py` and compared by gate `laws`.
- [x] **Elementary-function prices** (`docs/FUNCTIONS.md`, `bench/fn_price.py`): replacing `rsqrt` in 17 norm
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

- [x] **P1.1 Muon × boundary at the reference rung** — 25 min, DONE: anti-stack held (+0.1048 fixed bump,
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
