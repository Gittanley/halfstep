# Reference sheets: what they claim, and where this repo stands

Four reference sheets handed over as screenshots (`formulas.png`, `formulas 2.png`, `formulas 3.png`,
`formulas 4.png`) transcribed row by row, each with the honest status in THIS codebase. Status words:

- **HAVE** -- implemented, and pinned by a test or a recorded measurement (path given).
- **PARTIAL** -- the mechanism exists but differs in one detail that is named.
- **REFUSED** -- measured or priced here, and it does not pay; the number or the mechanism is why.
- **TODO** -- still a candidate lever with a price attached.

Numbers quoted are from `docs/MEASURED.md` (seed sd **0.0107** nats is the floor every gate uses) and
`docs/MATH.md` (row numbers).

---

## Sheet 1 -- init, residual scaling, muP, backprop identities, schedules, roofline

| # | Claim | Formula | Status |
|---|---|---|---|
| 1.1 | Standard init | `sigma_init = 1/sqrt(d_in)` | **REFUSED as a defect, now TODO as an arm.** Every rung used a fixed `std=0.02` = 0.32x/0.39x/0.45x of it. `ModelCfg.init_std` + `--init-std` landed; arms queued (`0.0442` = `1/sqrt(512)`, `0.0625` = `1/sqrt(256)`) against base 5.5442. MATH 1.41 |
| 1.2 | Residual output projection init | `sigma_proj = 1/sqrt(2 L d_in)` | **PARTIAL**: the fixed 0.02 under-scales `w_o`/`w_2` by `sqrt(2L)` = 4.0 at L=8. Same arm as 1.1 covers it (RMSNorm makes the branch scale a warmup-length question, not a blowup) |
| 1.3 | DeepNet residual gain | `x_{l+1} = alpha x_l + f(x_l)`, `alpha = (2L)^(1/4)` | **REFUSED with mechanism**: repairs post-LN without warmup; this model is pre-norm RMSNorm with linear warmup, where the gain cancels into the norm |
| 2.1 | muP, embedding | init x1, lr x1 (AdamW) | **HAVE** (embeddings ride AdamW in `trainer/loop.py::make_optimizer`) |
| 2.2 | muP, hidden linear | init `1/sqrt(m)`, AdamW lr `1/m`, Muon lr `sqrt(d_base/d)` | **HAVE for lr, exactly** -- the hand-tuned ladder is `3e-3/m` to 0% (micro 3.0e-3 / small 2.0e-3 / reference 1.5e-3); init half was missing, see 1.1. Muon lr is a single 0.02 across rungs: **TODO**, one arm per rung |
| 2.3 | muP, untied head | init `1/m`, lr `1/m` | **N/A**: the head is tied to the embedding (`ModelCfg.tied`) |
| 3.1 | Linear backward | `dL/dX = dL/dY W^T`, `dL/dW = X^T dL/dY` | **HAVE**, and the 3x MAC count is law 1.31 (`3 params tokens` per step) |
| 3.2 | Softmax + CE gradient | `dL/dz_i = p_i - 1[i=y]` | **HAVE** (`trainer/model.py::loss`, chunked variants) |
| 3.3 | RMSNorm gradient | `dL/dx = (1/rms)(delta - (y/n) sum delta_j y_j)` | **HAVE**, pinned by `tests/test_formulas.py` |
| 3.4 | Ternary STE with the scale path | `dL/dW_i = gamma dL/dQ_i + sign(W_i)/n sum_j dL/dQ_j q_j` | **PARTIAL, refused on magnitude**: `trainer/qat.py::ternary_ste` keeps only the first term. The dropped term is `5%` of the coefficient on active codes and `0` in the dead zone (`gamma ~ 0.01`, `n = 2048`) -- 2x below the 0.0107-nat floor. MATH 1.41 |
| 4.1 | WSD schedule | plateau then a `10-20%` cooldown tail | **TODO (continuation test only)**: our cosine already *is* the cooldown, and its gain (-0.1202) is the measured `anneal_gain` (row 1.40b). WSD's difference is extendability, which is a continuation experiment, not a fixed-horizon loss |
| 4.2 | Effective weight decay | `||W|| ~ sqrt(eta / lambda_wd)` | **HAVE as a reading**: RMSNorm + `gamma` makes layers scale-invariant, so `lambda_wd` sets the rotational speed, not the output scale |
| 4.3 | Critical batch size | `B_crit = eta / G^2`, `eta(B) ~ eta_0 sqrt(B_0/B)` | **REFUSED**: VRAM binds first -- the reference step peaks 2.2 GB of 4 GB at batch 8 x 512, so batch is not a free knob on this card |
| 5.1 | Arithmetic intensity | `AI = FLOPs/Bytes ~ 2B`; ridge 97 ops/byte | **HAVE** (`bench/step_cost.py`, law 1.31b/c). Our decode is launch-bound, not bandwidth-bound, which is stronger than the sheet's claim: MATH 1.31c |
| 5.2 | RoPE | `theta_i = base^(-2i/d_h)` rotation | **HAVE** -- `ModelCfg.pos` / learned position table, and `model_ref_codes.npz` ships it; long native context is P3.9 |

## Sheet 2 -- scaling/quantisation noise, distillation, occupancy, training health

| # | Claim | Formula | Status |
|---|---|---|---|
| 1.1 | Chinchilla parametric law | `L(N,D) = E + A/N^alpha + B/D^beta` | **HAVE** -- our `nats(D) = c + a D^-b` is this with `b = 0.1514` (reference rung, 16-point LOO 0.1202); the `N` half is unmeasured at 4 GB. MATH 1.40 |
| 1.2 | Bit-adjusted params (precision scaling) | `N_eff(P) = N (1 - e^(r P))` | **REFUSED as a lever**: our damage ladder is FLAT in bit depth above 4 bits (`bench/damage_ladder.py`: late rise `<= 0.0036` nats, below the floor), which contradicts a smooth `N_eff` curve in the same way MATH 1.24 does |
| 1.3 | Optimal vocabulary share | `N_vocab ~ N^0.72` | **REFUSED by measurement**: vocab 4096 is 0.16 BPB worse here; 8192 ships |
| 2.1 | Quantisation noise power | `MSE = E[(W - Q(W))^2]` | **HAVE** (`bench/quant_damage.py`, `bench/byte_price.py`, `bench/quant_axes.py`) |
| 2.2 | Hessian-weighted layer sensitivity | `dL ~ 1/2 dw^T H dw` | **HAVE as a bound only** (`bench/hess_bound.py`): the diagonal Fisher price is valid for UNIFORM widths; any ranking of rows/masks is 1.7-6x off and below the floor -- S6 closed |
| 2.3 | Kurtosis outlier detector | `kappa(X) = E|X - mu|^3 / sigma^3` | **TODO (diagnostic, CPU)**: no outlier measure is recorded for the shipped artifact's activations; would price a per-channel int8 activation scale |
| 3.1 | KD with temperature | `L_KD = T^2 sum p_T log(p_T / p)` | **REFUSED here**: self-distillation measured +0.0355 nats (Part 7). A real teacher (SmolLM3-3B) is out of scope for a 29.6M ternary model trained from scratch |
| 3.2 | Logit/hidden alignment | `L_feat = ||h_teacher - h_student||^2` | same as 3.1 |
| 4.1 | Occupancy | `W_active = min(32, floor(65536/(R_thread*32)), ...)` | **TODO (kernel side, P3.7)**: relevant only once the fused/pipelined int8 kernel exists |
| 4.2 | Online softmax | `m_new = max(m_old, x_i)`, `d_new = d_old e^(m_old - m_new) + e^(x_i - m_new)` | **HAVE** via `F.scaled_dot_product_attention` (switching to it measured +11.9% worse here, so the kernel is chosen by measurement, not by the formula) |
| 4.3 | Fusion break-even | `T_fused = t_launch + Bytes/BW` vs `T_unfused = K t_launch + K Bytes/BW` | **HAVE and measured**: this is law 1.31c. Generation here is 98.6% dispatch: 0.075 ms of arithmetic against 5.40 ms of ~80 launches at 67 us on WDDM |
| 5.1 | Gradient SNR | `SNR_g = E||delta||^2 / Var(g)` | **TODO (cheap)**: `bench/gns.py` exists and is unrun; it is the noise-scale companion of the seed floor |
| 5.2 | Update-to-weight ratio | `r_w = ||dW||_F / ||W||_F ~ 1e-3` | **TODO (cheap diagnostic)**: not logged by any arm; would give a health number per run at zero GPU cost once the logger records it |

## Sheet 3 -- VRAM, decode math, numeric limits, LoRA/WHT

| # | Claim | Formula | Status |
|---|---|---|---|
| 1.1 | Weight/gradient/optimizer bytes | `2N`, `2N`/`4N`, `8N` | **HAVE** (`bench/vram_law.py`). For 29.64M: 59.3 MB weights fp16, 118.6 MB fp32 grads, 237.1 MB AdamW states |
| 1.2 | Activation bytes | `B T d (10 + 24/s_h + 5 n_h T/d)` | **PARTIAL**: we measure peak VRAM directly (`peak VRAM 2127 MiB` at the reference step) instead of pricing activations analytically, which is the honest direction when the peak is measured |
| 1.3 | 8-bit optimizer state floor | `2N` bytes, no loss delta | **TODO (refused for this card, live for Kaggle)**: 237.1 MB -> 59.3 MB is a real 4x, but VRAM is not the binding constraint here (2.2 of 4 GB); it becomes one at P3.10 |
| 2.1 | Perplexity | `PPL = e^L = 2^(L_bits)` | **HAVE** (hero 1.4888 nats = 4.43 PPL) |
| 2.2 | Bits per byte | `BPB = L/ln2 * tokens/bytes` | **HAVE** (`bench/artifact_bpb.py`) |
| 2.3 | Nucleus/temperature sampling | `pi_i = e^(z_i/T) / sum` | **HAVE** (`bench/decode_speed.py` samples; top-k margins reported) |
| 2.4 | Speculative decoding | `alpha = E[min(1, p_draft/p_final)]`, `speedup = (1 - alpha^(k+1))/((1-alpha)(1 + k c))` | **TODO (the one live inference lever)**: 4-8 tokens verified in one 14.57 ms batch-8 graph pass against 5.40 ms per token at batch 1. Pays only with a draft whose `c << 1` -- a prompt-lookup/n-gram draft, not a second model |
| 3.1 | FP16 range | max 65,504, `eps = 9.77e-4` | **HAVE** (loss scaling in `trainer/loop.py`; RMSNorm `x^2` overflow is why `--amp` is opt-in) |
| 3.2 | BF16 range | same range as fp32, `eps = 7.81e-3`, emulated on Turing | **REFUSED on hardware**: cc 7.5 has no bf16 path; fp16 only, as the sheet says |
| 3.3 | INT8 `dp4a` accumulator bound | int32 holds while `K <= 2^31/127 ~ 133,144` | **HAVE**: our largest `K` is 2048, 65x inside the bound (`trainer/inttorch.py`) |
| 4.1 | LoRA on frozen ternary | `W_eff = Q(W_0) + (alpha/r) B A` | **TODO (not planned)**: a fine-tune path for a model we train from scratch; noted so it is not re-derived later |
| 4.2 | Walsh-Hadamard | `H_2k = (1/sqrt 2)[[H,H],[H,-H]]`, `H^T H = I` | **HAVE** (`trainer/rotate.py:26` `h / n**0.5` = the exact orthogonal form). The sheet's `1/sqrt 3` is the ternary-balanced variant, not a defect here |

## Sheet 4 -- ternary quantiser variants, ternary training stability

| # | Claim | Formula | Status |
|---|---|---|---|
| 1.1 | BitNet absmean + absmax | `gamma_W = mean|W|`, `Q_W = gamma RoundClip(W/gamma)`, `gamma_X = max|X|` | **HAVE and shipped**: this is exactly `trainer/qat.py::ternary_ste` + `gamma_X` activation scale (MATH 0.25 / 1.36) |
| 1.2 | Asymmetric shifted ternary | `omega_ij = alpha_i t_ij + beta_i`, per-row centre `beta_i` | **REFUSED by measurement**: `bench/quant_axes.py` on `ck.pt-090000.pt` -- per-row mean offset takes mean relMSE 0.33941 -> 0.33794 (-0.0015 nats at 0.6 nats/relMSE), below the 0.0107 floor. Row means are already ~0 |
| 1.3 | Role-aligned scaling (Ro1eQ) | `gamma_out` per output unit for Q,K,V,W_g,W_u; `gamma_in` per input unit for W_o,W_2 | **REFUSED by measurement, same run**: per-input scale over ALL blocks 0.33770 (-0.0017 nats), per-input + offset 0.33220 (-0.0043 nats, the best arm) -- 2.5x below the floor. The sign is consistent (W1 and proj gain most) but unresolvable at one seed |
| 1.4 | Softened ternarisation (CAT-Q) | `W~ = alpha soft_ternary((W - beta)/alpha, tau(t))` | **REFUSED as calibration tooling**: it converts an fp16 checkpoint in 512 samples; this project trains ternary from init, so there is no calibrated conversion step to soften. It is the discrete ancestor of our `--dampen` term, which measured +0.0020/+0.0270 (null/worse) |
| 2.1 | SubLN | `y = W_out RMSNorm(attn/ffn(x))` | **TODO (cheap arm)**: claims help at 135M+; at 29.6M the reference step is already stable (no spikes logged), so the expected gain is small -- one 9-min arm if the lane is ever idle |
| 2.2 | BitDistill hybrid loss | `L = L_CE + lambda_KD T^2 KL + lambda_cos sum(1 - cos(h_T, h_S))` | same as sheet 2.3.1: needs a teacher, refused here |
| 2.3 | Multiplication-free inner product | `y_i = gamma_i (sum_{w=+1} x_j - sum_{w=-1} x_j)` | **TODO (perf, CPU)**: the artifact's CPU prefill is 2,434 tok/s with a dequantising GEMM; an add/sub/skip kernel skips the dequant entirely. This is the same item as P3.7 on the CPU side |

---

## What this audit changed

- Landed: `ModelCfg.init_std` / `--init-std` (row 1.1), the one real mirror-symmetry defect muP names, with
  arms queued at `1/sqrt(d)`.
- Confirmed with numbers, not opinion: the STE scale path (5% magnitude), the asymmetric offset and
  role-aligned scaling (0.0015-0.0043 nats on the real checkpoint), DeepNet gain, critical batch, vocab 4096,
  bf16, He-ssian masks, KD without a teacher.
- Live candidates left, cheapest first: update-to-weight ratio + gradient SNR as diagnostics (`bench/gns.py`
  is unrun), speculative decoding with a prompt-lookup draft, the add/sub CPU kernel, SubLN, and muP's Muon
  lr `sqrt(d_base/d)` across rungs.
