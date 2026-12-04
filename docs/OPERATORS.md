# OPERATORS -- the operator ledger and the end-to-end step

Rule (PLAN X.7): no number in this repo may come from a process nobody can write down. A formula is
accepted only when it is (a) written as an expression, (b) names the code that implements it, and (c) has a
test that reproduces that code on random inputs to a stated tolerance. Everything else is labelled a FIT.

Legend: `x` input, `W` a weight matrix, `gamma` a per-row scale, `d_h` head width, `t` a sequence position,
`eta` the learning rate, `s` a step index, `B` the boundary mask, `Q` the quantiser, `U` the optimiser map.
Tolerances are the maximum absolute difference the fidelity test holds (`tests/test_formulas.py`).

## Per-operator ledger, in execution order

| # | operator | exact expression | code | tolerance | note |
|---|---|---|---|---|---|
| F1 | tokeniser | `ids = BPE(text)` | `bench/data.py` (shards) | n/a | measured 0.24936 tok/byte on wt2, 0.2257 on TinyStories |
| F2 | embedding | `h_0[t] = E[ids[t]] + P[t]` | `trainer/model.py:_embed` | 0 (exact gather+add) | tied with the head; 8-bit emb codes + ternary blocks at ship |
| F3 | RMSNorm | `y = g * x * rsqrt(mean(x^2) + eps)` | `nn.RMSNorm` used at `trainer/model.py:TinyLM.lnf` and in `Block` | 1e-6 | `rsqrt` is elementary-function target 1 |
| F4 | qkv projection | `q,k,v = x W_q, x W_k, x W_v` | `trainer/model.py:Block._qkv` | 1e-6 | with `n_kv=2`: `W_k, W_v` are `d x (2 d_h)` |
| F5 | scores | `S = q k^T / sqrt(d_h)`, `S[i,j] = -inf` for `j > i` | `F.scaled_dot_product_attention(..., is_causal=True)` at `trainer/model.py:Block._fwd` | 1e-4 | `sqrt` is elementary-function target 2 |
| F6 | softmax | `A = exp(S - max_j S) / sum_j exp(S - max_j S)` | same call (fused kernel) | 1e-5 | row-stochastic: `A 1 = 1`, `A >= 0`; tested as invariants |
| F7 | attention out | `o = A v W_o` | `trainer/model.py:Block._finish` | 1e-5 | 4 heads, `d_h = d / heads` |
| F8 | residual 1 | `x_1 = x_0 + o` | `Block._finish` | 1e-7 | pre-LN: `x_1 = x_0 + o(norm(x_0))` |
| F9 | FFN | `ffn(x) = W_2 ( silu(x W_g) * (x W_u) )` | `trainer/model.py:Block._mlp` (gated path) | 1e-5 | non-gated GELU path: `W_2 gelu(x W_1)`; `silu(z) = z * sigmoid(z)` |
| F10 | residual 2 | `x_2 = x_1 + ffn(norm(x_1))` | `Block._finish` | 1e-7 | depth sharing repeats blocks; `depth >= layers` |
| F11 | final norm + head | `logits = (x_T / rms(x_T)) W_e^T` | `TinyLM.forward` | 1e-5 | tied: `W_e` is `E` |
| F12 | loss | `L = mean_t -log softmax(logits_t)[target_t]` | `F.cross_entropy` in `trainer/loop.py` | 1e-5 | the only scalar the optimiser sees |
| F13 | gamma | `gamma_i = mean_j \|W_ij\|` (row mean), floored at `TERNARY_SCALE_EPS` | `trainer/q158.py:quantize_ternary` | 2e-7 | a row already ternary keeps its own `max\|W_i\|` scale (exact re-export) |
| F14x | dead clamp | `clamp(x/s, -127, 127)` is provably a no-op | `trainer/qat.py:_ActQuantSTE` | exact | `|x| <= absmax` and `s = absmax/127` or the 1e-8 floor, so `|x/s| <= 127` in both cases; removing it saved 3.0 ms of a 91 ms forward |
| F14 | ternary code | `q = clamp(round(W / gamma), -1, 1)`, `Q(W) = gamma * q` | `trainer/q158.py:quantize_ternary`, `trainer/qat.py:ternary_ste` | codes equal; values 2e-7 | dead zone `\|r\| < 0.5 -> 0` in the STE variant. Exact cheap alternative: `(r >= 0.5) - (r <= -0.5)` (z3-proved equal, 19 vs 71 AVX2 instructions), and note `round` rounds half-to-even so the exporter maps the tie `r = +-0.5` to code 0 while the STE maps it to +-1 |
| F15 | boundary bump | `g = exp(-((\|W\|/gamma - 0.5) / s)^2)` | `trainer/qat.py:ternary_boundary`, `trainer/gctrl.py:bump_mass` | 1e-7 | `s = 0.05` shipped; `shape="tri"` variant `g = clamp(1 - u, 0, 1)` |
| F16 | boundary mask | `k = (1 + a(2g - 1)) / mean_j(1 + a(2g - 1))` | `trainer/qat.py:ternary_boundary` | exact | row-mean of `k` is 1 by construction: the arm is not a learning-rate cut. The `dampen` term adds `lambda * (W - Q)/gamma` to `k` before it is saved |
| F17 | STE backward | `dL/dW = dL/dQ * k`, forward value exactly `Q(W)` | `trainer/qat.py:_BoundarySTE` (backward `g * k`), `_TernarySTE`, `_GridSTE`, `_AbsmaxSTE`, `_ActQuantSTE` | 0 (forward), 1e-6 (grad) | forward identical to F14 at every `a`, `s`; the estimator is an autograd Function, not `Q.detach() + (W - W.detach())`, because that idiom costs two full-tensor passes per matrix per step (measured 13.4 ms of a 218 ms `small` step, 1.065x, values bit-identical) |
| F18 | amplification | `G(a,p) = (1+a) / (1 + a(2p - 1))` | `trainer/gctrl.py:g_of` | 1e-12 | `p` is the mean bump mass over all wrapped tensors, rows strided `w[::4]` |
| F19 | controller | `a = a_max * (G_t - 1) / (G_t + 2p - 1)`, clipped to `[0, a_max]` and to `min(a(G_t), a(G_max))` | `trainer/gctrl.py:GCtrl.amplitude`, `solve_a` | 1e-12 | inverts F18; `G_t = 13`, `G_max = 18`, `a_max = 0.98` |
| F20 | controller ceiling | `G_max(p) = (1+a_max)/(1 - a_max + 2 a_max p)`; unreachable when `G_t > G_max(p)` | `solve_a` returning None; MATH 1.25 | 1e-12 | at `p = 0.0675` the ceiling is 13; a pinned 13-controller becomes a 9-controller at `p = 0.1012` |
| F21 | mass split | `G = 1 + a(2p - 1)`; far-field multiplier `D = (1-a)G/(1+a)`; identity `p G + (1-p) D = 1` | `bench/gain_curve.py:out_gain`, `gain` | 1e-9 | row-mean gradient scale is exactly 1 |
| F22 | gain ratio | `G / D = (1+a) / (1-a)` | consequence of F21 | 1e-9 | at `a = 1` the far field is dead (`D = 0`): the cliff |
| F23 | lnG law (FIT) | `val(G) = 5.371104 - 0.0664872 lnG + 0.00896981 (lnG)^2` | `bench/gain_curve.py:law` | 0.015 | fitted on 10 bnd_hi points, `G <= 21`, LOO MAE 0.0084 |
| F24 | lever decay (FIT) | `-delta(s) = c s^-alpha` | `bench/gain_curve.py:lever_decay` | 0.03 | 3000-step window only; the exponent is a window artifact (MATH 1.22) |
| F25 | lever horizon (FIT) | `gap(s) = p + q ln s`, zero at `s0 = exp(-p/q)` | `bench/gain_curve.py:lever_horizon` | 0.03 | 60k measurement gave `gap = -0.2331 + 0.0119 ln s`, i.e. no zero before 3.1e8 steps |
| F26 | LR schedule | warmup: `eta_s = eta (s+1)/warmup`; then `eta_s = eta (f + (1-f)(1 + cos(pi u))/2)`, `u = (s - warmup)/(total - warmup)` | `trainer/loop.py:lr_at` | 1e-12 | `f = min_lr_frac = 0.1` |
| F27 | AdamW | `m = b1 m + (1-b1) g`; `v = b2 v + (1-b2) g^2`; `mh = m/(1-b1^s)`, `vh = v/(1-b2^s)`; `W -= eta (mh/(sqrt(vh) + eps) + wd W)` | `torch.optim.AdamW` in `trainer/loop.py` | 1e-6 | `sqrt` is elementary-function target 3 |
| F28 | Newton-Schulz (Muon) | `X = M / (\|M\|_F + 1e-7)`; repeat: `A = X X^T`, `X <- aX + (bA + cA^2) X`; `a,b,c = 3.4445, -4.7750, 2.0315` | `trainer/loop.py:newton_schulz5`, `bench/ns_poly.py:band` | 1e-6 | 4 iterations ship (5th buys -0.0004 nats); batched per shape in `bench/ns_batch.py` |
| F29 | sampler | `u ~ U(0,1)^n`, take the first token whose cumulative mass exceeds `u` | `data` shard order fixed by checkpoint PCG64 | n/a | corpus `p` enters physics only through the train distribution |
| F32 | learning curve | `L(s) = A + B s^-c`; `c = 0.194` (IQR 0.185..0.197) on runs >= 2,000 steps; steps to a target `s* = (B / (L* - A))^(1/c)` | `bench/curve_law.py:fit_power`, `steps_to_target`, `paired_ratio` | 1.26x on `s*`; 1.04x on a two-arm step ratio; 0.023 of the fall when extrapolating to 4x the fitted window | Predictive check, not a fit quality: beats `A + B ln s` (0.163) and the last-value baseline (0.119) on long curves. c collapses toward 0.03 below ~2,000 steps (MATH 1.37) |
| F31 | ternary boundary kernel | `g = exp(-((\|w\|/gamma - 0.5)/s)^2)`; `k = (1 + a(2g-1))/mean_row(k)`; `mean_row(k) = 1` by construction, so the lever is a pure reshaping and never a learning-rate change | `trainer/qat.py::ternary_boundary` | 1e-6 on the unit mean, exact on the bounds `1-a <= k*mean <= 1+a` | Pinned by `tests/test_formulas.py`; the dead zone it is centred on is MSE-optimal at exactly 0.5 (MATH 1.36) |
| F34 | ALiBi position bias | `bias[h,i,j] = -s_h (i-j)` for `j <= i`, `-inf` above; `s_h = 2^(-8(h+1)/H)`; total file effect: no `pos.weight`, so `-ctx*d - 4*ctx` bytes | `trainer/model.py::_alibi`, `wasm/hst.c` (`alibi_slope`) | 0 on slope, bias and mask (`python -m bench.checker`) | The largest measured lever (-0.2819 nats, 21σ at 3,000 steps) and it is NOT an init prior: step-1 val ties the table |
| F30 | eval | `val = mean over 512 batches of L`, batch 8, seq `min(512, ctx)` | `bench/score.py:score` | n/a | se ~ 0.005 at the shipped protocol |

## The end-to-end step, two trees

```
nats:  L_s = E_{x ~ D_val}[ CE( Q(W_s) ; x ) ]
       W_{s+1} = W_s - eta_s * U( B( grad_W CE( Q(W_s); x_s ) ) )
       Q   = F13 -> F14              (per-row gamma, ternary codes)
       B   = F15 -> F16 -> F17       (bump, row-normalised mask, straight-through)
       U   = F27 (AdamW) | F28 (Muon) + F26 (eta_s)
```

Substituting the ledger gives one expression with no unnamed object left:

```
W_{s+1} = W_s - eta_s * U( ker(W_s) .* grad_W CE( gamma*clamp(round(W_s/gamma)), x_s ) )
ker(W)  = (1 + a(2 exp(-((|W|/gamma - 0.5)/s)^2) - 1)) / mean_row( the same )
a       = clip( a_max (G_t - 1)/(G_t + 2p - 1), 0, min(a_max, solve_a(p, G_max)) )
p       = mean_tensors mean_rows exp(-((|W|/gamma - 0.5)/s)^2)
```

```
cost:  T_s = sum_ops ( launches_op * t_launch + macs_op / rate_op + bytes_op / bw_op )
```

Measured constants in `T_s`: NS batching takes Muon from 0.45 to 1.72 TFLOP/s (91% of cuBLAS fp32);
the fused-step kernel measured 1.37x; the art of the cost tree is that every `rate_op` was fitted from
one timing and then predicted the other rungs (`bench/step_cost.py`).

## What the fidelity test pins, and what it does not

Pinned by `tests/test_formulas.py`: F3, F5+F6+F7 (attention against a hand-written softmax), F9, F12, F13,
F14, F15, F16, F17, F18, F19, F20, F21, F22, F23, F26, F27, F28.

Not pinned, and therefore marked FIT or N/A above: F1 (the tokeniser is a measured object, not an
expression we own), F2/F4/F10/F11 (exact tensor plumbing; a test would only re-assert PyTorch), F24/F25
(two fitted laws whose domain is one measurement each), F29, F30 (protocols, not formulas).
| F32 | boundary peak multiplier, from row statistics only | `peak = max_row (1 + a(2 g_max - 1)) / (1 - a + 2 a m_row)`, `m_row = mean_i exp(-((|w_i|/gamma - t)/s)^2)` | `bench/quant_physics.py::peak_closed` | exact to 4e-07 on every wrapped row of both checkpoints (median 28.18 / 14.46) |
| F33 | training VRAM | `16*params + acts(B,T,L,d) + 4*wrapped*[boundary] + 460 MiB` | `bench/vram_law.py` | total within 3% of both recorded peaks (2066/2127, 2162/2229); boundary term -5.9% |

Known falsification already recorded: F25's horizon extrapolation failed at 60k steps (MATH 1.22), so its
`p` and `q` describe the measured window and only that. F23's vertex at `G = 40.7` is outside the fitted
range and must not be quoted as a prediction.
