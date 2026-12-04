# MATH.md -- every formula this project produced, sorted by what it is worth

Two tiers, as asked for.

- **Tier 0 -- useful.** It changed a decision, ships in code, or is the reason a route was
  dropped. If you only read one tier, read this one.
- **Tier 1 -- trivia and insight.** Exact or fitted, but nothing in the stack moved because of it.
  Kept because each one constrains what can be asked next: most of them are the arithmetic
  behind a route that is now closed, and several of them are the seed of a better question.

Every row carries its protocol. A number without its protocol is not a result, and this file is
where that rule is cheapest to keep.

---

## Tier 0 -- useful
| 0.19 | boundary amplitude | the ternary boundary lever's peak gradient multiplier is `(1+a)/(1+a(2p-1))`, `p` = fraction of the row inside the bump, so `a -> 1` is a `1/p` localised lr spike (~23x at s=0.05) and not a shape change; verified against torch to 25% |

| # | formula | status | file | what it decided |
|---|---|---|---|---|
| 0.1 | `W_rj = gamma_r * c_rj`, `c` in {-1,0,+1}, `gamma_r = mean_j abs(w_rj)` | exact, ships | `trainer/quant.py::quantize_ternary` | the artifact is 2 bits per block weight; ternary beats 4 levels (5.0040 vs 5.3476) and 8 levels (5.3659) at equal bytes |
| 0.2 | `u = (m + c*g) / sqrt(v + (g/b)^2)` | exact, ships as `rule_grad` | `trainer/steopt.py` | the optimizer. PySR R2 0.9990, replay 1.0000 |
| 0.3 | same rule, reparameterised: `x = g/sqrt(v)`, `a = m/sqrt(v)` gives `u = (a + c*x)/sqrt(1 + (x/b)^2)`; **v cancels** | identity | `bench/rule_math.py`, `tests/test_rule_math.py` | v is not a state variable of the rule, so no sqrt(v) factor belongs in an approximation of it |
| 0.4 | rule landmarks: `r(0)=1`, `r(inf)=c*b=0.4702`, peak `r=1.1050` at `x=1.976`, crossover `x* = 2*a*c*b^2 / (a^2 - (c*b)^2) = 5.0723` | exact | `bench/rule_math.py` | only 1.3% of coordinates sit above the crossover: the rule is Adam plus a bounded gradient term, and the 0.47 cap is a consequence, not a design |
| 0.5 | int32 accumulator bounds: `127*128*K <= 2^31` gives `ACC_SAFE_K = 16384`; `127*127*T <= 2^31` gives `ACC_DW_SAFE_T = 133144` | exact, ships as guards | `trainer/quant.py` | the shapes that may run in int8 without an overflow check |
| 0.6 | KV cache bytes per token `2 * L * hd * n_kv * bits * T` | exact per element | `bench/math_b.py::m7_kv` | 2,048 / 4,096 / 8,192 / 16,384 B per token at n_kv 1/2/4/8; the allocator grows 1.56x more because saved-tensor buffers ride along, so KV is never the VRAM bottleneck at these sizes |
| 0.7 | Adam8 state `1 B (fp8 m) + 1 B (uint8 sqrt v) + 8 B / group` = 2.125 B/param against 8 B | exact | `trainer/opt8.py` | Adam8 is the out-of-memory rescue for 150M+ models, not the default: +26% step, -164 MiB |
| 0.8 | `bpb = nats * tokens_per_byte / ln 2`; TinyStories 0.3428 BPB per nat | exact | `bench/score.py`, `bench/artifact_bpb.py` | every byte number in the repo, and the reason a nat is not a deliverable |
| 0.9 | parameter identity: `tied emb 2*V*d/2` + `pos T*d` + `L*(4*d^2 + 2*d*ffn + 4d)` + `2d` = 4,194,304 + 262,144 + 8*3,147,776 + 1,024 = 29,639,680 | exact | `docs/MEASURED.md` | the shipped file is a 29.6M-parameter model, not a 30M one, and depth sharing is unrecoverable from shapes (hence `meta_cfg`) |
| 0.10 | Hadamard invariance: `(W H^T)(H x) = W x` for orthogonal H, with per-channel gains folded into the feeding weight | exact to 1.4e-09 fresh, 1.3e-08 after 20 Adam steps | `trainer/rotate.py` | a free reparameterisation, and nothing else: the per-row absmax passes it would delete cost 0.00 ms, so it ships nothing |
| 0.11 | ternary packing: 2 bits = 0.25 B/param theoretical; zlib measures 0.2004 B/param because 65.8% of codes are nonzero; entropy bound 0.1981; 3:4 bound 0.1562 | measured | `bench/pack_price.py` | packing is closed: the best lossless idea saves about 0.7% of block bytes |
| 0.6b | **Training VRAM is four terms.** `VRAM = 16*params + acts(B,T,L,d) + 4*wrapped_params*[boundary] + 460 MiB`. State is 4 fp32 copies (weights, grads, two Adam moments; 3 with Muon), activations are measured by `saved_tensors_hooks` and are 54% of the total at 8x512, the boundary kernel costs exactly one extra fp32 copy of the ternary weights (predicted 96.0 MiB, recorded 102.0, -5.9%), and the residual is the WDDM context + allocator. Totals: 2066 predicted / 2127 recorded without the lever, 2162 / 2229 with it. The dp4a path keeps no fp32 activations and measures 157 MiB lower. | `bench/vram_law.py` (`--check`) | `fixed` 460 MiB is FITTED from the same two arms, so it prices a new batch shape, not a new driver; `--act-ckpt` and chunked CE change the activations term and are not folded in |
| 0.12 | chunked cross-entropy is an identity (`CHUNK=1024` over the vocab axis) | exact, `tests/test_chunked_ce.py` | `trainer/loss.py` | -21% VRAM for +18.6% step on the int path; a capacity lever, off by default |
| 0.13 | `dL(c) = -lr * g.u(c) + (lr^2/2) * u(c)' H u(c)`, quadratic in the step scale c, so `c* = -B/(2A)` | exact | `bench/curvature.py` | the measured vertex sits at c<0, so a one-step objective is the wrong instrument for choosing a step size |
| 0.14 | gradient noise scale `B_noise = tr(Sigma)/norm(mu)^2`: 2.3 early, 34.7-44.5 late at micro; 2.55 early, 12.6 late at reference | measured | `bench/gns.py` | the fixed-token batch optimum is 8, which is just above the early knee; b32 is +0.188 nats worse at equal tokens |
| 0.16 | identifiability of a decision: the protocol se is `sigma/sqrt(tokens)`, so `tokens = (z*sigma/delta)^2`; paired `sigma` = 0.1720 nats/token against 1.9443 unpaired | exact, measured | `bench/paired_power.py` | a document is worth 1/19.4 of a token (effective factor 19.4 unpaired, 1.10 paired), so the paired read is 47x finer than the per-file error bar: 0.001 nats needs 130,521 tokens paired, while a single file's score carries se 0.0053 at 2.1M tokens. Every ship decision here moved 0.0065-0.0248 nats, i.e. 6-20x the resolution |
| 0.15 | enumeration coverage: over 4,171 distilled GSM8K rows, a formula of at most 2 nodes over the question's own numbers plus `{0..6,10,12,60,100}` reaches the gold value in **91.7%** of rows, at a median of **4,064** distinct candidate values per row (400-row uncapped probe: median 4,064, max 14,482); a wrong answer (one operand +1) is also reachable in **76.4%** | measured, `logs/enum_math.json` | `bench/enum_math.py` | candidate enumeration does not shrink the problem. The set is thousands wide and a wrong value is inside it three times out of four, so the ranker is the whole problem. Value coverage also overstates structural coverage by 2x: only 44.3% of the golds are themselves 2 nodes or fewer |
| 0.17 | A decoder-side statistic resolves only effects above its headroom over sqrt(n) | exact, measured | `bench/diversity.py` | at 400 tokens distinct-5 sits at 0.978 of a maximum of 1.0 and distinct-3 at 0.920, so the whole dynamic range is 1-2%; the paired se is 0.0032 at 64 samples, so a 0.6% change in variety is the smallest resolvable one, and a 4-bit embedding worth +0.0120 nats of score moves variety by less than 0.1% - invisible in either direction. A metric at 92-98% of its ceiling reports the ceiling, not the model |
| 0.18 | A post-hoc repair cannot move a stored weight by less than that weight's own quantisation grid, so it helps only while the correction it needs is larger than the grid | exact, arithmetic | `bench/refit_codes.py` | the correction that helped is the rank-2 delta patch, `mean|dW| = 0.001793`; one ternary code move changes a weight by the row scale `gamma`, `mean gamma = 0.041964` over the 32 block matrices, so the smallest possible move is 23.4x the correction (per matrix 14.7x-37.7x). Measured consequence: flipping codes with a backtracking line search lowered the batch loss 4.1567 -> 3.5704 in 30 steps and raised the valid loss 1.4703 -> 3.6715. Zero-byte repair therefore ends at the stored scales; any correction finer than `gamma` must be stored as bytes |
| 0.19 | Value-space search substitutes for a parse only while its candidate set is small: reachability grows about two thousand-fold per operation while coverage gains about 0.2 | measured | `bench/enum_real.py` | 48 real GSM8K questions, numbers taken from the question text: depth 1 reaches 0.146 of golds with 21 values, depth 2 reaches 0.562 with 910, depth 3 reaches 0.771 with 2,016,922. The median gold expression is 7 nodes and only 0.112 of golds are <= 3 nodes, so the depth at which search stops being affordable is the depth where it would start to matter |
| 0.20 | The memory a training step costs is three counted terms: 12.1 B per parameter, 65.0 B per activation element B*S*d*L, 15.9 B per logit B*S*V, plus a 20 MiB allocator floor | measured | `bench/vram_law.py` | ten plain arms up to 70,414,848 params (peaks 461-3,103 MiB): in-sample max residual 7.7 MiB, leave-one-out max 18.3 MiB (0.6%). Predicting the T13.7 endpoint (147,372,032 params, d 1024, 11 layers, context 512): batch 2 = 2,567 MiB, batch 4 = 3,409 MiB, batch 8 = 5,094 MiB against 3,600 usable, so the endpoint trains only at global batch 4 without checkpointing |
| 0.21 | A training step's time is two counted terms. fp32 torch: 0.483 ms per G-MAC of body matmul (2 forward + 4 backward) + 10.02 ms per thousand non-matmul tokens + 14.8 ms. The integer recipe has its own line: 0.233 ms per G-MAC (0.485 of the fp32 slope) + 1.26 + 92.7 ms, and that 92.7 ms intercept IS the quantiser launches (37% of a reference step) | measured | `bench/speed_law.py` | nine fp32 arms 5.3M-70.4M params leave-one-out max 31.8 ms on steps of 39-803 ms; five int arms in-sample max 10.0 ms. The 147M endpoint costs 14.5 days for 3.0B tokens on fp32 torch and 8.4 days on the integer recipe at batch 4. A real run adds 1.73x over the measured step: determinism 22%, `rule_grad` 10%, loop 5% |
| 0.22 | Training tokens buy nats on `nats(D) = 0.6134 + 2.4417 * D^-0.1514` (D in millions), leave-one-out 0.018 nats above 82M tokens; one more doubling is worth -0.128 at 100M, -0.115 at 200M, -0.103 at 400M, -0.090 at 1B. The LR anneal is NOT on this curve: it is worth 0.120 nats at 368M, about the whole lever stack. Three points do not identify the law (b -> 0, asymptote and scale cancel, LOO 0.17) | measured | `bench/tokens_law.py` | series 20.5M-205M on the reference rung, batch 8, no levers, 512-batch protocol; in-sample max 0.0166. Rule: a saturation law needs 5 points spanning 4x |
| 0.23 | Quantiser error in closed form: `MRE(L) = (k/(2L))*P_in*sqrt(pi/2) + E[(|x|-k*sigma+s/2);|x|>k*sigma]/E|w|` with `s = 2*k*sigma/L` and `k = min(4, 1+0.4*log2 L)`. The in-range term is exactly 1/L; clipping fills the small-L end (39% of the total at 2 levels, 0.02% at 255). Predicts the measured ladder 0.604/0.444/0.393/0.207/0.112/0.034/0.010 within 14%, within 1.5% where clipping is negligible | derived + measured | `bench/mre_law.py` | kills the fitted `94/sqrt(L)-8.8` (12.9% rel) as the wrong family |
| 0.24 | The grid width that minimises relative error is `k*(L)` ~ 1.35/1.55/1.65/1.95/2.20/2.70/3.10 at L = 2/3/4/8/16/64/255, saturating near 3.3 sigma. The deployed `min(4, 1+0.4log2 L)` is optimal to a grid step up to 8 levels and 18.6% too wide at 255 | derived + measured | `bench/mre_law.py::k_star` | priced at +0.0002 nats (25x below the ship gate): recorded, not pursued |
| 0.25 | A ternary code stream's entropy needs ONE measured number, the zero fraction: `H(p) = -p*log2 p - (1-p)*log2((1-p)/2)` bits per weight. It generalises the symmetric case `H(1/3) = log2 3 = 1.5850` and gives 1.5847 at the measured p = 0.342, i.e. 0.1981 B/param. H is flat in p (1.5813 at p=0.30, 1.5000 at p=0.50), so sparsity is not a size lever and no ternary table can be packed below ~0.198 B/param | derived | `bench/pack_price.py::code_entropy` | against the shipped 2-bit code at 0.25 B/param raw the whole possible gain is 1.26x, and deflate already reaches 0.2004, so every packing scheme is worth under 1% of the file |
| 0.26 | A permutation test with P perms cannot report a p below 1/(P+1), and a power estimate over S seeds is quantised to 1/S. A control suite is informative only once P >= 1/alpha - 1 (19 at alpha 0.05), and its cost is P x shapes x S x one fit | counted | `bench/tool_controls.py::estimate` | an 8.5 s fit measured 5,580 s for one tool at the minimum resolution, so RuleFit is excluded on price instead of run at a resolution that cannot resolve p |
| 0.27 | The ternary boundary is one hump in one scalar, `G = (1+a)/(1+a(2p-1))` over bump coordinate fraction p and amplitude a: three 700-step tables land on one curve in G with an optimum at G 11-16 and a cliff above ~21. Near the optimum one scalar orders the arms to 0.0165 (2x the seed gap); at fixed G far from it the spread reaches 0.05. The mass-preserving split is `p*G + (1-p)*D = 1` with far-field gain `D = (1-a)/(1+a(2p-1))`, so `G/D = (1+a)/(1-a)` and `a -> 1` freezes the `1-p` coords instead of amplifying them: D is 0.975 at a=0.25, 0.409 at a=0.95 and 0.000 at a=1.0, which is the measured cliff | measured + exact | `bench/qat_guard.py::boundary_gain`, `bench/gain_curve.py::{out_gain,law}`, `tests/test_gain_curve.py` | an ordering, not a law: quote the ordering, and never extrapolate the corner (a=1.0 costs +0.204). `python -m bench.gain_curve --law logs/knob_sweep_{a_curve,cliff,gain}.json` fits every point with G<=21 to `val = 5.3711 - 0.06649 lnG + 0.008970 lnG^2` (LOO 0.0084, the repeatability floor, against 0.0102 for the (a,s) plane) and prints D |

| 0.28 | Muon's chain costs counted MACs and nothing else: per iteration `2 r^2 c + r^3` per weight (rows <= cols), so five iterations are 7.2% of a training step at the micro rung, 13.9% at small and 20.6% at reference (`6 * params * batch * seq`) | counted | `bench/muon_cost.py` | the predicted 20.6% matches the +23% step time measured for Muon v1, so fusion and batching save launches and no MACs; a four-step refit is 16.5% |
| 0.29 | The boundary threshold mass grows linearly in step count: `p(s=0.05) = 0.05946 + 3.863e-7 t` over 0-85k steps (rms 0.0032, max 0.0070), better than sqrt (0.0049/0.0115), log (0.0089/0.0206) and power (0.0087/0.0211) | measured | `bench/p_drift.py` | it walks `G` down 7% over 90k at a=0.5 and 31% at a=0.9315, which is why an aggressive amplitude leaves its optimum band by itself and `a=0.95` diverges on TinyStories reference |
| 0.30 | **Byte prices: the artifact's bytes are nearly free and only the embedding is for sale.** Shipped layout = blocks ternary-packed (2 bits/weight, `trainer/export.py::_layer_state`) + embedding and position table int8 + fp32 row scales: per-array zlib gives **8.90 MiB against the 7.45 MiB file** (raw 9.08), and the 25M block weights are already at the format's floor, so blocks cannot be sold. Selling the embedding costs, at the measured price `nats ~ 0.6 * relMSE` (MATH-level row under `bench/quant_damage.py`): 8->6 bits **0.86 MiB for +0.0013 nats (0.001 nats/MiB)**, 8->4 **2.14 MiB for +0.0246 (0.012 nats/MiB)**, 8->3 **2.64 MiB for +0.1267 (0.048 nats/MiB)**; recorded file-format deltas are +0.0120/+0.0759 at 4/3 bits, so the price model is 2x high there and 7x LOW at 2 bits (rel MSE 0.70, past the 0.11 knee). Rule: a MiB of artifact is worth about 0.01 nats, so bytes are the cheapest of the four levers and a 0.02-nat accuracy gain is worth its bytes. | `bench/byte_price.py` (`coded_bytes`, `price`); `python -m bench.byte_price` | the byte count is per-group zlib, not the joint `np.savez_compressed` writers, so it lands 20% high; block weights are assumed ternary (the shipped format) and the estimate is a layout price, not a file size |
Why 0.15 is tier 0 despite shipping nothing: it is the cheapest falsifier of the last open math
route (T22.11), and it falsifies the naive version of it in 2 minutes of CPU.

---

## Tier 1 -- trivia, and the seeds of better questions

| # | formula | status | why it is here |
|---|---|---|---|
| 1.1 | `gamma* = sum abs(w) over nonzeros / n_nonzero` | exact, MSE-optimal | +3.7 nats on val against the deployed `mean abs(w)`. The trained gamma is part of the function, not a compression artefact; the honest objective is `dL = 0.5 * sum H_ii dw^2`, and that objective does not have a closed form here |
| 1.2 | diagonal Fisher bound `dL ~ 0.5 * sum H_ii dw_i^2` | predicted/measured ratio drifts 9.8 to 0.33 across embedding masks | it ranks arms correctly 4/4 and prices them not at all. Rule extracted: the diagonal decides order, a Hessian-vector product decides size, neither decides sign on a coherent group |
| 1.3 | first-order readout form `dL = sum_j (p_j - f_j)(h . dE_j)` | predicts -0.000000 against a measured +0.0009 | a trained model sits at a minimum, so first-order terms vanish; and the embedding is tied, so a row is also an input read by all 8 blocks and no closed form exists |
| 1.4 | second-order readout form `dL = 0.5 * sum_j w_j dE_j' C dE_j` | predicts 5.99e-11 against a measured 9.0e-04 | the head is near one-hot (`w_j = E[p(1-p)]` mean 3.09e-08), so the quadratic term vanishes too |
| 1.5 | "damage = err^2 * mass^2" | flat 0.167-0.179 while damage spans 142x | error magnitude cannot explain damage: weight-level relative L2 is uniform 0.387-0.423 across Pythia tensors whose damage spans 2x to 245x. Coherence of the perturbation can explain it, magnitude cannot |
| 1.6 | per-layer gain product, and LayerNorm compounding | predicted 1.6e6 against a measured 0.559; naive compounding 16.32 against 0.6517 (ratio 1.078) | LayerNorm makes each block scale-invariant, so one scalar is absorbed to 1.24e-05 and per-layer gains do not multiply. Any depth-wise error model that multiplies is wrong |
| 1.7 | depth law `V_l(s) = mean (2g-1)^2` over 34 matrices | spans 1.03x at s=0.25 (0.659-0.704) | a depth-dependent ternary threshold cannot exist: the signal is 3%, the grid step is larger |
| 1.8 | scale-transfer law for the optimizer | does not exist | the closed form contains no N, d or T, and v cancels, so "the optimizer's scaling law" is a category error for a scale-free rule. Only measured gain per rung is available (3 points, all same sign) |
| 1.9 | identifiability criterion for fitted constants | RIES matches a 3-node form for every 4-digit constant at 1e-3, and for **12/12 random targets** at that tolerance; **0/12** at 1e-6 and at 1e-9 | a constant must be known to more digits than the search tolerance, else a match is noise. Corollary: `c = 0.1119` is a plateau (0.06-0.25 within 0.019 nats) and least squares on an Adam dump gives -0.00003 |
| 1.10 | two surviving approximations: `MRE ~ 94/sqrt(L) - 8.8` (12.9% relative rmse) and `EM ~ 0.98 - 0.115*log S` (15.5%) | exhaustive enumeration to 7 nodes, shuffled-target control 0.45-0.46 | every form above 3 nodes fits better and is algebraically meaningless: 7 points with a 2-parameter budget is a resolution floor, not a discovered law |
| 1.11 | flip law `flip = 0.3555 * near^0.826 * (1 - tau)^0.671` | in-sample MAE 0.02095, leave-one-run-out 0.02411, permuted control correlation 0.006 | sublinear in band mass and front-loaded in time, which is why a late-run threshold change buys little |
| 1.12 | chooser law `lapse = 1.2005*t + 70.62*sl - 1.7079` | per-fold refit LOO 0.0133 against OLS 0.0169 and a tail-naive 0.7399 | 105 runs, 17 settings: a two-term law beats a constant by 50x, and a third term buys nothing |
| 1.13 | structure-diversity law `EM(S)` at fixed n = 4,171 | 0.989 / 0.766 / 0.595 / 0.301 / 0.319 / 0.042 / 0.039 for S = 1 / 8 / 32 / 128 / 512 / 3302 / 4171, three seeds | transfer tracks how often a structure repeats, not row count. One inversion at 128 -> 512 (+0.017 on every seed), and the real corpus at S=3302 predicts 0.042 while it measures 0.015: the law is a trend, not a predictor |
| 1.14 | trust-ratio statistic `E[abs(g)] / rms(g) = sqrt(2/pi)` for a Gaussian | identity, untested as a substitute for a fitted constant | the route that would turn `c` from a fitted plateau into a measured dimensionless number. Built, not run: `m8_step` shows the gain is directional, so a magnitude statistic alone cannot carry it |
| 1.15 | MAC != FLOP: `hfma2` does 2 MACs = 4 FLOPs | accounting rule | the 18.63 T-ops/s figure was a mixed-unit sum; integer rates are T-MAC/s and nothing else. One table, one convention |
| 1.16 | corpus transfer floor without a model | nearest-neighbour, self excluded: 0.005 structure, 0.713 valid, 0.015 EM top-1; 0.044 top-5 oracle; 0.012 majority; 3,302 distinct expressions in 4,171 rows | a corpus can be priced before any GPU time is spent, and it says a 13M model measuring 0.02 is already at the floor of this data |

---

| 1.17 | The bnd_hi boundary family is rank-one in `G` to the repeatability floor: 10 points (three 700-step micro/wt2 tables) fit `val = 5.3711 - 0.06649 lnG + 0.008970 lnG^2` at LOO MAE 0.0084, beating the `(a,s)` plane (0.0102) and the `(a,s,a*s)` plane (0.0098); the fitted vertex sits at G=40.7, so the rise at G=21 (a=0.98) and the +0.204 collapse at G=26.3 (a=1.0) are one `D -> 0` failure, not a quadratic hump; the measured curve is flat to 0.010 over 11 < G < 21, so the "optimum at G 11-16" in row 0.27 is a basin inside the repeatability floor, not a peak. Limits: the LHS box `bnd_s` has a different baseline and the plane wins there (`tests/test_gain_curve.py`), so the law is conditional on corpus+rung+schedule | measured | `python -m bench.gain_curve --law ...`; kept as an ordering plus the D mechanism, not as an extrapolator |
| 1.18 | A corpus sets the boundary lever only through the weight density at the threshold: for `w ~ N(0, sigma^2)` the bump mass is closed-form, `p = sqrt(pi/A) exp(B^2/4A - C)(1 + erf(B/2sqrt A)) / (sqrt(2pi) sigma)` with `A = 1/(2 sigma^2) + 1/s^2`, `B = 2t/s^2`, `C = t^2/s^2`, matching quadrature to 1e-7, and for `s << sigma` it collapses to `p ~ sqrt(pi) s f(t)` -- `s` scales linearly, the corpus only moves `f`, the density of `|w|/gamma` at the threshold. Real weights are peakier than Gaussian: measured `p(0.05) = 0.038` against 0.055 for a half-normal with the same mean `|w|`, which is why the same `(a, s)` scores differently on different corpora | derived + measured | `bench/gain_curve.py::p_closed_form`, `tests/test_gain_curve.py`; `bump_fraction` on `data/ste_dump.npz` | linear-in-s is the small-s limit only (1% error at s=0.005, 5% at s=0.1); do not quote it for wide bumps |
| 1.19 | The safety boundary of an amplitude is a bump mass, not a corpus: `G(a, p) = (1+a)/(1-a+2ap)` inverted gives `p*(a) = ((1+a)/G_cliff - (1-a))/(2a)`, i.e. `a` is safe iff at least `p*(a)` of a row's weights sit inside the bump. `p*(0.95) = 0.0226`, `p*(0.98) = 0.0379`, `p*(1.0) = 0.0476`; the wt2 dump measures `p = 0.0380` at `s = 0.05`, so `a = 0.98` sits exactly ON the cliff (G = 20.96, val 5.2566, the worst non-collapsing arm of the family) and `a = 1.0` is over it (G = 26.33, +0.204). The same arithmetic explains corpus dependence without a new law: a corpus that halves the bump mass turns a safe `a` into a collapsing one. The crossing is also clocked: a pinned `a` on a falling `p` crosses at `t = ln(p0/p*(a))/rate` (`bench/gain_curve.py::steps_to_cliff`), and the measured trained state -- `p` 0.0907 -> 0.0063 inside 100 steps, `rate` 0.0267/step -- puts `a = 0.98` over the cliff at step **33** while `a = 0.9315` lasts 74. UNMEASURED: `p` on TinyStories weights, so the `a = 0.95` divergence there is consistent with `p < 0.0226` but not proven | derived + measured | `bench/gain_curve.py::p_crit`, `tests/test_gain_curve.py` | the cliff value 21 is measured, not derived; `p` was measured on one corpus and one rung only |
| 1.20 | The boundary lever can be held: a controller that reads the live bump mass and solves `a` for `G = 13` beats a fixed `a = 0.9315` by 0.0196 +- 0.0053 nats (micro/wt2, 700 steps, 3 seeds paired, t 3.7), because `p` moves with steps (`p = 0.05946 + 3.863e-7 t` on a from-init run, and a trained state under a fresh schedule drops it 14x -- 0.0907 -> 0.0063 -- inside 100 steps) and takes `G` from 10.85 to 7.51 under a fixed amplitude. The forward pass is untouched, so this is a search-direction gain only | measured | `logs/gctrl.json`, `trainer/gctrl.py`, `bench/rule_screen.py --g-ctrl 13` | one rung, one corpus, one target G; the 0.02 is the price of the drift, not of any particular target |
| 1.21 | Muon's orthogonalisation is a scalar polynomial map per singular value, `f(s) = a s + b s^3 + c s^5`, so its quality is a function of the coefficient TRIPLE and the STEP COUNT together (stock five-step band 0.318 saturates at four steps; a four-step refit reaches 0.121). Measurable with no GPU. A refit of the SAME quintic family to five steps gives band 0.0295 (10.8x better than stock at the same 15 matmuls), and past five steps it keeps falling (6 steps 0.00625, 7 steps 0.00043, warm-started; a cold refit diverges, so high step counts must be warm-started from the previous solution). A degree-7 family (one extra matmul per step) measured the same band (0.4458 vs 0.4481 at three steps, 0.1207 vs 0.1206 at four), so the quintic is the right family and more terms are dead. |

| 1.25 | The holding controller has a feasibility ceiling: `G(a, p) = (1+a)/(1-a+2ap)` is increasing in `a`, so with the amplitude cap `a <= a_max` the best reachable amplification is `G_max(p) = (1+a_max)/(1-a_max+2 a_max p)`, and at `a_max = 0.98` the targets `G = 16 / 13 / 11` become unreachable once the bump mass exceeds `p = 0.0529 / 0.0675 / 0.0816`. The reference p-drift (`p = 0.0595 + 3.86e-7 t`) crosses 0.0675 at 20.7k steps and 0.0816 at 57k, so a controller pinned to 13 silently becomes an 11-pinned one by 60k and a 9-pinned one by 90k (`G_max(0.1012) = 9.07`). The lever therefore has a *horizon in p*, not just in steps: holding `G` in the measured 11-16 band past ~57k steps requires raising `a_max`, widening the bump with `s`, or re-deriving the band at the larger `p`. | `trainer/gctrl.py::g_of`, `solve_a`, `amplitude` (which already clips at `a_max`, so nothing diverges -- it degrades silently); p-series `docs/MEASURED.md` p-drift table | the p-drift series is measured on the reference checkpoints of one run; a run whose mass drifts slower keeps its ceiling longer |
| 1.26 | The boundary cliff is indexed by the bump mass `p`, not by the corpus: the same amplitude `a = 0.95` is the *best* arm on wt2 (5.2495 at 700 micro steps), collapses the small rung of TinyStories (10.30 against 2.12 for `a = 0.5`), and is safe at the reference rung of the *same* TinyStories data (2.3169 against adam 2.3227, `logs/a_ref2.json`). `p` moves with model width and step count, so no amplitude is a corpus constant; `a = 0.5` is the only value measured safe at every rung so far, and the controller (1.20) is the transferable form because it measures `p` instead of assuming it. | 1.19 gives the bound `p*(a)`; `docs/MEASURED.md` 2026-11-27 03:00 has the three-rung table | the reference-rung result is 1 seed (sd unmeasured at that cost, 1451 s/arm), so "safe" here means "no collapse", not "worth 0.006 nats" |
| 1.27 | Composition keep-fraction is set by how hard the boundary lever is pushed, not by the pair: (grad x boundary) keeps 93% of its sum of parts at `a = 0.5` (PAPER 3.5) and 79% at `a = 0.93`/controller `G = 13` (`logs/stack_grad_gctrl.json`: -0.2117 measured against -0.2692 summed). Both levers move the gradient at the ternary threshold, so the second one saturates; the same 78-79% at the reference rung with `a = 0.05` says that rung's drop in composition was saturation, not capacity. | `docs/MEASURED.md` 2026-11-27 03:57; keep-fraction = measured / sum of parts, both from the same protocol | keep-fraction is measured at two amplitudes on two rungs, so the shape (falls with amplitude) is better supported than any interpolating law |
| 1.28 | The `lnG` law of 1.17 is a LOCAL fit, not a law over the reachable range: it was fitted on points spanning `G = 9.2-12.0` (bump width 0.05, micro, 700 steps) and it undertakes the measured gain above that range by 3x (predicted -0.006 for `G = 10 -> 13`, measured -0.018; and `G = 16` at the amplitude cap is 0.0095 better than `G = 13`). Val is monotone in `G` at roughly -0.01 per 3 units up to the cap, so the useful instruction is "raise the amplitude until the cap or the cliff", not "sit in the basin". | `docs/MEASURED.md` 2026-11-27 05:23, three fresh runs, one control | the top of the range is confounded with `a -> 1`, where the same push is known to collapse at longer horizons, so the monotone reading is a 700-step statement |
| 1.35 | **The boundary lever is worth `-c (G-1)` nats, and a pinned amplitude bleeds it as the bump mass drifts.** p (bump mass) is 0.0520 at init on both micro and small and 0.0905 on a 90k-step checkpoint, so the band is populated from step 1 and `G_max(p)` at a fixed `a` falls with p: at a = 0.9315, G = 11.68 at p = 0.052 and 8.15 at p = 0.0905. Fitting the recorded 60k gap (`logs/lever_horizon60k.json`) against that G gives c = 0.0155 early and 0.0138 late (11% apart), and an independent micro arm gives 0.0186, so `c = 0.015 +/- 25%`. Consequences: (a) the gap decays for a reason that is arithmetic, not mysterious -- `a` is pinned while p moves; (b) GCtrl, which re-solves `a`, is the only form that holds the gain, and its advantage grows with run length; (c) a lever's value can be priced from `p` alone without a training run. | `trainer/gctrl.py::g_of`/`solve_a`/`live_mass`, `logs/lever_horizon60k.json`, MEASURED 14:15 | p is read at init and at 90k only, so the G(t) column is interpolated, not measured; the drift test is queued as id 15 (`logs/gctrl_decay.json`), and c carries 25% spread because it mixes corpora and step counts  p is not a slow drift: with a dense trace (MEASURED 18:3x, `logs/sched/train-id37-*`) the decay has two regimes -- 0.0258/step for the first 50 steps, 0.0065/step after -- so the lever lives in the first few dozen steps of any run and `steps_to_cliff` is a short-horizon statement. |
| 1.35b | **the boundary lever's price follows the weights, not the clock, and the invariant that survives the weight change is `G`, not `a`**: same rung, same rule, same 700 steps: a pinned `a = 0.9315` is worth -0.1328 from init and -0.0762 from `ck.pt-090000.pt` (ratio 0.574), so `c` in 1.35 is `c(S)`. But with the controller holding `G = 16` the same trained state gives **-0.1241** (69 % of the init price, ids 27/28/31/32), because `p` falls 0.0907 -> 0.0038 inside 100 steps and a pinned `a` stops meaning a pinned amplification: at that `p`, `a = 0.98` means `G = 10.0` and `a = 0.9315` means `G = 8.1`, both under-amplified. Rule: re-solve the amplitude; a fixed `a` is the thing that loses the lever | `docs/MEASURED.md` 2026-11-28 16:45 and 17:10 (ids 26/27/28/30/31/32) | ± 0.01 nats; the trained-state price is one seed per arm |
| 1.37 | **The loss curve is a power law inside its regime, and it prices a lever in steps without running it.** `L(s) = A + B s^-c` fitted to the recorded curves: on runs of >= 2,000 steps the exponent is `c = 0.194` (IQR 0.185..0.197, 25 of 45 curves pass R2 > 0.9), while on 400-2,000 step curves only 173 of 321 curves are described by the shape at all and the fit collapses toward c = 0.03 -- the plateau/warmup region, so c is a property of the regime, not a universal constant. Predictive checks: fitting the first 25% of a curve and predicting its last point errs by **0.023 of the curve's own fall** on long runs, against 0.163 for `A + B ln s` and 0.119 for repeating the last block mean (2.6x/5x better); steps to a target are predicted to 1.26x, and the **ratio** of two arms' step counts to **1.04x** on the 60k lever pair, which is the number a recipe needs because a common shape bias cancels in the ratio. | `bench/curve_law.py` (`bins`, `fit_power`, `extrapolate`, `steps_to_target`, `paired_ratio`); `python -m bench.curve_law`; `tests/test_curve_law.py` | the 1.04x ratio rests on 1-5 two-arm logs, so it is an error estimate, not a bound; a curve inside LR warmup (first ~150 steps) is outside the law, and a bins() centre bug (0-based midpoints put the first bin at s=0.5) moved c from 0.13 to 0.19 before the synthetic test caught it  Regime check (MEASURED 14:56, `bench/curve_breaks.py`): PELT finds 1-2 breakpoints in every curve, but it also finds them in a synthetic pure power law, and splitting at them makes the forecast 10-20x worse (0.229-0.477 of the fall vs 0.023), so the breaks are segmentation artefacts and one regime is the right model inside the measured horizon.  Estimator check (MEASURED 15:14, corrected 15:32): the law can also be read as an ODE and identified with pysindy, but that fails at the recorded wiggle (a known synthetic c=0.19 is recovered as 5.68 against 0.10 nats of along-curve wiggle, `bench/noise_floor.py`) while the level fit recovers it as 0.194. Use the level fit. The `b`/gate floor is separate and much smaller: the seed-to-seed spread of a final val is 0.0107 (139 groups), so a 2-seed paired delta of 0.03+ is real, while one curve point resolves only ~0.10. |
| 1.36 | **The ternary dead zone has one optimum and it is 0.5.** For the exporter's cells {0, +-gamma} with gamma = mean|w| per row, the quantisation loss differs with t at rate `dL/dt = (2t-1) f(t)`, so any row distribution with mass at 0.5 minimises it at exactly t = 0.5. Verified on synthetic uniform and heavy-tailed rows and on every wrapped row of the micro model at init (L = 0.4128) and of `ck.pt-090000.pt` (L = 0.5866); in both models and both synthetics the grid minimum sits at 0.50. So t is not a tunable lever for this format, and an MSE argument for a wider dead zone implicitly re-fits the cell value, which the exporter does not. | `bench/quant_physics.py::mse`, `trainer/qat.py::ternary_ste` | holds only for a FIXED cell value; a quantiser that sets the cell to mean(r | r >= t) moves the optimum up and that case is not measured |
| 1.36b | **The boundary multiplier is a sharp amplifier, and its size is set by the row with the least bump mass.** The kernel normalises each row to mean 1, so `peak = max_row (1 + a(2 g_max,row - 1)) / (1 - a + 2 a m_row)` with `m_row` the row's bump mass. At `a = 0.98` the denominator is `0.02 + 1.96 m`, so `m = 0.02` gives a **50x** step for the weights sitting on the threshold, not the `1 +- a` the formula suggests. Exact to 4e-07 on every wrapped row: micro at init median **28.18** (max 41.24), `ck.pt-090000.pt` median **14.46** (max 24.79). Because the denominator carries `1 - a`, the peak is unbounded as `a -> 1` -- that is the measured cliff (`a = 1.0` with `s <= 0.1` loses 0.09-0.11 nats at equal wall clock), and it is why the lever's price follows the weight distribution: a trained row has more mass at the threshold, so the same amplitude amplifies less. | `bench/quant_physics.py::peak_closed`, `tests/test_formulas.py::test_peak_multiplier_is_set_by_the_least_bumped_row` | the identity is exact; the CLAIM that the lever's gain tracks `peak - 1` is a two-state correlation (init 27.2 vs 90k 13.5 = 2.02x, lever 0.1803 vs 0.1241 = 1.45x), not a fitted law |
| 1.34 | **Muon and the ternary-boundary lever anti-stack: they are alternatives, not addends.** Paired by seed at the micro rung: plain Muon 5.3417; with the fixed bump (`a = 0.9315`, `s = 0.05`) **5.3776 (+0.0360, se 0.0017)**; with GCtrl(16) **5.3686 (+0.0269, se 0.0014)** at 700 steps, and at 2,000 steps plain 4.9680/4.9566, bumped **5.0778/5.0656 (+0.1094)**, GCtrl **5.0607/5.0509 (+0.0935)** (`logs/muon_slope.json`) -- the anti-stack TRIPLES with the horizon. The same levers under the STE rule are -0.1471 and -0.1803. Mechanism, MEASURED 14:12: the bump is a rotation plus a 2.29x amplification of the STE gradient (cos(g_plain, g_bump) = 0.435), and NS keeps almost none of that rotation -- cos of the two Muon steps is 0.151. The lever's per-weight selectivity is what the semi-orthogonal projection removes, so a longer spectral run has more of it to remove, which is why the penalty grows with steps. Composition rule for the recipe: `Muon XOR (boundary + GCtrl)`. | `logs/muon_bnd.json` (id 6), `logs/muon_slope.json` (id 10), `logs/adam_bnd_ctrl.json` (id 7); deltas reproduced by hand from the JSON | one rung, per-matrix NS. Mechanism measured on one batch at micro scale (`bench/muon_shape.py`), not across a run; the forward loss is identical at init (9.0439 both), which suggested a delayed onset -- FALSIFIED at 14:58: the paired 60k curve is already -0.17 at step 150 and peaks near -0.22 at step 500, then decays as -0.2331 + 0.0119 ln s |
| 1.33 | **A per-tensor (or per-row) boundary controller is a no-op while the amplitude cap binds, and the mass estimator does not need a guard.** On the shipped checkpoint (`ck.pt-090000.pt`, 32 wrapped tensors): the strided estimate `p` (`w[::4]`, what `live_mass` reads) is +0.00020 off the full read, the global `a = 0.9800` gives per-tensor `G` from 7.92 to 13.78 against `G_MAX = 18`, and no tensor leaves the band. Per-tensor `a` cannot change that: at `p = 0.0905` the target `G = 16` needs `a > a_max`, so every tensor is already at the cap and per-tensor amplitudes are identical. The 1.74x `G` spread is therefore `p`-driven, not `a`-driven, and a per-row lower-confidence bound would add machinery with nothing to control. The cap stops binding below `p = 0.0529` (MATH 1.20 ceiling), which is where a per-tensor controller would start to differ. | `bench/mass_spread.py` (VERDICT line); `trainer/gctrl.py::live_mass`, `GCtrl.amplitude` | one checkpoint, one `s`; a corpus whose `p` distribution is skewed far below 0.05 could make the cap non-binding for some tensors and then the per-tensor split would matter |
| 1.31 | **The step is one term: `t = MACs / R`, `MACs = 3 * params * B * T + 4 * B * T^2 * d`.** Fitted on the two compute-bound rungs with no free constant: small 262.3 G-MAC / 371 ms = 0.707 T-MAC/s and reference 368.5 / 470 = 0.784 T-MAC/s, i.e. `R = 0.746 +/- 5%` (1.49 TFLOP/s, against the 1.69 TFLOP/s recorded for forward+backward alone once the 16 ms AdamW step is removed: 368.5 G-MAC / 430 ms = 0.857 T-MAC/s). The 11% spread between rungs is GEMM size, not noise. Attention is only 1.2-1.8% of the MACs at these shapes, which is why the parameter count alone prices a step to 5%. Domain: the two compute-bound rungs; `tiny` runs at 0.15 T-MAC/s and is launch-bound, so the law does not apply there and the tool refuses to fit it. | `bench/step_cost.py` (`step_macs`, `check`); `python -m bench.step_cost` | 3 MAC per parameter per token is an approximation (it ignores embedding lookups, LayerNorm, and the softmax); the 5% band is measured on two rungs, so a third shape family could widen it |
| 1.31b | **The step is two terms.** `t = MACs/R + t0` with `R = 0.849 T-MAC/s` and `t0 = 32.4 ms` at the reference rung (optimizer 16 ms + launch/latency), fitted on seq 128/256/384/512 and validated out of sample: a fit on the three short lengths predicts the 512 point to -5.4%. The MAC-only form is 19% low at seq 128 because it has no constant. The attention `4*B*T^2*d` term stays in the MAC count but its coefficient is not resolvable at T <= 512 (1.2% of MACs; a free fit gives 0.000), so no context-scaling claim above 512 follows from it. | `bench/seq_scale.py`, `bench/step_cost.py::step_ms` | `t0` and `R` are one rung's; a new batch size changes `t0` only weakly, a new GPU does not |
| 1.32 | **`b` in the exchange law is 0.57 +/- 0.05; the visible spread is fit noise, not the lever.** Fitting `-dL/d ln s` inside 393 recorded curves (`bench/slope.py`) gives median `b = 0.572` with an apparent rule range 0.42-0.81, but two controls show the range is an artefact: (a) moving the fit window between the last 70% and the last 40% of the same curve moves `b` by a median **0.099** (p90 0.140), and (b) the paired test that removes rung, horizon and seed -- `--paired bnd`, 210 within-log pairs -- puts a whole lever at **-0.011 +/- 0.003** (t -3.1), i.e. the boundary lever flattens the late curve by 2%, which is 9x smaller than the window effect. Consequence: use `b = 0.572` for any arm measured on the same protocol, quote the exchange prediction with a +/-0.05 band, and do not read a rule's own `b` as a property of that rule. At `r = 1.138` the penalty `b ln r` is 0.074 +/- 0.006 nats, so the Muon small-rung prediction is -0.199 +/- 0.006 against a measured -0.159 to -0.22. | `bench/slope.py` (default table, `--window`, `--paired`); `docs/MEASURED.md` 13:30 and 13:52 | the window control shows `b` is not identifiable to better than 0.05 from a 700-step curve; the 60k curve is the only one where the late slope is pinned  Also measured (`bench/slope_law.py`, MEASURED 14:48): the window effect is not noise. For a power law the local slope IS `c(L - A)`, and the recorded curves follow that to a per-curve median ratio 0.898 (IQR 0.865..0.923) with within-curve corr 0.54, so b is a reading position on a falling slope, not a property of the arm. |
| 1.30 | **The optimizer's step-time ratio is predictable from MACs**: `r = 1 + NS_chain_MACs / step_MACs`, assuming both paths reach the same rate. At the small rung the chain is 47.6 of 343.3 G-MAC per step, so `r = 1.139`; the **batched, no-embedding** arm measures 1.138 (0.380 vs 0.334 s/step, MEASURED 13:52), i.e. the MACs model is exact once the launches are gone, while the earlier per-matrix 1.18 (+3.5%) was the launch-bound chain the model does not describe; at the micro rung 1.072 predicted vs 1.054 measured (-1.7%); the reference rung predicts 1.206 and is unmeasured. Chained with 1.29 this closes the optimizer decision analytically: `equal-time gain = g + b*ln(1 + NS share)`, so sparing the tied embedding (36.1% of the chain, 1.23) drops the small-rung share from 13.9% to 8.9% and the penalty from 0.070 to 0.037 nats without a run. | `bench/muon_cost.py:step_ratio`, `model_macs`, `train_macs`; `python -m bench.muon_cost` | two measured points, both rungs where the step is not yet transformer-dominated; the reference prediction is a model output, not a measurement, and the NS rate is assumed equal to the step's rather than measured per rung |
| 1.29 | **The optimizer exchange law.** A lever that changes the step cost trades quality for step count at a fixed rate: an equal-steps loss gain `g` becomes `g + b*ln r` at equal wall clock, where `r` is the step-time ratio and `b` the log-slope of the loss curve. Measured on the small rung with matched budgets: AdamW 5.0168 and Muon 4.8231 at 1,332 steps each, so `g = -0.1937`; the step cost is 0.334 vs 0.399 s, `r = 1.18`, so the law predicts -0.1237 at equal seconds, and the time-matched pair (Muon 592 steps vs AdamW 700 steps, both 239 s) measures **-0.159**. Third point, batched+no-emb at the same 1,332-step budget (MEASURED 13:52): `g = -0.2733`, `r = 1.138`, so the law gives **-0.199** at `b` = the 393-curve median 0.572 and -0.219 at Muon's own 0.422. `b = 0.422` from Muon's own two points (592 -> 5.1653, 1,332 -> 4.8231). Consequence: a slower step is worth buying while `-g > b*ln r` (0.070 nats here, 0.332 at r=2.2), so at r near 1.2 almost the whole equal-steps edge survives -- which is why the batched-NS work of 1.23 matters. | `bench/gain_curve.py:exchange`, `OPT_SLOPE = 0.422`; identities in `bench/law_check.py`; `docs/LAWS.sexpr` law `optimizer-exchange` | the first version of this row paired AdamW at 700 steps with Muon at 1,332 and wrote -0.5016 down as an equal-steps gain; `bench/method_screen.py` now refuses a run whose arms resolve to different step counts, so that mismatch cannot recur silently. `b` is fitted from the same two Muon points, so the residual is self-consistency, not independent validation; a later `bench/slope.py` fit inside the recorded Muon curves gives `b = 0.542 +/- 0.007` (n=3), so the 0.422 above was one-curve noise and the pool median 0.572 is the right value | ; extended to RECIPE LEVERS (`bench/lever_time.py`): the boundary kernel costs r=1.05 at a=0.9315 and r=1.07-1.09 at a=1.0, the GCtrl controller r=1.072 (G=13) to 1.079 (G=16). Converted, the recipe order is gctrl16 -0.137 > gctrl13 -0.131 > bnd0.9315 -0.123 > the rule -0.100, and a=1.0 with s<=0.1 becomes a LOSS (+0.09..0.11), so the lever's own step cost decides which end of it is worth buying.
| 1.24 | Quantisation damage has no smooth closed form in bit depth. Measured on the shipped embedding (512 held-out batches, 2.1M tokens): 4 bits +0.0127, 3 bits +0.0759, 2 bits +2.9009 nats against the int8 build. Pure error-variance scaling would give 4x per bit; the measured steps are 6.0x and 38x. The cliff at 2 bits is row 0.18's argument: a stored weight cannot be repaired by less than its own grid, and at 2 bits the grid is coarser than the distance the weights sit from it. Consequence: a price must be measured at the operating point, and interpolating a nats/MB slope across a bit depth is unsound -- which is also why the byte menu's Lagrange answer (emb 11x blocks per byte, shipped allocation at the corner) is a point answer, not a curve. | measured arm table, `docs/MEASURED.md:466`; mechanism row 0.18 | the 4-bit and 3-bit points could still be noise-limited if the eval batch were smaller (512 batches, se 0.0001 at 4 bits) |
| 1.23 | Newton-Schulz cost here is a launch count, not a flop count: `t_NS = n_shapes * steps * 3` kernels at 0.45 TFLOP/s, so NS runs at 24% of the card's cuBLAS fp32 rate (12.08 GFLOP in 27.1 ms at 4 iterations, 15.10 GFLOP in 41.0 ms at 5). Grouping same-shape matrices into one `bmm` cuts launches to the number of distinct shapes (18 -> 5 on the micro rung) at a measured 4.5e-07 difference, and excluding the tied embedding removes 36.1% of the flops. Both are free: neither changes an iterate's arithmetic, only how many kernels carry it. | arithmetic from muon2 step times; `bench/ns_batch.py --check` for the batching identity; **measured 2026-11-27 03:21** (`logs/muon3.json`): batching + sparing the embedding takes the chain from 0.45 to 1.72 TFLOP/s (91% of cuBLAS fp32) and the step count from 1,886 to 2,293 of adam's 2,392, i.e. Muon at equal wall clock goes from +0.129 to -0.005 nats | the 1.72 TFLOP/s is one arm on one rung; a chain whose shape groups are all different would batch less. **Small rung 2026-11-28** (corrected 13:30): Muon's step is 1.18x AdamW's (0.399 vs 0.334 s/step) and the iterate is 0.1937 nats better at matched 1,332 steps, so the currency is nats per second (law 1.29), and with `r` near 1.2 most of that edge survives at equal wall clock |
| 1.22 | ~~The boundary lever has a finite horizon~~ **FALSIFIED 2026-11-28**: the gap form `p + q ln s` and the power form both fit the 3,000-step window, and both then predicted the lever gone by 1.2e5 steps. A 60k-step micro run on the same corpus measures -0.0988 nats, the same size as at 700 steps, and its own 59,901-point gap curve refits to `gap = -0.2331 + 0.0119 ln s` (zero at 3.1e8 steps) and `-gap = 0.2737 s^-0.0893`. The 3,000-step exponent 0.393 was a window artifact: inside a window where the curve has not plateaued, any decay form fits and none extrapolates. | `logs/lever_horizon60k.json`, `python -m bench.horizon_fit logs/lever_horizon60k.json` | measured at the micro rung only; the small-rung 3000-step arms `logs/rule_ts_small.json` are still the only data behind the original claim, and they are a window, not a horizon  Fitted only on the whole curve: from its first 25 no monotone form predicts the tail -- power (c free) misses by 0.35, power with the curves' own c by 0.54, log by 0.88 nats (MEASURED 15:02), because the gap rises to -0.22 near step 500 before it decays. The log shape is descriptive, not predictive. |
## The boundary, stated once

Six classes of question this project could not answer with math, each with its closing number:

1. **Not identified.** `c` is a plateau, `gamma` has a 2-5% error bar, every constant is known to
   2-4 digits. RIES control: 12/12 at 1e-3, 0/12 at 1e-6.
2. **Loss not analytic in the knob.** `corr(w^2, g^2) = +0.012` against a 0.300 gate; the Fisher
   sign is wrong on coherent groups.
3. **Chaotic decoder.** A +/-1.23% scale jitter moves greedy distinct-3 from 0.977 to 0.924 while a
   fitted patch that improves nats keeps 0.985.
4. **Data structure.** kNN floor EM 0.015 with 79% structural uniqueness; M9 says redundancy, not
   row count, sets transfer.
5. **I/O or launch bound.** Quantiser passes cost 2.1x the arithmetic they feed; int8 attention is
   4.5x slower than the SDPA forward it replaces; decode is 9.37 ms at T=1 against 9.14 ms at T=256.
6. **Finite budget, unbounded space.** About 130 closed paths, and every nat that shipped came from
   a run, not from a derivation.

### The head of a ranker's recall curve has one parameter

For any ranker over a candidate set, let the gold's rank be `R`. If `R` were geometric with rate `p`,
`P(R <= k) = 1 - (1-p)^k`, so a single measured `recall@32` fixes `p` and predicts every smaller `k`.
Measured on 800 rows of `data/math/gsm8k_sym.txt` at a 4,000-wide candidate set, fitting `p` at k=32
and predicting k=1 and k=8: knn p 0.0158, max error **0.0144**; trivial 0.0155, 0.0223; plausible
0.0081, 0.0175; both 0.0112, 0.0120; random 0.0003, 0.0000. So the head of the curve is one-parameter
to about 0.02 absolute, and a ranker can be compared by its single rate `p` instead of by a curve.

The tail is where the law breaks: the geometric model puts the mean rank at `1/p` = 63 for knn while
the measured mean rank is **228**, so 3.6x of the mass sits far deeper than a geometric would allow.
At a 102-wide set the two agree (predicted 43, measured 58). Use the law for k up to about 32 and use
the measured mean rank as the separate, decision-relevant statement: the ranker concentrates a
4,000-wide pool into roughly 230 plausible slots.

### The plateau is wider than any statistic that could replace the constant

One derivation, no run: `aug`'s constant `c = 0.1119` was shown to sit in a plateau where every value
from 0.06 to 0.25 lands within 0.019 nats of it -- a factor of 4.2 in `c` that costs nothing. The one
dimensionless statistic that could formalise it, `E[|g|]/rms(g)`, measured over the 36 tensors of
`data/ste_dump.npz`, has mean 0.5869 (a Gaussian would give 0.7979) and spread 2.71x (0.2831 to
0.7678). So the statistic spans less than the plateau it would have to replace. A per-tensor
`c* * statistic` is therefore unmeasurable by construction: the whole range the statistic can produce
is inside the region where the loss does not move. This is the general test for the "make the fitted
constant dimensionless" family -- compare the statistic's spread with the plateau's width before
running the arm.

The synthesis those six give: **math works where the object is counted (bytes, MACs, accumulator
bounds, identities, reparameterisations) and fails where the object is measured (a constant, a val
loss, a decoder, a corpus, an allocator peak).** Two formulas changed what ships -- the ternary
model 0.1 and the update rule 0.2 -- and 0.2 arrived by search, not by derivation.
| dL of any small perturbation | `dL = g.dw + 0.5 dw'H dw`, exact to 6e-05 on a 1.55e-02 effect (4 and 16 batches); the linear term alone is 1.84x too large and curvature cancels 47.9% | `bench/hess_scale.py` |

### Saturation of the boundary lever -- extends rows 1.35 and 1.35b

**Measured on the warm 90k state (MEASURED 2026-11-28 17:55).** Asked at more than one
target on the SAME state, the lever is not linear: `a` is re-solved every 25 steps, the band empties
until `p_inf * G^0.87` = 0.0483 (constant to 1.2% across G = 4/8/16), and the gain is a saturating
hyperbola `gain = -g_max (G-1)/((G-1)+0.36)` with `g_max = 0.125`. Consequence: `-c(G-1)` is the
small-(G-1) limit of this form, not the law; most of the lever's worth is in having a target at all
(G=2 predicted -0.092 nats, falsifier queued).

### Literature pass (2026-11-28 18:00) — what other work fixes, and what it changes here

Full notes with sources: `docs/LITERATURE.md`. Eight sources were actually fetched; the rest of the
25-paper list is listed there as not verified and must not be quoted as read.

1. **Amends 1.36's scope, not its result.** `t = 0.5` is the MSE optimum for THIS exporter's fixed cells
   `{0, +-gamma}`. BitNet b1.58 uses a different convention — `gamma = mean|W|` with dead zone
   `|W| <= gamma`, i.e. threshold equals cell value — and TTQ trains two asymmetric cells AND a separate
   threshold. In those formats the optimum is not 0.5. Measured here, our own 0.5 holds; the caveat
   recorded in 1.36 is exactly the TTQ arm and is now named after it.
2. **The boundary kernel is a valid STE modifier, not a post-hoc scale.** Yin et al. (2019) show an STE
   stays useful when the coarse gradient correlates positively with the population gradient; a
   coordinate-wise positive factor cannot break that, and our kernel satisfies `k > 0` on every row
   (test `test_boundary_kernel_is_a_pure_reshaping`). TTQ's piecewise-constant STE scaling (`W^p` / 1 /
   `W^n`) is the discrete ancestor of this kernel.
3. **Amends 1.37's scope.** A single power law is exact only inside one regime. Broken Neural Scaling Laws
   (Caballero et al.) shows real scaling laws break or floor, and that a broken form extrapolates where a
   single power law does not — which is precisely the asymmetry we measured: the LEVEL extrapolates
   (err 0.023 of the fall) while a LEVER's GAP does not. So 1.37 is a statement about the measured span
   (<= 60k steps), and no extrapolation past it is licensed, including for the artifact decision.
4. **A published prediction that FAILS here.** Scaling Laws for Precision (Kumar et al.) says
   post-training quantisation damage grows with tokens seen. Tested on all 19 checkpoints of the 90k run
   (`bench/damage_ladder.py`): the relative error is NOT monotone (max at 10k, min at 55k) and the late
   rise is <= 0.0036 predicted nats at 3 bits, below the 0.0107 seed floor. So per-row-scaled embedding
   quantisation is budget-insensitive in this format; the paper's trend is about training in low precision,
   not about post-hoc width changes on already-scaled rows.
5. **New lever, from the oscillation literature.** Weights crossing the quantisation boundary
   (WACV 2024) is the named form of the bump-mass decay in 1.35b; the published remedy is an EMA of the
   QAT shadow weights, which this trainer does not do. Plan P2.7, gate 1 sd at the reference rung.
6. **A correction produced by the reading (amends 1.35b's state picture).** The bump mass is not decaying
   during ordinary training: read off all 19 checkpoints of the 90k run (`bench/p_ladder.py`) it GROWS
   0.0520 -> 0.0907 monotonically, with the drift accelerating (2.42e-07/step then 5.71e-07/step, R2 0.86
   and 0.97). It only falls under amplification, where it collapses 18x in 300 steps to
   `p_inf ~ 0.0483 G^-0.87`. So `p_inf` is a fixed point of the CONTROLLED dynamics, `dp/dt > 0` is the
   uncontrolled direction, and the oscillator remedy of the QAT literature (EMA shadow weights) does not
   apply to a monotone drift. Consequence for 1.35: the pinned-`a` bleed is exactly the `G_max(p)` fall
   16.23 -> 10.01 measured over the run.
7. **Muon's source confirms two of our measurements.** The five-step coefficients in F28 are exactly
   Muon's, and Muon's own writeup says scalar/vector parameters and the input/output layers belong to
   AdamW — the `_noemb` arm that measurement picked. KIVI (keys per-channel, values per-token) is the
   literature form of our measured K-vs-V asymmetry.

### Muon ships (2026-11-28 18:15) -- extends rows 1.29, 1.30 and 1.34

Reference rung, 1,332 steps, 2 seeds, paired by seed (`logs/sched/method_screen-id25-20261128-155703.log`):
AdamW 5.2113 vs `muon_batch_noemb` 4.8317 = **-0.3796 nats at equal steps** (se 0.0263), `r = 1.348`
measured (law 1.30 predicted 1.206, 12% low because the NS chain runs slower on the larger matrices than
the MAC ratio implies), so law 1.29 prices the equal-wall-clock gain at **-0.2089**.

1.29 update: the optimizer lever's worth GROWS with rung -- -0.070 (micro) -> -0.2733 (small) ->
-0.3796 (reference) at equal steps, equal-time -0.159 / -0.2089 where measured. It is the only lever so far
whose value is increasing in model size, so the recipe is `muon_batch_noemb` and nothing else on top.

1.34 update: the Muon x boundary anti-stack is optimizer-wide, not rung-specific: at the reference rung the
fixed bump costs **+0.1048** and GCtrl(16) **+0.0879** (1 seed), against -0.1328 / -0.1498 under AdamW.
Recipe: **Muon XOR (boundary + GCtrl)**.

### The G=2 falsifier landed (2026-11-28 18:20)

Warm state, reference rung, 700 steps, 1 seed: `--g-ctrl 2` gives **-0.0858** against the hyperbola's
predicted -0.092 (7% high) and p_inf predicted 0.0264 against a trace ending at 0.0292. Measured
gain(G) = -0.0858 / -0.1118 / -0.1190 / -0.1241 for G = 2 / 4 / 8 / 16, so the form holds and the lever is
mostly exhausted by G = 4.

### A fixed amplitude is not a control (2026-11-28 19:15) -- extends rows 1.20 and 1.35

`G(a, p) = (1+a) / (1 + a(2p-1))`, so `dG/dp = 2a(1+a) / (1+a(2p-1))^2 > 0` for every `a > 0` and every
`p in [0, 1/2]`, and `lim_{p->0} G = (1+a)/(1-a)`. An arm that pins `a` therefore does not pin `G`: the bump
mass p collapses under the arm itself (18x in 300 steps of GCtrl, MEASURED 18:3x), so a pinned arm drifts
toward its own p -> 0 limit - 3.0 for a=0.5 and 99.0 for a=0.98. Measured cost of that drift at the warm 90k
state, 700 reference steps: gain falls monotonically from **-0.1124 (a=0.50)** to **-0.0283 (a=0.98)**, while
a HELD `G` rises monotonically with target (-0.1118 / -0.1190 / -0.1241 at G = 4 / 8 / 16). Two parametrisations
of the same knob give opposite ordering, so "a" is the wrong variable to sweep: **the lever is `G`, held by the
controller, and `a` is only its actuator.** At the init state (p = 0.052, so a=0.98 starts at G=16.24, not 99)
the same two arms tie (-0.1328 pinned / -0.1498 controlled, 1.6 sd), which is why the earlier init-only sweeps
read a=0.95 as "the same lever" - the drift needs a low-p state to bite.

Corollary for the Nagel oscillation-dampening recipe: applied to a pinned arm it is null at 0.5 (+0.0020) and
harmful at 2.0 (+0.0270), because the oscillation it targets is the mask's selectivity, not a lag between the
quantised and the master weights.

### The curve exponent is a local, window-specific number (2026-11-28 19:20) -- corrects row 1.37

Row 1.37's `c = 0.194` is not a constant of the loss curve. Over the 28 recorded curves with >= 3000 points
(`bench/corpus_c.py`), the median fitted exponent of `L(s) = A + B s^-c` is **0.084 on the first 10% of the
curve and 0.005 (the fit grid's floor) from 10% to the end**, i.e. the late curve is flatter than the flattest
power law the grid can express; the whole-curve fit puts its asymptote at -0.026 of the final loss, which is
what a near-log tail looks like to a power law. Across curves, between-experiment sd of c is **0.096-0.098**
against a within-experiment sd of **0.008-0.010** (10-12x), so c is a property of the EXPERIMENT (corpus x rung
x arm), never of a curve in isolation, and no single quoted number transfers.
What survives from 1.37 is the operational part: a power law fitted on a prefix extrapolates the level well and
improves monotonically with the prefix length (median error as a fraction of the curve's own fall: 0.0248 /
0.0151 / 0.0116 / 0.0104 at 25% / 50% / 75% / 90%), and a LEVER'S GAP still does not extrapolate at all.
Rule: quote a fitted exponent with its window, refit per experiment, never transfer it.

### Muon's rung growth is not the gradient spectrum's condition number (2026-11-28 19:20) -- new row 1.38

Muon's edge grows with rung: -0.070 (micro) / -0.273 (small) / -0.380 (reference), a factor **5.43**. At the
same three rungs, per-matrix `svdvals` of the step-0 gradient (`bench/spectrum_edge.py`, one wt2 batch, emb/pos
excluded) give mean `ln(smax/smed)` **5.949 / 7.054 / 7.367 (1.24x)**, `ln(smax/smin)` **1.03x**, and
`mean(smax)/smax` **0.41x (shrinking)**. The spectral spread of the gradient is nearly the same at all three
sizes, so the optimizer's growing advantage cannot be "how much spectrum there is to flatten" (VERDICT FAIL,
needs 5.43x, best candidate is 1.24x and 77% off). Whatever Muon uses, it is a property of the trajectory that
AdamW's own per-parameter step defines over training, not of the gradient's rank structure at the start.

### The byte floor is pinned from both ends (2026-11-28 19:35) -- extends rows 0.25 and 0.30

The exporter's code stream is at **99.94% of log2(3)** at every one of the 19 checkpoints (H = 1.583-1.585
bits against a ceiling of 1.58496), and the zero fraction's drift 0.310 -> 0.350 over 90k steps costs 0.001
bits/weight. With base-3 radix packing measured 0.4% off H(p), the whole block payload has **0.5% of headroom**
against the information floor. So `0.198 B/param` is not an empirical best - it is the floor, and every future
byte claim can be checked against `H(p)/8` before a scheme is written.

### The steady-state mass falls as G^-0.91, not G^-1 (2026-11-28 19:37) -- sharpens the saturation law

`p_inf * G^0.914 = const` is constant to 3% over four controller targets on the warm 90k state, and the naive
`p_inf * G` invariant is rejected (monotone residuals -5.8% / -7.0% / +1.1% / +11.7%). Leave-one-out gives the
exponent as **0.87-0.95**, so it is resolved, not fitted noise. Consequently the amplified mass `p*G` still
grows as `G^0.09`, which is exactly why the gain keeps creeping up past G = 4 (0.1118 -> 0.1241) instead of
plateauing flat, and any derivation of `g_max` must reproduce these two numbers together.

### Newton-Schulz is a band-pass amplifier, not a projection (2026-11-28 20:0x) — extends 1.23 and F28

The iteration `s <- a s + b s^3 + c s^5` (`trainer/loop.py::newton_schulz5`) is a polynomial in the singular
value, and a minimax fit of its coefficients is only good on the interval it was fitted on: `s in [0.01, 1]`
for the shipped triple and for `NS_REFIT4 = (3.187437, -4.434959, 2.13789)`.

On the real first-step gradients (`bench/ns_real.py`, one wt2 batch per rung):

- INSIDE the grid, refit-4 wins at every rung by 39-49% of `mean |s-1|` (micro 0.1241 -> 0.0761, small
  0.1462 -> 0.0751, reference 0.1438 -> 0.0782) for 12 matmuls instead of 15.
- OUTSIDE it, refit-4 is worse (0.41 -> 0.69 at micro, 0.55 -> 0.81 at reference) and those directions hold
  **47-63% of the update energy**, because after Muon's Frobenius normalisation 70-89% of the singular values
  are below s = 0.01 at every rung, with condition numbers 4.5e9 to 1.1e10.

So the honest statement of what Muon does here is: it flattens the top 11-30% of directions and leaves the
rest partially amplified - a direction starting at 1e-4 reaches at most `3.44**5 * 1e-4 = 0.048` after five
iterations, for ANY coefficients. `MATH 1.34`'s conclusion (the map removes per-weight modulation) and this
one are the same fact seen from two sides: the map is a band-pass amplifier, not a projection. The 20%
matmul saving of refit-4 is a candidate, not a result: it must be arbitrated by an arm (id 61) because the
below-grid degradation is a third of the map's output energy.

### The bump is a narrow-band gradient modulation, and the orthogonaliser is amplitude-selective (2026-11-28 20:1x)

Extends 1.34 and F31 with the amplitude grid (`bench/muon_shape.py`, one batch per rung):

| rung | a | grad cos | norm ratio | Muon step cos |
|---|---:|---:|---:|---:|
| micro | 0.5 | 0.949 | 1.05 | 0.442 |
| micro | 0.9315 | 0.435 | 2.29 | 0.146 |
| micro | 0.98 | 0.318 | 3.13 | 0.108 |
| reference | 0.5 | 0.955 | 1.05 | 0.342 |
| reference | 0.9315 | 0.437 | 2.30 | 0.106 |
| reference | 0.98 | 0.320 | 3.14 | 0.079 |

- The forward loss is IDENTICAL under every amplitude (to 4 decimals), so the lever is pure gradient shaping.
- `grad cos` collapses from 0.949 (a=0.5) to 0.32 (a=0.98): the modulation lives in a narrow amplitude band.
- `Muon step cos` is amplitude-selective too but less so, and the reference rung is stricter than micro at the
  weak amplitude (0.34 vs 0.44) - the opposite of the strong-amplitude case, so it is not a rung effect.
- Composition is NOT a cosine: the STE composition keeps 0.93 at a=0.5 (cos 0.949, consistent) and 0.82 at
  a=0.9315 (cos 0.435, inconsistent by 2x). Two per-weight magnitude modulations are redundant rather than
  rotated, so a composition law needs the multiplier distributions, not one angle between them.
- Testable prediction recorded before the arm: under Muon the weak bump keeps ~0.44 of its STE worth
  (-0.06 nats) where the strong bump lost +0.036.

### A masked bit budget cannot be priced by a ranking score (2026-11-28 20:2x) -- closes the S6 line

The diagonal bound is linear in per-weight squared error, `dL ~= 0.5 sum_i H_ii dw_i^2`, so a masked budget
should be priceable if the mask is right. Two scores were tried on the embedding rows and both fail in
opposite directions: Fisher mass under-predicts the recorded mixed-arm saving by 1.7-6x, corpus frequency
over-predicts it 2.9-4.0x, and every member of the one-parameter product family `mass * freq**(1/p)`,
p = 1..16, is BIT-IDENTICAL to the frequency ranking, because the count spans ~5 decades and the matrix
spans ~1, so any positive power of the count dominates the product. There is no multiplicative interpolation.

The decisive fact is not the ranking, it is the resolution: the recorded masked savings are 0.0009-0.0023
nats against a 0.0107-nat seed sd. A masked-width curve must be measured above the floor before any score
is credited with predicting it. Bit-width laws (row 1.24, 0.21, the byte price 0.30) stay usable because they
were measured at 0.012-2.9 nats, i.e. 1-270x the floor.

### The level is a power law, not a sum of terms (2026-11-28 20:4x) -- closes the curve-shape question

Row 1.37 (L(s) = A + B s^-c, the first-quarter exponent ~0.19) was challenged against four richer forms
fitted on the same prefix and judged by the same extrapolation protocol (`bench/curve_form.py`, 51 curves):
A + B s^-c + D/s (5.2x worse at 25% fit), the saturating hyperbola, the stretched exponential, and the log
law (14.5x worse). The two-term form that the GAP of the boundary lever needs is not needed by the LEVEL:
the gap is a difference of two levels, and a difference inherits corrections that cancel in each level.

### Two gradient levers compose additively plus one damage term (2026-11-28 20:34) -- new row 1.39

    gain(A+B) = g_A + g_B + kappa * (1 - cos) * |g_A|,      kappa = 3.167 (Muon), 0.956 (AdamW)

`cos` is measured, not fitted: 0.1056 for Muon's orthogonalised step at a=0.9315 and 0.4353 for the STE
gradient under AdamW. Four recorded pairs close to 4.5e-3 nats (the seed floor is 0.0107), and the
anti-stack of law 1.34 stops being a separate phenomenon: the orthogonaliser does not create an interaction,
it multiplies the one AdamW already pays by 3.3x, close to its measured 2.29x step-norm lift. This is the
quantitative form of the modular-duality reading (docs/LITERATURE.md pass 2): a spectral map has no room for
per-weight modulation, so the disagreeing part of the two levers is amplified rather than rescaled.

Falsifier registered before the arm ran: `muon x bnd0.5` (id 62) must land at **+0.008 nats** vs plain
AdamW (cos 0.4415 -> damage 0.0573). A null or a full -0.05 kills the form.

Scope, stated honestly: each optimizer family contributes one measured cosine and one `g_A`, so this is a
one-parameter match to two numbers, not a fitted curve. It prices the SIGN and magnitude of the interaction
to within the seed floor; it does not yet claim kappa is derived from first principles.

### Generation is launch-bound, not FLOP-bound (2026-11-28 21:1x) -- new row 1.31c

```
t_decode(1 token) = max(n_kernels * t_launch, 2*params / R)
```
same two-term shape as the training step (1.31b), with `t0` replaced by the number of kernels times the
dispatch cost. Measured on the shipped artifact (reference rung, 29,639,680 params):

```
2*params / R = 0.0592 G-MAC / 0.79 T-MAC/s = 0.075 ms      predicted compute
t_decode     = 5.40 ms                                      measured, hand-captured CUDA graph
overhead     = 98.6%
```

so a factor `K ~ 72` separates the arithmetic from the wall clock, and it is dispatch: ~80 kernels per step at
~67 us each on WDDM. Consequences that are checkable and were checked: batching amortises the same overhead
(batch 8 6.07-7.40 ms for 8 tokens, batch 32 14.57 ms for 32 -> 2,197 tok/s), and a `torch.compile` arm that
fails to replay lands at 16.4-17.3 ms because it pays the dispatch twice. A KV cache alone does NOT reduce
`n_kernels` below the recompute path's -- at batch 1 it raises it (14.1 ms cached vs 8.5 ms recomputed) --
which is the measured reason generation needs a graph or a fused kernel, not a cache.

### The hero endpoint is a two-part law, and a lever's nats are worth tokens (2026-11-28 21:4x) -- new row 1.40

```
nats(tokens) = c + a * D^-b                    (D in millions, this rung: c 0.6134, a 2.4417, b 0.1514)
nats_ann = nats(tokens) + anneal_gain          (anneal_gain = -0.1202, measured at 368M)
token_equiv(g) = (D0^-b + g/a)^(-1/b)          (tokens the plain recipe needs to buy gain g at D0)
```

Two claims, both checkable against recorded runs:

1. The mid-run token law carries the whole horizon, and the LR tail is a separate constant. Fitted on seven
   mid-run validations of one run, the law's worst LOO error is 0.1202 nats; the annealed endpoint at 368M
   sits exactly that far below the law, and applying that single constant at 387.251M predicts **1.4837**
   against the shipped hero run's measured **1.4888** (-0.0051 nats, half the 0.0107 seed floor). So the
   endpoint of a one-epoch run at the pinned 29,639,680 parameters is known before the launch, to within the
   seed floor, and the residual is the level's own extrapolation error, not the levers'.
2. `token_equiv` inverts that law, which turns every measured lever into the currency the hero constraint
   actually rations. At one epoch (387.251M tokens, 94,543 steps) a doubling of fresh tokens is worth 0.1039
   nats locally, so GCtrl(16)'s -0.1498 nats is 2.95 epochs of training, boundary a=0.9315's -0.1328 is
   2.59, the gradient rule's -0.10 is 2.02, and Muon's -0.3796 at 1,332 steps is **24.3 epochs** by exact
   inversion (12.6x by the local doubling value; the gap is the law's saturation, and both say the same
   thing: the recipe, not the token budget, is where the remaining nats are).

Scope, stated honestly: the token equivalence is an identity of the fitted law, so it is only as good as the
law's domain. At D0 = 387M the exact inversion asks about 9,400M tokens, far past the measured 20-393M span,
so the local reading (>= 3.6 doublings for Muon's edge) is the defensible one and 24.3 epochs is the extrapolated
limit. And "epochs" here means FRESH tokens: repetition of the same shards is a different curve and is not
measured anywhere yet, so a second pass must never be priced with this law.

### The controller has a closed-form fixed point (2026-11-28 22:0x) -- new row 1.40c

```
p_inf(G) = 0.0483 * G^-0.87                     (measured, four traces, constant to 1.2%)
a_inf(G) = (G-1) / (1 - G(2 p_inf(G) - 1))      (the controller's own solve, at equilibrium)
```

Two measured facts collapse into one prediction: the equilibrium bump mass is a power of the target, and the
amplitude is then just `solve_a(p_inf, G)`. Against the four recorded closed-loop endpoints this is
0.3455/0.6142/0.7889/0.8896 for G = 2/4/8/16 versus measured 0.3468/0.6129/0.7874/0.8898 -- worst error
0.0015 in `a`, i.e. 0.2%. `a_inf` is a quantity the controller measured by a completely different route (a live
weight read at the end of a 700-step run), so this is a two-exponent prediction of an independent measurement,
not a refit.

Consequence: the whole controller is replaceable by an open-loop schedule `a(t) = a_inf + (a_0 - a_inf)
e^{-rate t}` mapped through the same solve, which is what `trainer/gctrl.py::GOpenLoop` does. Scope: the
exponent 0.87 and the constant 0.0483 are both properties of the measured weight distributions at the reference
rung, and the three traces that set them span G = 2..16 with one seed each; the prediction above is for the
same rung and the same 700-step horizon. Whether the exponent survives at 147M or under a different corpus is
the open falsifier (PLAN S2).

### The tuned LR ladder is the muP rule, exactly, and the init is the one place it is missing (2026-11-28 22:2x) -- new row 1.41

muP's zero-shot transfer for AdamW on hidden layers is `lr_new = lr_base / m` with `m = d_new / d_base`, and
`init_new = init_base / sqrt(m)`. Read against the tunables this project actually found by hand
(`trainer/configs.py`):

| rung | d | tuned lr | `3e-3 / m` (d_base 256) | fixed init used | muP init `1/sqrt(d_in)` |
|---|---:|---:|---:|---:|---:|
| micro | 256 | 3.0e-3 | 3.0e-3 | 0.02 | 0.0625 |
| small | 384 | 2.0e-3 | 2.0e-3 | 0.02 | 0.0510 |
| reference | 512 | 1.5e-3 | 1.5e-3 | 0.02 | 0.0442 |

The LR half of muP is already satisfied to 0% by the hand-tuned ladder -- the three rungs were tuned
independently for quality and landed exactly on `1/m`. The INIT half is not: every rung uses a fixed std of
0.02, which is 0.32x / 0.39x / 0.45x of the muP value as `d` grows, so the effective per-branch signal at init
changes with width by construction. That asymmetry is the muP defect this stack actually has, and it is one
line (`ModelCfg.init_std`, flag `--init-std`), with arms queued at `1/sqrt(512) = 0.0442` and
`1/sqrt(256) = 0.0625` against the recorded init baseline 5.5442 (reference, `--qat acts`, 700 steps, sd 0.0107).

Also recorded, with the reason each was refused rather than run:
- **The STE's row-scale path (textbook row 10).** The exact gradient of `Q_i = gamma * q_i` is
  `gamma + |code_i| / n`, and `trainer/qat.py::ternary_ste` drops the second term (`(w - w.detach())` alone).
  With `gamma ~ 0.01` and `n = 2048` the dropped term is **5% of the coefficient on active codes and zero on
  dead-zone codes**, i.e. a correction an order of magnitude below the 0.0107-nat seed floor. Refused on
  magnitude, not on doubt: it is exact, it is just not measurable at the resolution this harness has.
- **WSD as a loss lever.** Our cosine is already the cooldown shape (the anneal gain of row 1.40b is that
  drop); WSD's difference is that the plateau makes a run extendable. That is a scheduling property, not a
  loss at a fixed horizon, so the honest test is a continuation run, which belongs with P3.1 not here.
- **DeepNet residual gain `(2L)^{1/4}` (textbook row 3).** It repairs post-LN without warmup; this model is
  pre-norm RMSNorm with a linear warmup, where the gain changes the residual scale that RMSNorm already
  removes -- no mechanism, refused.

### The anti-stack is a statement about the GRADIENT, not about per-weight modulation (2026-11-28 22:5x) -- closes 1.39

`gain(A+B) = g_A + g_B + kappa (1 - cos) |g_A|` with `kappa ≈ 3.17` for Muon said two levers that modulate the
same gradient compose badly. The measured falsifier: a boundary bump applied to the optimiser's STEP instead of
its gradient (`StepMask`) takes Muon from **5.6281** (plain) and **5.7329** (bump on the gradient) to **5.2231**
against an AdamW base of 5.5442. So the quantity that cannot be modulated twice is the gradient the spectral map
sees, not the per-weight magnitude the boundary kernel wants: muon's map is invariant to the radial component,
which is exactly the component a bump on the gradient tries to change, while a bump on the step moves the
direction's LENGTH after the map has chosen the direction.

Registered refinement of 1.39: `kappa` applies to levers whose kernel acts on `dL/dW`. A lever acting on
`Delta W` after the map has its own (small) `kappa'`. The measured pair `muon x step-mask` gives
`-0.4050 - (g_mask + g_muon)` once id 77 measures `g_mask` alone under AdamW.

### Gradient noise scale of this stack: 3.4 at micro init, 21.7 at reference step 90k (2026-11-28 23:0x) -- new row 1.42

`E|G_B|^2 = |G|^2 + tr(Sigma)/B` fitted as a line in `1/B` over B = 2..32 (`bench/gns.py`). Measured:
micro fresh init `tr(Sigma) = 10.05`, `|G|^2 = 3.00` -> `B_noise = 3.35`; reference at `ck.pt-090000.pt`
`tr(Sigma) = 296.97`, `|G|^2 = 13.71` -> `B_noise = 21.66`.

Consequences used elsewhere: (a) batch 32 at equal tokens on micro is 4-6x past the knee, which is the
mechanism behind the recorded +0.188-nat penalty and it retires the "unexplained" label on that number;
(b) the recipe's batch (8 at the reference rung) is 2.7x below the knee late in training, so on hardware with
more VRAM the same token budget should be spent in bigger, fewer steps with the lr raised by the same ratio.

Estimator rule learned here: a two-draw solve of a two-parameter system is not a measurement when the
residual scatter is the same size as the quantity -- fit the line over at least four batch sizes.

### The ternary surrogate multiplies gradient noise, not gradient signal (2026-11-28 23:1x) -- extends 1.42

Micro rung, fresh init, three seeds, line fit over B = 2..32: fp32 `tr(Sigma) = 10.30 +- 0.22`, `|G|^2 = 3.15`,
`B_noise = 3.27 +- 0.08`; ternary STE `tr(Sigma) = 14.90 +- 1.13`, `|G|^2 = 2.99`, `B_noise = 4.99 +- 0.44`.

`tr(Sigma)_ternary / tr(Sigma)_fp32 = 1.45` with `|G|^2` unchanged to 5%. Written as a property of the
estimator pair rather than of the loss: the STE is unbiased in expectation and noisier in variance, so any
quantity that divides by the signal (the noise scale, the effective batch, the lr that matches a full-batch
step) picks up a fixed factor near 1.5 the moment the quantiser is switched on, while any quantity that reads
the mean gradient (the loss curve, the boundary lever's direction) does not.

### Speculative decoding pays in proportion to `t_launch`, not to acceptance alone (2026-11-28 23:2x) -- extends 1.31c

A prompt-lookup draft turns generation into "one forward, several tokens". With acceptance `a` (probability a
draft token is right), draft length `k`, and `c` = cost of a verify pass / cost of a single-token pass,

    speedup = (1 + a + a^2 + ... + a^k) / (1 + c)

which at `a = 1` is `(k+1)/(1+c)`. Row 1.31c says the single-token pass is `n_kernels*t_launch` bound, so `c`
does not grow with `k` on a GPU (`c ~ 1/k`, speedup ~ k) while on a compute-bound CPU `c ~ 1` (speedup ~ 2).
Measured: CPU `a = 1`, `k = 8` at 6 threads -> 1.79x, i.e. `c = 4.0`, which is the compute-bound regime
exactly; the GPU arm is the one that tests the launch-bound claim.

### A boundary lever pays only on the side of the optimiser's normalisation (2026-11-28 23:5x) -- new row 1.43

Write the optimiser as a map `O` applied to the gradient, `dW = O(g)`, and the boundary amplifier as a
per-element weight `K = 1 + a exp(-((|w|/gamma - t)/s)^2)`. Two placements exist:

    gradient side:  dW = O(K * g)      step side:  dW = K * O(g)

Measured (reference rung, 700 steps, one init state). Each cell is against *its own* optimiser's plain
control, which is the only comparison the 2x2 is about -- plain AdamW **5.5442**, plain Muon
`muon_batch_noemb` **5.2240** (id 128):

    AdamW   gradient -0.1328   step +0.0014
    Muon    gradient +0.4041   step -0.0009

The lever pays only where the optimiser has NOT already renormalised that quantity, and it hurts where it
fights the normalisation: `O_adam` renormalises per element, so `K*g` survives (-0.1328) while an already
unit-scale per-element update times `K` is redundant (+0.0014, an exact null); `O_muon` renormalises per
singular value, so `K*g` is projected away with damage coefficient kappa 3.17 from row 1.39 and *costs*
+0.4041, while `K*O(g)` is merely useless (-0.0009, inside the 0.0107 seed floor). CORRECTION
2026-11-29: this row previously read `Muon step -0.3211`; that number is the mask arm against the *AdamW*
base, so the whole of it was Muon's own edge over AdamW and the step cell is a null. The commutation
argument keeps its force in one direction only -- a per-weight lever on the gradient side is destroyed or
inverted by a spectral map -- and the second half ("K*O(g) lands intact at -0.32") was a baseline error.
The anti-stack itself is a commutation failure, and the fix is to move the lever, not to remove it.

AMBIGUITY 2026-11-29 16:4x: the 3000-step init grid put every Muon lever arm at the default Muon `lr 0.02`
and was then compared against an AdamW control that reads the same at three settings (4.8600), while the one
arm at Muon `lr 0.01` reads 4.6152 -- better than every lever arm in the grid. So at that horizon the LR
dominated the levers and this row's direction is only settled by the 700-step pairs above; the 3000-step
version is pending ids 134/136. A lever's worth cannot be read off an arm whose optimiser is mistuned.

### A boundary lever's reach is lr/gamma, not its amplitude (2026-11-28 23:5x) -- new row 1.44

The ternary boundary at `r = |w|/gamma = 0.5` can only be crossed by an update of relative size at least the
distance to it, and an optimiser's relative update size is

    eps_r(t) = lr(t) / gamma,          reach(t) = eps_r(t) * (1 + a)

so the reach of any per-weight boundary mask is a property of the LEARNING RATE, and an amplitude can only
trade against it. Measured on `ck.pt-090000.pt` (mean row gamma 0.04296) with `trainer/loop.py::lr_at`:

    step   100 : eps_r 0.0349, reach 0.0674, churn share 0.0726 -> 0.1309 (1.80x)
    step  3000 : eps_r 0.0035, reach 0.0067, churn share 0.0078 -> 0.0149 (1.92x)

Three corollaries, each falsifiable and each measured or queued:

1. A pinned amplitude does NOT over-pump settled weights late: at step 3000 its reach (0.0067 r-units) is 7x
   shorter than the band (s = 0.05) and 4x shorter than the typical distance to the cliff (~0.025). It becomes
   irrelevant, not harmful. Any "late churn" story must produce a reach, and this one has the wrong sign.
2. Amplification energy is mostly leak (0.866 at s = 0.05 on the real weights, rising to 0.957 at s = 0.5)
   because the Gaussian has tails and most mass sits at r > 0.6; the leak is inert for the same reason as (1).
3. Therefore the schedule that follows from the physics is `a(t) = reach/(eps_r(t)) - 1`, i.e. amplitude RISES
   as the cosine decays (`--step-mask-reach`), the exact opposite of an anneal. Its own limit: the reach target
   0.035 needs a > a_max = 0.98 by step ~1000, so the mode clips at the ceiling and the fixture arm id 90 will
   say whether the constant-reach idea or the early-booster idea is the true reading.

Scope: `eps_r` is the Adam-style per-element step `lr`; Muon's per-element step is of the same order
(`|dW|_F ~ lr sqrt(d)`, `sqrt(n) = sqrt(d) sqrt(d)` entries), so the reach argument transfers to both
optimisers, which is why the step-side mask pays under both (row 1.43) and the gradient-side one only under
AdamW.

### Scope limit: a per-weight STE sandbox cannot rank boundary controllers (2026-11-29 00:3x) -- new row 1.45

`bench/flip_law.py` runs the master-weight dynamics in isolation, `g = (q-t) + sigma*n`, with an error floor
from a per-step target conflict. It reproduces the geometry (a mask only acts inside its reach) and it
reproduces the suppressor share (`1-a` on 93% of the weights at a = 0.9315), but it does NOT reproduce the
Adam-side ordering: the sandbox prefers the STEP side (-73.9% vs +2.2% at a = 0.9315) while the trainer measures
the GRADIENT side (-0.1328 vs +0.0014 null, 2x2 of law 1.43). A separable model has no cross-weight coupling,
and the coupled term is where the lever pays, so:

1. A controller may NOT be declared better from this sandbox. It answers "is this schedule self-consistent",
   never "is it worth nats". Ranking stays with the trainer (seed sd 0.0107).
2. What the sandbox may hand over is the geometry: `reach(t) = eps_r(t)(1+a)`, amplitude only pays where
   `reach` covers the code spacing, and the shipped multiplier is mostly a suppressor of far-from-threshold
   updates.
3. The schedule that follows from (2) alone is `a(t) = A*lr(t)/lr_peak` -- no horizon, no target, fades exactly
   where the reach dies. Landed as `--step-mask-follow` (arm id 93).
### Nats per GPU-hour is the only comparable unit, and data is 15-44x more expensive than a lever (2026-11-29 00:4x) -- new row 1.46

    worth(lever) = (g_step + b*ln r) / hours        (law 1.29 with b = 0.542, hours = the arm's own wall clock)
    worth(tokens) = -a*b*D^(-b-1) * (D/hours)       (law 1.40: a 2.4417, b 0.1514, D in millions)

At D = 387M and 12.0 h per epoch the token term is 0.0125 nats per GPU-hour. The measured levers land
between 0.0656 and 0.5445, i.e. 15x to 44x that, which is why the recipe order in this project is levers
first and horizon second -- and why a lever that costs 2x a step (Muon, r = 1.348, -0.2177 at equal wall
clock) still beats everything except the mask it composes with.

Valid while the token curve is in its fitted range (20.5M-205M fitted, 387M is one extrapolation of 0.5 seed
sd) and while the levers are measured at 700-1332 steps. Both limits are priced by the tool
(`bench/alloc.py`), which refuses to print an end-state number.
### The ternary row scale is co-adapted with the codes; weight-MSE optimality is not loss optimality (2026-11-29 01:0x) -- new row 1.47

    gamma_mean = mean|w| per row                       (trainer/q158.py::quantize_ternary, what QAT trains under)
    gamma_ls   = <w, q> / <q, q> per row, codes fixed  (exact least-squares scale for those codes)
    L(gamma_mean) = 1.53517, L(gamma_ls) = 3.45434     (ck.pt-090000.pt, held-out data/shards_valid, CPU)

Least squares is the exact minimiser of the per-row weight error and it makes the model 1.92 nats worse,
because with the codes held fixed a row's gamma multiplies that row's entire contribution and the trained
network is balanced against exactly the gamma QAT gave it. The loss in the scale is a quadratic well:

    gamma x 0.96 / 0.98 / 0.99 / 1.01 / 1.02 / 1.04 -> +0.0177 / +0.0044 / +0.0013 / +0.0004 / +0.0022 / +0.0100

curvature k ~ 9 per unit^2, so the scale tolerates about +-3.4% before it reaches the 0.0107 seed floor and
is already at its minimum at 1.0 (1.01 is 0.0004 worse). Corollary, and the reason this row exists:
`bench/quant_axes.py`'s relMSE ranking (mean 0.3394 -> row-LS 0.2436 -> ...) is NOT a nats ranking, and no
export-time refit of the quantiser scale may be shipped. Tool: `bench/quant_scale.py --valid data/shards_valid`,
tests `tests/test_quant_scale.py`.

## 1.46  A post-hoc repair cannot be paid in ternary codes: the fitted correction reaches 0.02 of one code step

The low-rank patch (`bench/patch_delta.py`) buys nats on the shipped form. To know whether those nats need
its float bytes at all, the patch was folded into the codes: `new = clip(rint((gamma*code + D)/gamma), -1, 1)`,
then rewritten as 2-bit lanes and scored on the same 32 held-out batches (`bench/code_rewrite.py`).

    patch reach in code steps, over all 25,165,824 ternary codes: mean 0.020  median 0.013  p99 0.102  max 1.012
    codes with reach > 0.5 step (a flip is even possible): 0.000%
    codes rewritten: 38 of 25,165,824 (0.00%) -> file size unchanged, nats 1.4143 vs 1.4143 for the unpatched file

So the correction lives entirely inside the half-step that no code can express: it is a *sub-quantisation*
lever. A flip list would carry 114 bytes and buy nothing, while the same gain costs 0.125 MiB of int8
factors. Mechanism: a ternary code's value is fixed, so the only code-space repair that exists is a flip,
and a flip moves the weight by a full code step (gamma_r) - 50x the reach the fitter uses. Corollary: the
nine previous post-hoc code-space attempts could not have worked, and code-space repair needs a dead-zone
or threshold change, i.e. a retrain, not a post-hoc pass.

### 1.46b  Reach is not a price: the free per-row scale moves as far as the paid patch, and buys more

Same checkpoint, same 32 held-out batches, two post-hoc axes measured in the same unit - the fraction of one
code step each one moves a weight:

    per-row scale refit (0 bytes)  mean |dgamma/gamma| 0.0206 (median 0.0181, p99 0.0500 = the fitter's clamp)  ->  -0.0082 nats
    rank-2 low-rank patch (0.125 MiB)  mean |D|/gamma  0.0203 (max 1.0119)                                        ->  -0.0052 nats

So the two axes move the weights by the SAME fraction of a code step, and the free one buys 1.6x more. Reach
therefore prices nothing on its own - what a byte costs is the DIRECTION, not the distance. Ranked by bytes:

    scale axis       infinite nats/MiB (costs 0 bytes, buys 0.0082)
    patch axis       0.042 nats/MiB  (0.0052 nats for 0.125 MiB)
    emb 8 -> 4 bits  -0.0056 nats/MiB (spends 0.0120 nats to save 2.14 MiB, `bench/quant_damage.py`)

which is the one quantitative statement the ship decision needs: **buying nats with patch bytes is 7.5x
cheaper per MiB than buying MiBs by shrinking the embedding**, so at equal quality the bigger, patched file
wins and at equal bytes the free scale refit wins. What is already closed is the third axis: no post-hoc
change can cross a code boundary (`bench/code_rewrite.py`, 38 flips of 25,165,824), so every post-hoc gain in
this repo lives inside a 2% shell around each code.

### 1.46c  The patch gain is a hump in reach, not a power law: it peaks near 0.04 code steps and collapses by 0.09

Five post-hoc repair arms on the same Kaggle hero embed, all fitted from `artifacts/kaggle_hero_v32_scales.npz`
(baseline 1.4143 nats at 32 held-out batches), measured reach = mean |patch| / gamma in code steps
(`bench/repair_reach.py`):

    arm                     reach    nats     gain
    rank 1, 120 steps      0.0135   1.4104   +0.0039
    rank 2, 120 steps      0.0203   1.4091   +0.0052
    rank 4, 120 steps      0.0284   1.4084   +0.0059
    rank 2, 400 steps      0.0404   1.4038   +0.0105   <- best
    rank 2, 400 steps lr 6e-3  0.0894   1.4186   -0.0043   <- worse than no patch at all

So `gain = 0.142 reach^0.85` (the fit over the first four arms, 3x reach span) is only the RISING side of a
hump. Pushed to reach 0.0894 - 2.2x further, still only a twelfth of one code step, the fit predicts +0.011 and
the measurement returns -0.004: the correction has started to fit the evaluation batches' noise instead of the
model. Practical law: **spend patch capacity until reach ~ 0.04 code steps, then stop**; the safety margin that
matters is not "stay below half a code step" (1.46) but "stay below a tenth of one", because the useful
correction is a sub-quantisation nudge and the harmful one is a per-batch memorisation, and both are small.
## 1.47  An optimiser's advantage is front-loaded in steps: Muon is worth -0.07 early and 0 by 60k

Measured on one pair of 60,000-step micro runs (`logs/sched/train-id51-*`, `train-id52-*`), same schedule,
same data, `--qat acts`:

    step   10k     18k     28k     48k     60k
    gap   +0.031  -0.059  -0.023  +0.012  -0.0035

With the earlier short-horizon numbers (micro 1,332 steps -0.070, small -0.2733, reference 1,332 -0.3796) the
shape is a decaying front-load, not a constant offset: the optimiser that descends faster early converges to
the SAME place, so at equal wall clock and long horizon the exchange law (1.29) prices Muon's edge at the cost
of its 1.3x step time and it loses. Corollary used throughout the plan: a lever must be measured at the
horizon it will be shipped at - anything measured at 700-3,000 steps is an upper bound, and the only lever
so far shown to be horizon-long is GCtrl (still unmeasured past 3,000; id 137 runs it to 60k).

Priced through law 1.29 at this horizon: Muon takes 6,935.7 s against AdamW's 5,925.8 s (r = 1.170), so its
equal-wall-clock value is `-0.0035 + 0.572 ln 1.170 = +0.086` nats - i.e. at 60k micro steps the spectral
optimiser is a LOSS of about 0.09 nats per equal second, and the 1,332-step measurement (-0.070) is the
opposite sign for the same pair of optimisers. A lever whose sign flips with horizon is not a recipe.

## 1.48  The embedding has no cheap low-rank tail, so 8-bit codes are already its cheapest form

The artifact's bytes are dominated by the embedding: 8,192 x 512 = 4.19M parameters stored as 8-bit codes
with one scale per row = **4.00 MiB of 10.72 MiB raw**. A factorised embedding (`A@B` in fp16) would be
smaller above rank ~300, so the question is whether the trained embedding is compressible in rank at all.

Row-normalised spectrum (divide each row by its own max, one SVD of the v32 hero's embedding):

    rank        32     64    128    192    256    384    448    512
    energy   0.321  0.472  0.637  0.740  0.819  0.933  0.973  1.000

Measured cost of truncation in nats (same model, in memory, `bench/emb_rank.py`, 4 held-out batches):

    rank        64     128    192    256
    nats     +4.470  +3.074  +1.846  +0.934

VERDICT: **closed negative.** Even rank 256 - half the rank, 4.47 MiB as fp16 factors, i.e. MORE bytes than
the codes it would replace - costs +0.93 nats. The tail is heavy because a row-normalised random 8,192 x 512
matrix already carries r/512 of its energy at rank r, and this embedding is only ~5x above that at r=32
(0.321 vs 0.0625): real structure, but no compressible tail. Per-row 8-bit codes (0.79 B/param, gamma free)
sit on the efficient frontier for this matrix, and the only lever left on the byte side is bit depth, priced
in 1.24 (emb 4 bits +0.0127, 3 bits +0.0759, 2 bits +2.9009).

## 1.49  An artifact file is 0.835 x its raw arrays: zlib saves 16-20% and never more

Five artifacts of the same model family, raw = sum of array nbytes, file = bytes on disk:

    model_ref_codes.npz (shipped)      raw  9.08 MiB   file 7.45 MiB   ratio 0.820
    kaggle_hero_v32_scales.npz         raw 10.47        file 8.86        ratio 0.846
    kaggle_hero_v32_scales_emb4.npz    raw  8.47        file 6.81        ratio 0.804
    kaggle_hero_v32_r4.npz             raw 10.72        file 9.11        ratio 0.850
    kaggle_hero_v32_r2_s400.npz        raw 10.60        file 9.00        ratio 0.849

file = 0.835 * raw with a spread of +-0.025, and the spread is largest where the arrays are pure codes: the
2-bit weight codes and the 8-bit embedding codes are near-random, so after a code-aware packing (`bitcos`,
base-3 in `bench/trit_pack.py`) there is nothing left for a general compressor to find. Practical consequence
for sizing a ship: budget 0.835 * raw and do not expect a second packing pass to help; the only real byte
levers are emb bit depth (0.0063 nats/MiB, 1.46b) and the patch rank (0.27 MiB per rank-2 factors).

## 1.50  Muon trades the floor for speed: same horizon, worse asymptote (+0.27 nats) and a slower exponent

The two 60,000-step micro runs of 1.47 were fitted with the reference-rung shape `nats(D) = A + B D^-b`,
`b = 0.1514` held at its reference value (`bench/train_once.py`), D in millions of tokens, on 25 points
between 10k and 60k steps:

    run              A (floor)   B (decay)   rms      predicted 2x tokens
    id51 AdamW        4.080       1.082      0.021    -0.044
    id52 Muon         4.325       0.570      0.017    -0.026

The ordering of both parameters is stable under refitting on the first 10, 15 and 20 points (A_Muon - A_AdamW
= +0.29 / +0.25 / +0.28; B_Muon/B_AdamW = 0.63 / 0.64 / 0.56), so the reading is not a fit artefact of the
window: **Muon descends faster early into a higher floor**. That is the mechanism behind 1.47 - a front-loaded
gain whose asymptote is +0.27 nats worse, so it must vanish at any horizon long enough for the floor to bind,
and it explains why the sign flips between 1,332 steps (-0.070) and 60,000 (-0.0035, then +0.086 at equal
wall clock).

Caveats that keep this a micro-rung statement: one seed per arm, 25 points, fits with rms 0.02 against a
0.0107 seed floor, and the exponent borrowed from the reference rung (fitting A, B and b together on this
window is degenerate - two runs of the same length returned b = 1.49 and 1.93, which is the fit telling you
the window cannot see the exponent).

## 1.51  At equal wall clock a per-weight lever outbids the optimiser swap by ~6x

Reference rung, 3000 steps from init, one AdamW control at 446 ms/step (val 4.8600), `b = 0.572`:

    arm                 delta (equal steps)   r       priced at equal wall clock
    AdamW + GCtrl16          -0.2227         1.043          -0.1986
    Muon lr 0.01             -0.2448         1.336          -0.0788
    Muon lr 0.02             -0.2410         1.439          -0.0337

Muon's equal-step gain is the larger number and the smaller buy: a spectral normalisation taxes every step by
34-44%, and law 1.29 charges exactly that (0.572 * ln r = 0.166-0.207 nats) back. A per-weight lever changes one
multiply inside the step it already does (r = 1.04-1.05, a 1-2% tax) so its equal-step gain survives pricing
almost intact. Ordering law: **within one optimiser, buy the lever with the smallest r that still moves the
gradient; across optimisers, prefer the one that does not add kernels.** The Muon LR ladder is flat by 0.01
(4.6152 / 4.6208 / 4.6190 for 0.01 / 0.015 / 0.02, seed floor 0.0107), so this is the saturated comparison,
not an untuned one.

## 1.52  A mass controller's gain is the time it spends ABOVE its own equilibrium mass; below it, it charges churn

The closed-loop controller (1.20) holds `G` fixed by moving `a` as the bump mass `p` drifts. Four measured
`p` traces give the equilibrium `p_inf = 0.0483 * G^-0.87` (0.00433 at `G = 16`), and `p(t)` reaches it
exponentially. Take a controller at `G = 16` far past the horizons it was priced at (micro rung, wt2,
60,000 steps, 1 seed, `--qat acts`, 4 eval batches, `movement = val(GCtrl16) - val(AdamW)`):

| step | AdamW `4.5788` | GCtrl16 `4.7228` | movement | returned `p` |
|---:|---:|---:|---:|---:|
| 4,000 | 5.2983 | 4.9543 | **-0.344** | 0.0520 |
| 8,000 | 4.8127 | 4.7700 | -0.043 | 0.0036 |
| 14,000 | 4.7032 | 4.6579 | -0.045 | 0.0037 |
| 20,000 | 4.6477 | 4.6124 | -0.035 | 0.0040 |
| 34,000 | 4.6017 | 4.5396 | **-0.062** | 0.0045 |
| 38,000 | 4.5668 | 4.6049 | +0.038 | 0.0046 |
| 46,000 | 4.5636 | 4.6282 | +0.065 | 0.0049 |
| 60,000 | 4.5788 | 4.7228 | **+0.144** | 0.0058 |

The sign flips between 34k and 38k, where the returned mass sits at 0.0045 against the equilibrium 0.0043.
The mechanism is arithmetic, not mysterious: holding `G` while `p -> 0` is only possible with `a -> 1`, so
the few weights left near the threshold get a relative step `(1+a)/(1-a) ~ 17x` whatever population remains.
While that population is being *formed* (early training, `p` above equilibrium) the amplification steers it;
once it is settled it can only be flipped, so the same multiplier converts into code churn and the held-out
loss climbs, at a rate that grows with the remaining horizon (+0.098 over the last 16k steps here).

Two consequences, both testable:

1. Any controller that holds a target multiplier is a **finite-horizon** lever. Its worth is the integral of
   `(p(t) - p_inf)` while that is positive, and it charges churn afterwards. A 700-step or 3,000-step price
   (`docs/MEASURED.md`, -0.1498 / -0.2227) is therefore a price for the part of the curve before the
   crossing, not for training.
2. The switch-off is measurable rather than scheduled: stop the bump when the live mass reaches its own
   equilibrium. `trainer/gctrl.py::GCtrl(off=...)` does that, and `--g-ctrl-off R` exposes it. Predicted
   outcome at micro/60k: the -0.062 that the controller is worth at 34k survives to 60k instead of
   inverting to +0.144.

Falsifier: an arm with `--g-ctrl 16 --g-ctrl-off 1.2` that lands near -0.05 rather than near +0.14. If it
lands between the two, the crossing is softer than a step and the rule is a rate, not a switch.

**Open-loop corollary (2026-11-30, id 145).** The controller does not need the measurement, only the schedule:
`a(t)` from `p(t) = p_inf + (p0 - p_inf) exp(-rate t)` with the state's own fitted rate gives **4.6547**
against 4.6373 for the closed loop and 4.8600 for no controller at reference init-3000, i.e. **-0.2053 of the
closed loop's -0.2227 (92.2%)** for a step counter in place of a per-step bump-mass evaluation. The schedule
inherits every property of the law above, including its failure below `p_inf`, so a schedule is only as good
as the rate it was fitted at.

## 1.53  Ternary checkpoints cannot be souped, and the averaging rule fails by destroying the dead zone

Model soup averages the weights of runs that share an initialisation. After ternary quantisation a weight
does not exist as a number, it exists as a code times a row scale, so there are two candidate rules and
both were measured (three checkpoints of one run, steps 20000/22000/26000, wt2, 32 held-out batches =
131,072 tokens, `bench/code_soup.py`, `logs/code_soup.log`, `logs/score_soup.log`):

| artifact | nats | +-se | MiB | zero share |
|---|---:|---:|---:|---:|
| last checkpoint alone (control) | **1.9233** | 0.0232 | 8.85 | 0.3441 |
| per-element majority code | 3.1688 | 0.0392 | 8.50 | 0.1549 |
| average the values, re-quantise | 6.3349 | 0.0225 | 8.61 | 0.1860 |

So soup is not "invalid and neutral" here: the fp32 rule is **4.4 nats worse than the checkpoint it
averages**, and the majority rule still loses 1.25.

The mechanism is measurable in one matrix and it is the dead zone, not the noise. The three checkpoints
agree on the sign of 75.7% of codes, so a third of the entries cancel: their average is `gamma_old/3`,
against `gamma_old` where they agree. Re-quantisation then rescales by the row mean, which FALLS to 0.62 of
the old scale (`blocks.0.qkv.weight`: 0.0974 -> 0.0604), and a cancelled entry at `0.33 gamma_old` is now
`0.55 gamma_new`, just above the 0.5 rounding threshold. Every disagreeing zero therefore becomes an active
+-1 code: the zero share collapses 0.3441 -> 0.1904 in that matrix (0.3506 -> 0.1510 in `blocks.1.w2`).
A ternary zero means "inside this row's dead zone"; averaging dequantised values manufactures active codes
that no run ever trained, which is why the loss explodes instead of averaging out.

Consequence for repair: a lever that adds a real value keeps the codes it found, a lever that rewrites codes
must not average them. Code-space repair is a selection problem (which elements to flip), never an average.

## 1.54  The STE gradient cannot rank code flips: its top 4,000 picks cost +5.9 nats and it predicted -72.9

The obvious way to spend a few bytes on a ternary artifact is to flip codes: store WHICH elements flip
(about 4 B each) instead of a continuous delta (0.13 MiB for a rank-2 patch). Selection by the straight
through gradient is the cheapest rule available, so it was measured against the control it means to beat
(`artifacts/kaggle_hero_v35_scales.npz`, 1.3661 nats at 32 held-out batches; `bench/code_flip.py`):

| flips stored | predicted reduction | measured nats | delta |
|---:|---:|---:|---:|
| 4,000 (0.016% of codes) | -72.94 | 7.2659 | **+5.90** |
| 16,000 | -186.47 | 9.1730 | +7.81 |
| 64,000 | -450.47 | 11.5201 | +10.15 |
| 256,000 (1.0%) | -1,014.01 | 15.9460 | +14.58 |

The first-order model predicts a 73-nat reduction and delivers a 5.9-nat loss, off by 79 nats with the sign
inverted, and the damage is monotone in the number of flips. The file was checked to be faithful: exactly
4,000 codes differ, all sign flips, gamma untouched (max |gamma diff| 0.0), so this is the physics of the
artifact and not a packing bug.

The ranking is monotone in damage, and both ends of it were measured at 4,000 flips:

| how the 4,000 flips were chosen | nats | delta vs base |
|---|---:|---:|
| largest `|grad * dw|` (the STE ranking) | 7.2659 | **+5.90** |
| random | 1.3672 | +0.0011 |
| smallest `|grad * dw|` | 1.3704 | +0.0043 |

Both the random and the inverse selections are free, so `|grad * dw|` is a DAMAGE METER, not a repair
meter: the model's sensitivity to a code flip is exactly what the gradient magnitude reports, and a repair
rule must run away from it, not toward it.

**The control that names the cause:** 4,000 sign flips chosen at RANDOM cost **+0.0011** nats
(`artifacts/rand35_k4000.npz`, 1.3672, inside the +-0.0206 seed band). The artifact does not mind 4,000
flips at all. So the +5.90 is not the flip budget, it is the RANKING: the STE gradient's largest entries are
the codes the model most depends on, and it calls them the ones to flip. The ranking is anti-correlated with
repair value, which is a stronger statement than "the gradient is noisy".

Why the linear term is meaningless here: a code IS the quantiser's decision, and the STE gradient is the
gradient of a function that is locally CONSTANT in that direction. `|grad * dw|` is large exactly for the
codes that carry the most signal (a gamma-sized jump on a high-gradient element), so the top of the ranking
is the tail where curvature, not slope, sets the change. 4,000 flips is 0.016% of 25,165,824 codes and still
costs 4.3x the whole rank-2 patch gain, which is the practical statement: **a code flip is not a small
perturbation.**

Consequence for repair: code-space repair can only be driven by MEASURED acceptance (propose a group, score
it, keep it only if the held-out loss falls), never by a gradient ranking. The continuous delta remains the
only lever whose sign the gradient gets right, which is why `bench/patch_delta.py` pays and this does not.

## 1.55  A parameter-free position bias is worth more than any optimiser or quantisation lever measured here, and the win is not an init prior

`bench.method_screen` at the reference rung, from scratch, two seeds, held-out wt2, 1,332 steps and then
3,000 steps (MEASURED 2026-11-30 05:1x / 12:0x; `logs/sched/method_screen-id141-*.log`,
`logs/sched/method_screen-id148-*.log`):

| arm | 1,332 steps | 3,000 steps |
|---|---:|---:|
| learned `pos.weight` (512x512, int8 at ship) | 5.2278 | 4.8124 |
| RoPE (no table) | -0.2892 | not run |
| ALiBi (no table) | **-0.3653** | **-0.2819** (se 0.0131) |

A 20-step probe at the micro rung with identical seeds separates the two possible mechanisms: at step 1 all
three arms read the same val within noise (table 8.9932, RoPE 8.9961, ALiBi 8.9993, `logs/alibi_init_probe.log`).
So the lever is NOT an inductive-bias-at-initialisation effect; the gap is produced during training, which
means it is about what the position table costs to FIT, not what it can represent.

Prediction that follows, and is falsifiable: if the table is merely slow to fit, its deficit must SHRINK as
the horizon lengthens (the table catches up), so at 60,000 micro steps the gap should be well under -0.28.
Id 150 measures that. The corollary for the artifact is direct: ALiBi deletes `pos.weight` (0.25 MiB int8,
the only non-ternary tensor besides the embedding) and buys nats at the same time, so the shipped artifact
and the wasm kernel both get smaller and better if the long-horizon check holds.

### 1.56 A position table is a fitting cost, not a representation limit

The ALiBi row above separates two arms that are both table-free and one that is not, at the same seeds,
rung and corpus. Their ordering is the law rather than a detail: **the table-free encodings carry the bulk of
the gain (RoPE -0.2892 of ALiBi's -0.3653 at 1,332 steps, i.e. 79%), and the bias SHAPE adds the remaining
0.0761**. So the lever is dominated by *not having 262,144 parameters whose only signal is position*, and only
secondarily by the geometric decay ALiBi adds on top.

Three consequences, each checkable:

- **It cannot be an initialisation prior.** Step-1 val ties all three arms (8.9932 / 8.9961 / 8.9993), so the
  advantage is created by training. A table that starts at zero must discover 512 rows of positional
  addressing from the same 512-token windows the rest of the network is learning from; a slope costs 0
  parameters and is correct at step 0.
- **It should decay with horizon, unlike every other lever we own.** Lever gaps decay because a lever's
  displacement of the weights settles (MATH 1.22); a fitting cost decays because the fit completes. Both
  point the same way and neither predicts a decay to zero: -0.2819 at 3,000 steps already shows the 1,332-step
  -0.3653 shrinking, so the mechanism has a visible direction. Id 150 (micro, 60k) fits the rate.
- **The gap has a pre-registered value at the ship horizon.** Two measured points (1,332 steps -0.3653, 3,000
  steps -0.2819, same rung, same corpus, same seeds) fit `gap(s) = 0.4831 s^-0.3192`, which predicts
  **-0.0937 at 94,545 steps and -0.0751 at 189,090**. This is a two-point fit, so treat it as an order of
  magnitude, but it makes the Kaggle run falsifiable: an alibi hero that lands better than 0.06 nats worse
  than predicted refutes the fitting-cost model, and one that lands near zero refutes the mechanism.
- **The bytes fall by exactly the table.** `ctx*d + 4*ctx` bytes = 262,144 + 2,048 = 258 KiB on the reference
  rung, -3.7% of the shipped 6.826 MiB file, with no other change. Measured on the binary:
  `tests/test_wasm_export.py::test_an_alibi_artifact_exports_without_a_position_table` asserts the size
  difference is exactly that.
