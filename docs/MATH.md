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
| 0.27 | The ternary boundary is one hump in one scalar, `G = (1+a)/(1+a(2p-1))` over bump coordinate fraction p and amplitude a: three 700-step tables land on one curve in G with an optimum at G 11-16 and a cliff above ~21. Near the optimum one scalar orders the arms to 0.0165 (2x the seed gap); at fixed G far from it the spread reaches 0.05 | measured | `bench/qat_guard.py::boundary_gain`, `bench/gain_curve.py` | an ordering, not a law: quote the ordering, and never extrapolate the corner (a=1.0 costs +0.204) |

| 0.28 | Muon's chain costs counted MACs and nothing else: per iteration `2 r^2 c + r^3` per weight (rows <= cols), so five iterations are 7.2% of a training step at the micro rung, 13.9% at small and 20.6% at reference (`6 * params * batch * seq`) | counted | `bench/muon_cost.py` | the predicted 20.6% matches the +23% step time measured for Muon v1, so fusion and batching save launches and no MACs; a four-step refit is 16.5% |
| 0.29 | The boundary threshold mass grows linearly in step count: `p(s=0.05) = 0.05946 + 3.863e-7 t` over 0-85k steps (rms 0.0032, max 0.0070), better than sqrt (0.0049/0.0115), log (0.0089/0.0206) and power (0.0087/0.0211) | measured | `bench/p_drift.py` | it walks `G` down 7% over 90k at a=0.5 and 31% at a=0.9315, which is why an aggressive amplitude leaves its optimum band by itself and `a=0.95` diverges on TinyStories reference |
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
| 1.17 | Muon's orthogonalisation is a scalar polynomial map per singular value, `f(s) = a s + b s^3 + c s^5`, so its quality is a function of the coefficient TRIPLE and the STEP COUNT together (stock five-step band 0.318 saturates at four steps; a four-step refit reaches 0.121). Measurable with no GPU. |
