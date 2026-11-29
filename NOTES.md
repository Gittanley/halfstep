# Notes
Goal: integer+hybrid LLM training on 4 GB GTX 1650 SUPER.
Plan: docs/superpowers/plans/2026-11-19-bitnet-integer-training.md
State: int GEMMs bit-exact at 4.13/3.75/3.42 T-MAC/s (fwd/dX/dW). Stacked integer MLP trains on real
shards. Float wgrad kernel verified. 159 tests, lint clean.
- trainer/intlayer.py: wgrad must be FLOAT (hybrid split). Integer wgrad measured 1.44 loss worse.
  dw_mode="float" is the default.
- trainer/csrc/hybrid_sched.cu: machine ceiling 13.1 T-MAC/s. "18.6 T-ops/s" mixes fp16 FLOPs with
  int MACs. Co-residency adds +0.5% ops.
- trainer/csrc/gemm_dw_f32.cu: float wgrad 0.98 T-MAC/s. torch fp32 also 0.94. Verified 1.2e-05.
- Real GEMMs overlap only 1.06x on two streams. The 1.8x synthetic number needed half-occupancy caps.
- Step cost measured: float wgrad 51.3 us -> 5.43 h/epoch. All-integer 26.9 us -> 2.85 h (rejected).
- Recipe A/B (Y7): with warmup+clip+mid-decay, best gap int-vs-float is +3.11 loss (7.69 vs 4.58),
  WIDER than the flat-schedule +1.44. Integer wgrad is rejected with a wider margin, not a narrower one.
- Integer peak LR moved from 1e-3 (flat) to 3e-2 (schedule). Y3's 'narrow band' was the missing schedule.
- trainer/csrc/inttrain.cu + trainer/intdev.py: handle API. Forward 16.7 -> 1.96 ms, backward 40.6 -> 5.57 ms,
  bit-exact. Step 178 -> 99.9 ms (5,123 tok/s).
- Remaining step cost: numpy AdamW + weight re-upload 60.5 ms, host softmax 29.5 ms. GEMMs are 10 ms.
- Device chain (intchain.cu, devmlp.py): whole step resident. 5.56 ms/step at d=512, 2 hidden, vocab 8192
  = 1.29 T-MAC/s, vs torch fp32 0.82 -> integer is 1.57x FASTER at rung-like shapes. Toy shape still loses.
- Optimiser (AdamW + 2 ternary repacks) is now 1.82 ms of 5.56; GEMM floor is 1.76 ms.
- QAT SCREEN 2 (H9, 3 arms x 4 seeds, one run): int8 ACTIVATION quantisation on top of ternary costs
  +0.0013 (se 0.0060) - nothing. So the integer prototype's +1.44 was neither weights nor activations;
  the remaining candidate is its own configuration (one flat lr 1e-3, no warmup/decay/clip, host
  optimiser). INTEGER WGRAD WAS REJECTED ON A GAP THAT DOES NOT REPRODUCE, and it is the FASTER variant
  (4.68 vs 6.15 ms/step, 1.86x vs 1.42x torch). CORRECTION: an earlier note said the rejection held
  "because it is also slower" - the opposite is true; the float split was adopted on quality alone and
  pays ~30% step time. PARKED: the device MLP has no tokeniser/shards/embedding/sequence, so it cannot
  measure LM quality; deciding needs the full trainer (attention+embedding+shard reader+held-out eval).
  Default stays float wgrad as the conservative choice, NOT because of the withdrawn +1.44.
- QAT SCREEN (micro, 1200 steps, 2.4M tokens/arm, 6 seeds, paired): ternary weights alone cost
  +0.019 (median +0.031), 0.9 standard errors from zero, 95% bound +0.064. That is 40-150x smaller than
  the +1.44/+3.11 integer-path gaps, so those were NOT caused by ternarising weights. Next suspect:
  int8 ACTIVATION quantisation (torch arm keeps activations fp32).
  Ternary seed spread 0.021 vs fp32 0.135 (one fp32 seed diverged to 3.38).
  codes_agreement is a tautology (1.000 by construction); use code_change_rate between snapshots -
  31%/100 steps early, 0.1%/50 steps after decay.
- 44% ternary weight error is NOT a bug: measured floor with optimal alpha is 38-42% (int8 1.2%). Metric
  is sum|err|/sum|w|, not zero-inflated. Learned per-channel alpha implemented (il_apply_gamma) but
  measured no gain over mean|w| at 40 steps (44.8% vs 44.4%), default off.
- Mixed precision priced: first layer fp16 +7% size, head fp16 +110% (head is 14% of params).
- STORE: fp16 is the default export (0.02% weight error, 2.0x smaller than fp32). Ternary is opt-in:
  0.258 bytes/param, 15.5x smaller, but 42.2% weight error, and that error does NOT fall with training
  (44.7% at step 0 -> 42.2% at step 200). trainer/export.py + tests; verify() proves the round trip.
- wgrad fp32 kernel: 8x8 tile, 1.030 T-MAC/s vs 0.954 for 4x4, bit-identical. Adopted: step 6.5-6.6 ms,
  1.40-1.47x torch.
- FULL SHARDS BUILT: 387,251,010 tokens, 4 shards, 774.5 MB, 0.2392 tok/byte, decodes to real text.
  Epoch = 10.44 h on this GPU (was quoted 10.3 from the stale 381.1M figure). CAVEAT: the recorded
  deduped corpus (1,593,992,088 B) is 1.55% smaller than the file on disk (1,618,649,765 B) and the
  dedup log was not kept, so the difference is unattributed. Shard build is authoritative from now on.
  write_shards had to be rewritten to stream (MemoryError on 1.59 GB); chunked==whole pinned by test.
- train.py gained --qat/--eval-shards/--eval-every/--save-every. BUG FOUND: eval/ckpt trigger used
  (step+1)%N while on_step fires at the log interval, so with log_every==eval_every it NEVER fired.
- CORRECTION: the 1.85x was with integer wgrad (rejected on quality). Adopted split (float wgrad) is
  1.35-1.42x vs torch: 6.15 ms/step, 83k tok/s, 1.18 T-MAC/s. Both modes now reported by the bench.
- Faster: transposed codes derived from packed codes (0.552->0.362 ms), staging copies in the chain removed.
  Step 5.56 -> 4.85 ms (median of 3), 1.50 T-MAC/s, 1.85x torch. torch 8.88-9.63 ms.
- Race fixed: q_acts read its own block's global write back for the scale (third time this pattern bit).
  Same seed/data gave 0.029 in one process and 2.827 in another; trace is now bit-identical.
- Next: fuse AdamW+pack, gamma-only refresh (0.00% of codes change per step), fuse dLogits quantise into CE,
  then a faster float wgrad (fp32 now 0.98 T-MAC/s = ~40% of the adopted step; packed fp16 measured
  4.72), then the GEMM (42.7% of the dp4a ceiling).
Dead ends, do not retry:
- co-residency: no extra ops (I8.3), real kernels overlap 1.06x (I8b.2).
- integer wgrad: diverges above lr 1e-3 and trails float by 1.44 loss.
- 2026-11-20 reference run (qat acts, 94545 steps): val 1.4934 at step 90000, then loss and val NaN from
  step 91400. ck.pt-090000.pt is finite in weights and optimiser; onset was sudden, so one non-finite
  intermediate poisoned AdamW. GPU overclock was enabled around that moment and is the leading suspect;
  23 bit-exact GEMM tests pass at stock clocks. Unresolved until a replay from 90000 with
  autograd.set_detect_anomaly settles it.
- trainer/export.py only ever handled the integer device model; save/verify raised AttributeError on a
  torch TinyLM because the tests used a stub with .layers/.head. torch models now export as a half
  state dict. model_ref_fp16.pt from ck.pt-090000.pt: 56.6 MB, 2.001 bytes/param, max abs dev 1.91e-03.
- OC verdict: the resumed run replayed step 91400 (the NaN step) at stock clocks with loss 1.5702 and zero
  NaN over the full 4545 steps, finishing val 1.4888 at step 94000, 8925 tok/s, 34.8 min. Same data order
  and the same LR (val reproduced 1.4937 vs 1.4934 before resuming), so the overclock is the leading cause.
  One clean run is not a general guarantee: keep OC off for long jobs and re-check with the bit-exact suite.
- Stage 1 correction: the fp16 export of fp32 masters is NOT a working model. Held-out loss per arm
  (16 x 8 x 512 valid batches): as-trained ternary w + int8 acts 1.4597 | ternary w + fp32 acts 1.4595
  (activations cost 0.0002) | int8 w per-tensor 7.0447 | int8 per-row 7.0382 | fp16 masters 7.0497.
  Training ran every Linear through ternary_ste, whose gamma damps weight RMS by about a third, and the
  network learned at that scale; un-damped weights overshoot. So the deploy store carries codes+gamma.
- Post-hoc int8 on a ternary-trained model is not a valid comparison of formats: it inherits the scale
  mismatch. Judging int8 needs its own QAT arm, not post-hoc quantisation.
- Shipped artifact: model_ref_codes.npz, 12.68 MB (0.45 bytes/param), reloads into a plain TinyLM at
  val 1.4595. The 5.86 MB whole-model ternary figure was never a working model: the tied embedding
  (4.19M params, 14% of the model) was never quantised in training, so it stays fp16 (8.4 MB of the file).
- fp16 masters cannot be repaired by a cheap gain: ternary-forward RMS / master RMS measured 0.618, so
  training saw weights damped ~1.6x. Best global scale on the Linear weights (alpha 0.6) scores val
  2.2853 against 1.4595 for the ternary codes; per-row normalisation is worse still (7.6362). The masters
  encode a network that was never used in a forward pass - the codes are the model. No repair; ship
  model_ref_codes.npz. Measured with bench/repair_masters.py, Linear weights only (including the tied
  embedding in the sweep reads 2.38 instead of 1.4595, which is how the embedding's role was pinned).
- Batch sweep on the reference rung (median of 3 x 20 steps, per-arm subprocess with a hard timeout):
  batch 8 427.2 ms/step 9,588 tok/s 2,078 MiB | 12 647.7 ms 9,486 tok/s 2,886 MiB | 16 2,637 ms
  3,107 tok/s 3,697 MiB (thrashing) | 20 timeout. No throughput gain from a bigger batch; 8 is already
  optimal, so a 12 h epoch cannot be shortened by batch tuning.
- Ternary embedding QAT (QATEmbedding + apply_qat(embed=True), head uses quantised table): micro rung,
  5 paired seeds, 1200 steps, held-out per seed 2.7287/2.7308/2.7194/2.7393/plus one against
  3.6500/2.9693/3.6775/... -> mean delta +0.547 nats (sd 0.360, se 0.161). Cost is 27x the 0.02 that
  weights cost, for 7.4 MB saved. Confounder: at micro the embedding is 45% of parameters, against 14%
  at reference, so this overstates the price. Not adopted; needs a small-rung check before it is written
  off, and it is the wrong first lever at 12.68 MB shipped.
- Ternary embedding, small rung check (d=384, 6 layers, 800 steps, 3 paired seeds): means 2.8542 vs
  3.2145, paired deltas +0.290/+0.547/+0.244 -> +0.360 (sd 0.163, se 0.094). Cost falls with the
  embedding's parameter share (45% micro -> +0.547, 24% small -> +0.360), so reference (14%) is roughly
  +0.2, still 10x the price of ternary weights for 7.4 MB. Rejected; the 12.68 MB file stands.
- Activation checkpointing (ModelCfg.checkpoint, torch.utils.checkpoint per Block) and rung scaling,
  batch 8, qat acts, 512 ctx, median of 2 x 6 steps:
  reference 29.6M 429.2 ms 9,544 tok/s 2,078 MiB | +checkpoint 565.4 ms 7,244 tok/s 952 MiB (-54% VRAM,
  -24% speed) | reference+checkpoint at batch 16 7,411 tok/s 1,545 MiB, batch 24 7,500 tok/s 2,136 MiB
  (still below plain batch 8) | d=768 66M 857.9 ms 4,775 tok/s 3,137 MiB - fits WITHOUT checkpointing |
  d=768+checkpoint 1,105.8 ms 3,704 tok/s 1,467 MiB | d=1024 118M+checkpoint 2,284 tok/s 2,279 MiB.
  So checkpointing trades 24% speed for half the VRAM and never wins on speed; its use is fitting a
  bigger rung. 66M runs at ~22.5 h/epoch, 118M at ~47 h.
- Corpus is the binding constraint on IQ, not capacity: 29.6M params against 387M tokens is 13 tokens per
  parameter, below the 20 that Chinchilla implies, and val was still falling at the end of the epoch. So a
  bigger rung is the wrong direction for loss at this data size; the honest IQ levers are more unique
  tokens (the corpus is fixed) or another epoch over the same tokens.
- Sequence-length sweep at fixed 4096 tokens/step (reference rung, qat acts, median of 2 x 6 steps):
  ctx128 b32 424.0 ms 9,661 tok/s 2,076 MiB | ctx256 b16 410.7 ms 9,973 tok/s 2,088 MiB | ctx512 b8
  425.2 ms 9,634 tok/s 2,090 MiB | ctx1024 b4 476.8 ms 8,590 tok/s 2,086 MiB. VRAM is flat because
  activations follow total tokens, not shape; ctx256 is 3.5% ahead and ctx1024 11% behind. With batch
  tuning also flat, the config surface is exhausted and speed needs a fused kernel.
- New screening corpora built from the same pipeline (own BPE, trainer/data.py shards):
  data/shards_wt2 = 2,727,674 tokens (WikiText-2 raw, vocab 8192, 0.2494 tok/byte), valid 329,397;
  data/shards_shake = 250,507 tokens (Shakespeare, vocab 8192), valid 30,686. One wt2 epoch at micro
  = 666 steps = ~1 min, so method A/B costs minutes instead of hours.
- Noise floor, wt2 micro 700 steps, same config 5 seeds: 5.8366 5.3828 5.3947 5.3947 5.4088 -> sd 0.198,
  but four seeds sit within 0.026: the spread is one startup-luck outlier. Paired-arm diff sd measures
  0.164-0.200, so the 2-sigma gate here is ~0.15, not the 0.34 of TinyStories micro.
- Training-method A/B (wt2 micro, 700 steps ~1 epoch, 5 paired seeds, ternary+int8, base = AdamW
  lr 3e-3 wd 0.1 clip 1.0): lion at AdamW LR +1.2553 (sd 0.082) | lion at LR/5 +0.5799 (sd 0.164) |
  lion at LR/10 +0.3955 (sd 0.191) | SGD untested | lr_half (1.5e-3) -0.0524 (sd 0.171) | lr2x (6e-3)
  +0.4098 (sd 0.200). Lion loses at every LR tried and its spread is tiny, so it is not LR mistuning
  alone; 700 steps is 1 epoch and sign methods usually pay off at longer horizons, hence the 3-epoch retest.
- Optimiser A/B, wt2 micro, 2100 steps (3 epochs), 3 paired seeds: AdamW 4.9673 | lion lr/10 5.2398
  (+0.2725, sd 0.159 - per-seed gaps +0.089/+0.369/+0.359) | sgd+momentum 7.1916 (+2.2242). Retraction:
  the mid-run read that lion "closed the gap on seed 0" (+0.089) was one seed; at 3 seeds the gap is
  +0.27, inside noise of the +0.40 measured at 1 epoch, so the sign-method-needs-horizon hypothesis is
  NOT supported. Lion never wins and is also slower (38.4k vs 42k tok/s). AdamW stands.
- Repetition is a real lever on a small corpus: AdamW 1 epoch 5.4861 -> 3 epochs 4.9673 (-0.52 nats).
  Against TinyStories' epoch-2 estimate of ~-0.01, so repetition pays only where the corpus is far
  smaller than the model's appetite. Left to test: weight decay (0 / 0.1 / 0.3) and clip on the same gate.
- Killed the weight-decay sweep (base/wd0/wd0.3, 2100 steps): paired sd 0.16-0.20 means n=3 resolves
  ~0.2 nats and wd is a <0.05 effect, so it could only return a null. Rule added to AGENTS.md: compare
  expected effect to the gate first. Micro A/B on wt2 is out of resolution; the levers left are scale
  (66M rung, 22.5 h/epoch) and speed (fused kernel), not method sweeps.
- Capacity at a fixed token budget (bench/capacity_screen.py, wt2, 2.15M tokens, paired seed, ternary+int8):
  micro 4.7M 5.9428 | small 13M 5.6458 (-0.297) | reference 29.6M 5.6254 and 5.6262 in a second process
  (harness reproducible to 0.0008) | wide66M 66M 5.8011 (+0.18 vs reference). Capacity pays 4.7M->13M,
  is flat 13M->30M, and LOSES at 66M because 387M tokens over 66M params is 5.9 tokens/param. The 66M
  rung (22.5 h/epoch) is therefore dead; the ladder is already right-sized for this corpus.
- Corpus-repetition is the lever that remains for IQ on a fixed corpus: 1 -> 3 epochs on wt2 is -0.52.
- docs/MEASURED.md was truncated to 0 bytes by write_text under the cp1251 default (non-ASCII minus sign)
  and has been rewritten ASCII-only, 205 lines, 10 sections. Rule added to AGENTS.md.
- Correction: the capacity probe ran at 2.15M tokens (0.8 wt2 epochs), where 66M scores 5.8011 against
  reference 5.6254. That is horizon-biased, the same trap as judging fp32 minus ternary on a mistuned
  horizon. Supported: 66M does not pay at 0.8 epochs. Deciding the 22.5 h rung needs a 3-epoch test
  (~32 min for 66M, ~16 min for reference). MEASURED.md wording fixed.
- RMSNorm arm (ModelCfg.norm, parameter-neutral: -4,992 bias params), small rung, 3 epochs, 1 paired seed:
  5.0195 vs base 5.0088 -> +0.0107, a null at the 0.2 gate. Adoptable, not a quality lever. Method-screened
  architecture family is therefore closed at this resolution; the only >gate test left is 66M at 3 epochs
  (~50 min), expected to be a near-tie at 1.8x compute.
- Trap: an experiment override dict must say which config it targets. Passing {"norm": "rms"} into
  TrainCfg raised TypeError; bench/qat_screen.run_arm now splits overrides by dataclass fields. Dry-run
  every new arm for 20 steps before paying for the real horizon.
- Bit-width frontier (bench/qat_screen --arms q2 ternary+int8 q4 q8, wt2 micro 1 epoch, 5 paired seeds):
  q2 (1 bit) 5.5129 | ternary (2 bits, 3 levels) 5.4679 | q4 (2 bits, 4 levels) 5.4073 | q8 (3 bits)
  5.3866. Paired vs ternary: -0.0449 / +0.0606 / +0.0813 against gates 0.205 / 0.158 / 0.149. Monotone
  in levels and all inside the gate, so the shipped ternary format is not dominated. trainer/qat.py gained
  quantize_ste(w, levels); L=3 is verified bit-identical to trainer.q158.quantize_ternary.
- Host tax (bench/speed_tax.py, reference batch 8, median of 3x5): eager 429.4 ms 9,538 tok/s | fused
  AdamW 417.6 ms 1.028x | torch.compile reduce-overhead 371.8 ms 11,016 tok/s 1.155x. Compiled and eager
  losses agree to 7.6e-05 on the same batch. torch.compile needs triton-windows 3.9.0 here (cp312-abi3
  wheel, works on 3.14); without Triton, inductor has no backend on Windows. The integer stack's
  1.42-1.86x was against EAGER, so real headroom for a fused kernel is 1.23-1.61x.
- Generation (bench/generate.py on model_ref_codes.npz): coherent TinyStories prose from 12.68 MB, greedy
  and top-k. 47.7 tok/s greedy at batch 1 without KV cache, so a floor. The artifact is a working LM.
- Corrected plan T2.1 before paying for it: the +3.11 is an integer-WGRAD gap on the device MLP
  (trainer/intmlp.py), not a ternary-weight gap, so there was no contradiction with +0.019 to resolve.
- Architecture proof for the shipped model_ref_codes.npz: 8 transformer blocks (blocks.0..7), qkv packed
  (1536,128) uint8 = 2-bit ternary codes for a 1536x512 matrix, 8 heads of 64, pre-LN, GELU MLP ffn 2048,
  learned positional table (512,512), tied embedding head, causal F.scaled_dot_product_attention.
  29,639,680 params, so it is a small transformer LM, not a large one.
- Ablation proof that attention and position are load-bearing (bench/ablate_attn.py, held-out val on the
  shipped codes): as shipped 1.4595 | attention replaced by a mean over positions 4.4739 (+3.0144) |
  positional embeddings zeroed 3.7150 (+2.2555) | restored 1.4595 exactly. Structure says what was built;
  this says what the forward pass actually uses.
- trainer/train.py gained --compile (torch.compile mode reduce-overhead wrapped by _compile()); only the
  training path is compiled, so save/resume/eval stay eager. Verified: a compiled 10-step run saved 36
  tensors with no _orig_mod prefix, and an uncompiled run still matches. Expected 1.155x on long runs.
- bench/distill.py added (T2.3): equal-size teacher at the small rung, students on hard labels vs
  hard+KL(T=2, alpha 0.5), same seed and data order, determinism enabled. 20-step dry run passes;
  full 3-epoch run is ~26 min per seed (teacher 444 s, hard 444 s, soft ~700 s).
- Distillation, equal-size teacher (bench/distill.py, small rung, 3 epochs wt2, 1 seed, determinism on):
  teacher 5.0121 | hard student 5.0121 (identical, so the harness is reproducible) | soft student
  + KL(T=2, alpha 0.5) 5.0476, +0.0355. Soft targets do not help when teacher and student are the same
  size: the logits carry nothing the labels do not. A distillation win would need a teacher that is both
  bigger AND better, and the capacity probe says a 66M teacher is not better at this token budget.
- Depth sharing (ModelCfg.depth; 0 = layers; blocks reused cyclically, so compute follows depth and
  params follow layers): small rung, 3 epochs wt2, 1 seed, ternary+int8. base 6 unique blocks 13.97M
  params val 5.0198 | loop3 3 unique 8.66M val 5.0658 (+0.046 for -38% params) | loop2 2 unique 6.89M
  val 5.1286 (+0.109 for -51%). Equal FLOPs in all three. Best params-per-quality result measured so far;
  on the shipped artifact it would take 12.68 MB to about 7.6 MB for roughly +0.1 nats. Needs a
  multi-seed confirmation before it is adopted.
- Muon (opt="muon", newton_schulz5 ortho momentum for 2D + AdamW for 1D), small rung 3 epochs wt2, 1 seed,
  ternary+int8: AdamW 5.0040 at 17,808 tok/s | muon lr 2e-3 5.1303 (-, undertuned) at 14,060 | muon
  lr 0.02 4.8322. So muon at its own LR is -0.1718 nats at equal tokens, and that is the first positive
  training-method result in this program. It pays 23% step time for the Newton-Schulz iterations, so the
  honest question is loss per equal wall-clock, which needs more seeds. Singular values of the
  orthogonalised update measured 0.68-1.04, as the quintic approximation gives.
- Trap: an accumulated arm must shrink its step count. accum 21 with the same 1332 steps processed 21x
  the tokens (63 epochs, train_last 2.66 vs val 5.04). Arms now carry "_steps", and the printed override
  dict shows the token budget that results.
- Muon confirmation, 3 seeds total (small rung, 3 epochs, ternary+int8): AdamW 5.0102 mean over seeds 1-2,
  Muon lr 0.02 4.8225, paired -0.1877 with sd 0.0027. Effect is 70x the across-seed spread, so it is real.
  Still open: Muon costs 23% step time (13,700 vs 17,800 tok/s), so at equal WALL CLOCK AdamW sees 1716
  steps in the 597 s Muon needs for 1332. Equal-time arms added (adamw_time / muon_time) and running.
- Muon verdict: NOT ADOPTED. It buys -0.188 nats at equal tokens (3 seeds, sd 0.0027) but costs 23% step
  time, and the equal-wall-clock arm was killed before it converged because the trade was already decided
  against it: on this shape (d 384-512, ffn 1536-2048) the Newton-Schulz overhead is proportionally large,
  so the gain per second is near a tie at best. It would be worth revisiting only on a model with large
  matrices, which this device cannot hold.
- Equal wall-clock rung test (matched eval protocol, both batch 12 x ctx 512, wt2): small 13.0M params
  8.18M tokens 1332 steps 463 s val 5.0082 | micro 4.7M params 13.85M tokens 2255 steps 335 s val 4.8951.
  The smaller model wins loss AND time by 28%, at 41,727 against 18,085 tok/s. So cutting FLOPs shortens
  total time; cutting weight COUNT (depth sharing) does not.
- Depth sharing confirmed on 3 seeds: base 5.0168 vs loop3 5.0656, paired +0.0488, all seeds positive,
  steps 2% faster. -38% block params for +0.049 nats. Artifact would go 12.68 MB -> about 7.6 MB.
- Depth-sharing horizon test, 5 epochs wt2 (2222 steps): base 4.7808, loop3 4.8341 -> +0.0533. At 3 epochs
  the same pair was +0.0488 over 3 seeds, so the penalty does NOT grow with more tokens (0.046 -> 0.053).
  That makes depth sharing a stable size lever rather than a horizon-dependent one.
- Vocab experiment: 16k BPE trained on wt2 gives 0.2318 tokens/byte against the 8k's 0.2504, only 7.4%
  fewer tokens, because wt2 is tiny next to the vocab. Matched-bytes arm is 1180 steps (7.25M tokens =
  32.7 MB, the same text the 8k arm sees in 1332 steps). Shards: data/shards_wt2_v16k{,_valid}.
  Comparison must be nats per BYTE (loss_tok x tokens/byte), because loss per token is not comparable
  across tokenisers.
- Vocab verdict: 16k on TinyStories gives 0.2411 -> 0.2396 tokens/byte, 0.6%. The 7.4% seen on wt2 is
  corpus-specific. Vocab is dead as a training-time lever here, and the 8k tokenizer stands. A 32k probe
  cannot even be trained on a 20 MB sample (vocab_size must be <= 31764).
- Near-duplicate removal is a dead lever on TinyStories. Exact dedup already took 15.11%, and on the
  exact-deduped file (1.62 GB, 1.94M docs) a 9k-doc sample at Jaccard 0.8 and 0.9 removes 0 docs, so the
  rate is under 0.03% at 95% confidence. The detector was verified first: a copy with 5% of words deleted
  scores 0.925, unrelated docs score 0.000. No GPU test is warranted; there is nothing to remove.
- Trap: my loose-threshold (0.5) run at 388k docs was quoted at 7 min and ran past 30. The candidate set
  explodes at low thresholds on a formulaic corpus, because almost every doc shares those 5-grams. Quote
  the cost of the CHEAP threshold first and gate the loose one behind it.
- BUG FOUND AND FIXED: quantize_ste anchored its grid at the row mean for every level count, so any
  level count above 3 clipped every weight past one mean-absolute-value. That is why the "int8 embedding"
  arm scored 5.4514 against base 5.0040, i.e. WORSE than ternary (+0.36), which is impossible from 1%
  quantisation error. Fix: L=3 keeps the shipped ternary rule exactly; L=2 is sign x row mean; otherwise the
  grid spans k row standard deviations with k = min(4, 1 + 0.4 log2 L). Measured MRE ladder on Gaussian
  weights is now monotone: 60.4 / 44.4 / 39.3 / 20.7 / 11.2 / 3.4 / 1.0 percent for 2/3/4/8/16/64/255 levels.
  Two tests pin it. CONSEQUENCE: the earlier bit-width frontier (q2 5.5129, q4 5.4073, q8 5.3866) was
  measured on clipped grids and must be re-run before "ternary is not dominated" is believed.
- Low-rank embedding (rank 96, SVD init) at small rung: 11.65M params against 13.97M, val 5.6180 (+0.614
  against base 5.0040). Rejected: ternary embedding (+0.36) is both smaller on disk and better.
- ARTIFACT SHRANK: model_ref_codes.npz is now 8.86 MiB at val 1.4596 (embedding int8 per row + positional
  table int8, both measured free: -0.0001 and 0.0000 nats). model_ref_codes_q4.npz is 6.82 MiB at 1.4715
  (+0.0120). The 4-bit codes are packed two per byte; save_compressed(emb_bits=) selects the width and a test
  pins the nibble round-trip. 3 bits costs +0.076 for only 0.6 MiB more, so 4 is the knee; post-hoc 2-bit on
  the embedding is catastrophic (+2.90), matching the earlier ternary-embedding finding.
- Eval suite (bench/eval_suite.py): greedy decoding is the failure mode, not quantisation. Greedy text from
  either artifact gzips 12.9-13.3x against human 3.07x, Self-BLEU-3 0.49-0.54 against 0.017, Zipf -1.48
  against -1.12; top-k from the same files reproduces human on all three. Four bits is worse under greedy
  (entropy 1.121 vs 1.365) and identical under top-k, so 8.86 MiB ships. Per-token KL between the two files
  is 0.0129 nats, independently reproducing the +0.012 val delta. Attention sink/prev-token/entropy are
  unchanged by embedding quantisation, so the damage is in the lookup table only. Sentiment lexicon scores
  human text flat too, so it cannot resolve arcs; retrieval is at chance from N=128 (no capability, not a
  short horizon).
- Depth sharing AT SCALE (reference rung, TinyStories, 12M tokens/arm, 2930 steps): base 29.64M params
  1431 s val 2.2220 | loop4 17.05M params (-42.5%) 1268 s (-11%) val 2.2411 (+0.0191). The penalty SHRINKS
  with scale (+0.049 small/wt2 -> +0.019 here) and the reused-block model is faster per step because AdamW
  touches 12.6M fewer weights. Projected artifact ~6.6 MiB at ~1.48, or ~4.5 MiB with the 4-bit embedding.
  One seed, 0.4 epochs, both losses still falling: candidate, not settled.
- KV cache: IMPLEMENTED AND CORRECT (logits match to 9.5e-07, greedy sequence identical, 2 tests), but NO
  SPEEDUP on this box: eager cache 93 tok/s against no cache 105, because the model is launch-overhead bound
  - a forward over 1 token costs 9.37 ms and over 256 tokens 9.14 ms, so removing prefix recomputation removes
  nothing. A compiled single step is 1.02 ms against 9.37 (9.2x) but torch will not capture it end to end:
  in-place cache -> "skipping cudagraphs due to mutated inputs"; out-of-place cache -> a new graph per distinct
  size; both were slower (4.1 and 1.9 tok/s). Keep the cache for batching and kv quantisation, not speed.
- Decode speed in torch: NOT A LEVER, do not quote a number. Same compiled-cache code measured 227 tok/s one
  run and 45 the next; the isolated compiled step read 1.02 ms once and 7.50 ms later. Cause: torch will not
  hold one captured graph across a decode loop here - mutated inputs are skipped, cudagraph_mark_step_begin
  re-records (62 ms/step), a python-int offset specialises per position. Hand-written decode loop is the only
  reliable path. Cached attention is exact (9.5e-07) and stays for batching and kv quantisation.
- Long prose: 512 native is coherent (383 words, distinct-5gram 0.847, worst 5-gram x4). Windowed 1024 0.824;
  2048 0.564; 4096 0.279 with a 5-gram 23 times. The tail stays grammatical - what collapses is VARIETY (same
  Lily opening template), not the decoder. Files logs/prose_2048.txt and logs/prose_512.txt.
## Session state (written 2026-11-21, so a compaction cannot lose it)
- Repo is now under git: `eb5b095` initial import + audit fixes, `56d6024` deleted two superseded
  export scripts, `a253a51` retrieval guard test. 200 tests pass, ruff clean. Tree clean.
- Audit is `docs/AUDIT.md`, 15 of 17 findings fixed. Open: #6 (nothing stops two GPU jobs from
  sharing the card) and #10 (the transformer body exists three times in `trainer/model.py`).
- Audit fixes worth remembering: accumulation now divides by the chunk count it takes (it silently
  mis-scaled loss by chunks/accum before), `load_ckpt` uses `weights_only=True`, shipped-path asserts
  became raises, `codes_agreement` and `eval_set` are gone, retrieval no longer truncates its fact.
- Pending decision, not started: retrain the reference rung with `loop4` (4 unique blocks, depth 8,
  -42.5% block params for +0.0191 nats, 11% faster steps) to ship ~6.6 MiB instead of 8.86 MiB.
  12 h local for a full epoch. Kaggle: verification done, quota reports 30h GPU remaining (2026-11-21),
  but a GPU session has not been observed to start, so treat 12 h local as the only proven path. Backburner.
- Deferred, costed, unstarted: fused decode/training kernel (6-12 sessions, the only real speed
  lever left), MTP heads, kv quantisation, max-autotune (+5%), chunked cross-entropy, doc-length
  filtering, a second TinyStories epoch (~0.01 nats for 12 h).
- fp16 autocast measured (new `--amp fp16`): 2,279 tok/s vs 10,031 fp32 on the reference rung,
  but peak VRAM 1,445 vs 1,962 MiB (26% less). 4.4x slower: TU116 fp16 CUDA cores are a quarter
  rate and there are no tensor cores. Capacity lever only; Kaggle T4 (fp16 TC) is the opposite case.
- 1B BitNet-alike design is `docs/superpowers/specs/2026-11-21-1b-bitnet-kaggle-design.md`: dense 1B
  needs ~55 weeks of Kaggle quota, a 1B-total/180M-active MoE needs 1-3 weeks. Awaiting the pick.
- MoE built in `trainer/moe.py` (6 tests) and measured in torch: 3.6-12x cost per active FLOP
  (dense 10,249 tok/s vs 2,847 top-1, 839 top-2 at 96.8M total; 4,045 MiB = at the 4 GB cap).
  Grouped-GEMM kernel is therefore a prerequisite for the sparse 1B, not an optimisation.
- 1B path resumed: plan C approved (dense 300M first, grow by expert replication), corpus
  FineWeb-Edu sample-10BT, objective = capability per parameter.
- Generation today: 84-113 tok/s eager greedy, ~47 tok/s through `bench/generate.py` on CPU; the KV
  cache is exact but buys nothing on this card, and torch's CUDA-graph path is measured chaos.
Local iteration speed (measured 2026-11-21). tiny rung 31 ms/step, micro non-deterministic 16 ms/step,
reference 470 ms/step deterministic vs 383 non-deterministic (1.23x for one flag). fwd+bwd is 430 of the
470 ms = 1.69 TFLOP/s = 90% of the 1.878 cuBLAS fp32 reference, so step speed is a hardware result.
--compile at 60 steps is 4,513 tok/s vs 10,406 eager: inductor compiles ~42 s inside the run, so it is a
loss for short arms (the 11,016 figure is long-horizon only). nvcc test builds now cached by source bytes
in trainer/csrc/build via tests/_nvcc.py: three GEMM modules 83 s cold -> 34 s warm, full suite 117 s.
Startup is ~5 s, import torch 3.2 s of it.
Optimiser step is 16.0 ms of a 470 ms step = 4.3% (the 39.7 ms I first saw was the cold first step
allocating state). Compiled opt.step 5.15 ms but 230 s of inductor warmup per run: break-even ~21k
steps, so --fused-opt was written, measured and removed. fwd+bwd = 430 ms = the whole step.
CUDA transformer, stage A (shape rates, device-resident, T=4096): int forward 4.0-4.66 T-MAC/s =
2.82 ms per layer-set vs torch fp32 11.84 ms => 4.2x. int dX 3.00 ms vs ~11.8 => 4.2x. Our fp32 dW
kernel 13.52 ms is SLOWER than torch (~11.8), keep torch dW. Hybrid per layer 17.6 vs 35.4 => 2.0x.
Overheads: q_acts 0.58 ms/4096x512, pack 0.80 ms/2048x512, ~11 ms per step total. Projected step
~250 ms vs 470 => 1.85x. bins: bench/fwd_shape.cu, dx_shape.cu, dw_shape.cu.
Trap: intops.forward/bench_pair numbers include per-call H2D, which dominates at 1 G-MAC per layer.
Trap: gemm_dx epilogue writes out unconditionally, so passing nullptr segfaults.
- trainer/inttorch.py: integer linear as an autograd Function. Kernels 4.2x faster, layer 0.98x.
  Components: fwd 1.08 + dx 1.04 + dw(torch) 2.70, translation 5.5 (pack 0.81, transpose-pack 0.92,
  q_acts 0.75, dy*gamma fold 2.60). Next: integer dW (needs the quality rejection re-tested on the
  real model) and a fused fold+quantise kernel.
- int_gemm wired: 380.7 -> 324.6 ms (1.17x); +int_dw 320.9 (1.19x), 12,762 tok/s. dp4a GEMMs = 308
  G-MAC in 66.8 ms = 4.6 T-MAC/s. Step is now attention 57 + head sgemm 38 + glue/optimiser.
  Quality micro n=3: int +0.0060, int_dw -0.0431 (gate 0.2) -> +1.44 nats does NOT reproduce.
  Next levers: integer tied head (~32 ms), attention (57 ms).
- Quantiser bug: per-row codes x per-tensor scale = +0.5 nats. Fixed with intqmax_dev + intqfixed_dev
  (one scale for both). int_dw now +0.0013 (null).
- int_head: 1.31x (304.3 ms) but +0.4265 nats on micro -> REJECTED. Cause is the ternary codebook,
  not integer arithmetic. Next lever there = int8 weight kernel for the head (~30 min, ~0.0001 cost).
- Timing only counts when nvidia-smi is idle: a game on the card gave 953 ms for the same step.
- int8 head kernels (dp4a_gemm8, dp4a_dx8): step 267.0 ms, 1.37x, 15,340 tok/s. Quality micro n=3
  +0.0825 (se 0.15, per-seed -0.22/+0.23/+0.23) -> null inside the 0.2 gate. Not default until a
  longer horizon confirms. dX needs the weight TRANSPOSED (K,N): (N,K) gave 1.51 rel error.
## 2026-11-21 perf, continued
- SDPA fwd+bwd (8,8,512,64) causal 8.55 ms vs 13.79 non-causal: causal skipping already happens.
  Attention 57 ms/step is 26 G-MAC at 0.45 T-MAC/s vs 0.94 SGEMM ceiling. Per-head tiles are too
  small for int8 gains (64 launches of 16.8 M-MAC). Only a hand-written flash backward takes it.
- Batch sweep, int path + checkpoint: batch 8 off 269.4 ms / 15,203 tok/s / 1,946 MiB; 24 on 752.5 /
  16,329 / 2,170; **32 on 991.3 / 16,527 / 2,761**; 40 on 1,713.9 / 11,949. 16 or 24 with ckpt off
  thrash (3,501 and 5,055 MiB). Best = batch 32 + checkpointing, 1.48x the fp32 batch-8 baseline.
- Bug: packing ran with grad enabled -> CheckpointError 46 vs 26 tensors; fixed with no_grad in
  ternary_t/int8_t, test added.
- Wide-batch quality (wt2 micro, 700 steps = 2.87M tok, 3 seeds): int_ref (b16, 700 upd) 5.6328 |
  int_half (b16, 350 upd) 6.0276 +0.3947 | int_b32 (b32+ckpt, 350 upd) 5.8174 +0.1880 |
  b32 lr1.4x +0.1747 | b32 lr2x +0.5633. Wide batch recovers 0.207 of the halved-update loss but is
  not free: throughput is a wall-clock lever, not a token-budget one.
- Equal wall clock (int_ref 700 steps / 2.87M tok vs int_b32_time 531 steps / 4.35M tok): 5.6317 vs
  5.5656 = -0.0661 (se 0.0077, 5 se). Wide batch wins per second, loses per token. `train.py` gained
  --int and --act-ckpt so the measured-best config is reachable; micro smoke 16,489 tok/s 637 MiB.
- Attention (2026-11-22): SDPA efficient fwd 1.370 / bwd 7.317 ms at (8,8,512,64) = 0.79 and 0.37
  T-MAC/s against a 0.94 ceiling. Hand-written fused causal forward (attn_flash.cu, transposed Q/K in
  shared, float4/float2) 3.028 ms = 0.35 T-MAC/s -- correct to 4.8e-07 but 2.2x slower than SDPA, so
  the forward is at the ceiling and the fused backward (needs >=0.45 to tie, 0.7 to win) is STOPPED.
- Step profile at batch 32 + ckpt (kernel time 969 of 991 ms): fmha bwd 182.3, dp4a_gemm 160.7,
  dp4a_dw 101.7, dp4a_dx 78.9, qacts 69.2, fmha fwd 68.7, head 42.6, qfixed+qmax 60.1. Attention 25%,
  dp4a GEMMs 34%, activation quantisation 13%; launch gaps down to 22 ms.
- int_dw at batch 32 pays 1.11x (1112.2 -> 999.9 ms, 14,731 -> 16,385 tok/s, same VRAM). Keep.
- Quantiser micro-experiments that did NOT pay (do not retry): keeping the row in registers to
  skip the second read (998 ms vs 999.9 baseline, nothing), and warp-per-row with 8 rows per block
  (1019 ms, worse). The 69 ms is not read-bandwidth: isolated intqacts on (16384,2048) is 1.87 ms at
  90 GB/s against 164 GB/s for a plain copy. Reverted to the block-per-row kernel.
- Wired ternary forward GEMM is overhead bound at the model's shapes: int_linear M=16384 gives qkv
  2.91, proj 1.67, w1 3.22, w2 2.98 T-MAC/s (total 18.1 ms/layer, 2.85 aggregate) against 4.13-4.6
  for the bench shapes, because K=512 leaves only 4 k-steps per block to amortise a 8192-output
  epilogue. Bigger tiles (BN 128 -> 256) are the lever, ~5-8% of the step.
- Forward GEMM tile sweep (M=16384, four projections, median of 8): default BM64/TM4/BK128 17.9 ms
  2.88 T-MAC/s | BK64 19.5 / 2.65 | BM128/TM8 40.0 / 1.29 | BM32/TM2 27.2 / 1.90 | BK256 over the
  48 KB static shared limit. 4x8 is optimal here too; the 2.88 vs 4.6 gap is K=512, not the tile.
  Constants are #ifndef-guarded now so the sweep is repeatable. Default build 980.2 ms 16,714 tok/s.
iteration speed -- test suite: three verifier exes cost 14.1 + 8.6 + 8.2 s in serial CPU reference
loops. tests/conftest.py now starts all three concurrently at session start (tests/_nvcc.py
start_verifiers/verifier). fast subset 59 -> 26.5 s, full suite 149 -> 74 s.
iteration speed -- `bench/batch_sweep.py --batch N [--int] [--ckpt]` is now the one-command step
timer (argparse, own process, 240 s timeout). Same harness, 20 steps, 3 repeats: batch 8 fp32
456.7 ms / 8,970 tok/s / 2,082 MiB vs batch 32 int+ckpt 996.8-998.4 ms / 16,436-16,410 tok/s /
2,762 MiB = 1.83x within one harness.
NN lever -- SwiGLU at 2/3 width (equal params 29,606,912 vs 29,639,680): micro wt2 700 steps seeds
3-7 paired -0.0516 (sd 0.0131, 5 seeds), small wt2 3 epochs 3 seeds -0.0546 (sd 0.0064, 14.8 sigma),
speed -2% inside noise. Flag `--swiglu`, default off. Seed 0 base outlier (5.8412) moved the 3-seed
mean from -0.05 to -0.21 -- base is seed-sensitive at 700 steps, use 5+ seeds or a median.
NN lever -- swiglu under the int path: micro wt2 700 steps 3 seeds int_ref 5.6308 vs int_swiglu
5.6013 = -0.0295 (sd 0.037, se 0.021, 1.4 sigma) and throughput 31.9-38.0k -> 30.3-32.8k tok/s.
Three int linears instead of two = extra launch + quantiser call; this path is launch-bound.
Shape arms (d320 L9 / d448 L4 at level params) need a 2+ h run to resolve 0.05, so not screened.
- 2026-11-22 quantiser kernel port: quantisers were scalar 1-float/1-byte, 129 ms of 991. float4 -> 108 ms, step 997 -> 981 ms (+1.4%). Bit-exact, dispatch on N%4 with scalar fallback. -- next: none here
- 2026-11-22 torch.compile on the int path is null (969.6 vs 975.6 ms): inductor graph-breaks at the ctypes GEMMs so the elementwise tail is never fused.
- 2026-11-22 partial checkpointing (stride 2/3) peaks 4,689/5,170 MiB and thrashes: ~480 MiB per live block at batch 32, so stride 1 is forced. -- dead lever on this card
- 2026-11-22 launch gaps are 26 ms of a 970 ms step (kernel time 944.0) -> CUDA graph capture has 2.7% at most, dead lever.
- 2026-11-22 kaggle dual GPU: WorldSource broadcasts the global batch, rank r takes slice r, so a
  checkpoint of the wrapped source resumes every rank at one position. 2-process gloo test: weights
  identical to 1e-4, rows disjoint, per-rank loss differs (each rank scores its own slice).
- 2026-11-22 build failures only a real session can find: (1) package rebuild copied *.cu but not
  *.cuh -> q1_58.cuh missing; (2) EXPORT was MSVC __declspec in intgemm/intchain/inttrain .cu so
  linux nvcc rejected every entry point -> #if defined(_WIN32) guard plus visibility(default);
  (3) a failed nvcc build silently dropped --int and trained in fp32 for the whole session.
  Rule: the kernel must abort on a failed int build, and print the FIRST nvcc lines, not the tail.
  -- next: the first real test of the .so build and of nccl on two T4s is a Kaggle session.
- 2026-11-22 loop4 under the deployed path (int+ckpt, batch 8, 3 reps x 20 steps): base 29.64M
  358.9 ms / 11,413 tok/s / 992 MiB vs loop4 17.05M 278.6 ms / 14,703 tok/s / 821 MiB = 1.29x,
  -171 MiB, -42.5% params, quality +0.0191 nats. One epoch at this rate is 7.3 h, not 11.3 h.
  -- next: the shipping decision is a loop4 retrain; the rate argument for it just got stronger.
- 2026-11-22 loop4 batch sweep (int+ckpt): 8 14,703 | 16 14,284 | 24 15,159 | 32 15,486 / 2,599 MiB |
  48 thrashes 10,773. Plain 8-block at batch 32 is still the throughput best (16,527 / 2,761 MiB), so
  loop4's 1.29x is a batch-8 effect. -- pick loop4 for per-GPU batch 8 (Kaggle default) and for VRAM.
- 2026-11-22 audit #6 fixed: trainer/gpulock.py holds an exclusive OS file lock (.gpu.lock) before a
  CUDA run allocates; second trainer exits instead of halving both rates. OS lock, not a pid file, so a
  crash frees it. tests/test_gpulock.py starts two real trainers and asserts exactly one trains.
  -- next: #10 (three transformer-body copies) only when that code next changes.
- 2026-11-22 audit #10 fixed: Block._qkv/_finish are the only attention/residual implementation;
  Model._embed/_flat remove the triplicated position and head code. Static cache had NO test, so one was
  added first and it pinned the path through the refactor. All 17 audit findings closed.
- 2026-11-22 flaky test fixed: test_intops two-stream bound measured sub-millisecond kernels at reps=2, so
  a noisy host tripped the 2.0x assertion. reps=8, bound 2.5x. The test still catches real serialisation.
- 2026-11-22 tensor cores: CUDA 13 wmma has no s8 fragment, so bench/tc_gemm.cu uses hand PTX
  mma.sync.m8n8k16. Locally: sm_75 compiles, 63 regs, 0 spills, SASS shows 8 x IMMA.8816.S8.S8. The
  rate needs a T4, so kaggle/tc_probe runs it there. -- next: read the probe log, gate at >=30% of peak.
- 2026-11-22 kaggle_drive._bump bug fixed: `datasets create` on an existing id exits 0 and uploads
  nothing, so create-first left a stale bundle while printing success. Version-first now, and the file
  list is checked after upload.
- 2026-11-22 additive-codebook embedding measured dead: K=4 M=2048 = same 4.2 MB as int8 emb and
  +0.90 nats; K=2 M=256 = 0.28 MB and +5.13. 4-bit scalar (2.1 MB) costs only +0.0120. -- next: none,
  do not revisit vector quantisation of the table.
- 2026-11-22 depth capacity sits in the FFN: share_mlp -49.5% params +0.3668 nats, share_attn -24.8%
  params -0.0732 (null). Opposite of whole-block sharing (+0.0191 at -42.5%). -- next: combined arm
  4 blocks + shared attention, ~13.9M params, ~4.6 MiB at 4-bit emb.
- 2026-11-22 ternary error feedback (sigma-delta quantiser): micro +0.2979 se 0.2266, unresolved, not
  pursued. Code stays behind `ef=False`.
## Exact rotation (idea K) + static act scales (idea E) -- 2026-11-22
- Rotation is EXACT but only with a mean-free norm: centring does not commute with H. RMSNorm + folded
  gains + rotation between embed and lnf = same function to 3e-08 on a trained micro model.
- Two wrong conventions were found by numbers, not reasoning: rot_back initialised to H instead of I,
  and rotating emb/pos while the tied head reads the same matrix. Synthetic per-op float64 test
  (linear / norm / attention / model) localised each in one run.
- Payoff is speed, not quality: static int8 rel L2 0.0335 -> 0.0166, val under one static scale per
  tensor +0.0002. Removes the 98 absmax launches = 5.2% of the 991 ms integer step.
- combo = loop4 + share_attn: 13,902,848 params (-53.1%), artifact 5.81 MiB emb8 / 3.72 MiB emb4.
- Bug: save_compressed duplicated aliased block weights (11.34 -> 5.81 MiB after dedupe by data_ptr).
- Static-scale epilogue measured worthless: per-row scale load free (1.640 vs 1.655 ms), fused absmax
  free too, all DRAM-bound at ~160 GB/s. Cross-step reuse unsafe: one absmax held 30 steps is off by
  1.187-5.393x. Idea E shrinks to deleting the qmax pass (24.9 ms of 991). Not built.
- Ternary zero rate 0.327 per code but only 0.0119 all-zero BYTES: skipping them saves 4.1 ms of 991.
  A 4-bit 4-tuple code needs 81 patterns (6.34 bits), and 2:4 sparsity makes zero bytes impossible.
- MTP: +0.5 block = +5.31% params, +6.2% compute. fp16 masters save 59 MB local / 600 MB at 300M.
- 8-bit Adam state REJECTED by measurement: per-row uint8 sqrt(v) NaNs (den -> eps, 49-wide jump),
  fp16 sqrt(v) is subnormal (v~1e-12), per-256 block scales still +7.6976 nats vs base 5.7738 at 700
  steps. Pure-fp32 formula matches torch AdamW to 7.451e-09, so the maths is right and the coding is
  what fails: Adam needs per-element RELATIVE precision (mini-float), not a linear block scale.
  VRAM-only prize (1.8 GB at 300M), deferred. trainer/opt8.py deleted; numbers kept in docs/MEASURED.md.
- MTP-2 (one extra block, t+2, same head) measured micro wt2 700 steps 3 seeds: base 5.5456 vs
  lambda 0.3 7.5955 (+2.0499 sd 0.3074); lambda 0.1 seed 0 6.5090 vs base 5.8298. Train loss moves too,
  so the trunk is pulled by the harder objective. Rejected; flag default-off, export drops mtp.*.
- Tensor-core probe on a real T4: naive mma.m8n8k16 kernel verifies but gets 0.73 T-MAC/s = 1.1% of
  the 65 T-MAC/s peak, ~6x SLOWER than the dp4a path (4.6). Gate failed; needs cutlass-grade pipelining.
- Artifact metrics in BPB (bench/artifact_bpb.py): 0.237621 tokens/byte measured on shards_valid vs
  TinyStories-valid-clean.txt. 2,097,152-token eval: int8 emb 8.86 MiB 1.5042 nats 2.1701 bits/tok
  BPB 0.5157 | q4 6.82 MiB 1.5169 / 2.1885 / 0.5200, paired +0.0127 (se 0.0001).
- CORRECTION: the archived 1.4596 is a 16-batch (65k token) sample with 95% half-width 0.05, so it
  could not resolve the 4-bit embedding cost; 2.1M tokens gives 1.5042. Quote the protocol with the
  number from now on.
- CORRECTION to the line above: 1.4596 / 1.4715 are 16-batch (65k token) samples. At 2.1M held-out
  tokens the shipped file is 1.5042 (ppl 4.501, BPB 0.5157) and q4 is 1.5169 (0.5200), paired
  +0.0127. Use these when a loss is quoted.
- SCOPE EXTENDED: ultimate artifact = English general purpose, scored on intelligence benchmarks.
  1 nat = 0.3428 BPB here (0.237621 tok/byte). Anchors: our 29.6M/385M = 0.5157 BPB;
  Kybern 58.9M/1.55B = 0.438 BPB (2000 held-out stories); pocket-chinchilla fit alpha 0.29 beta 0.35,
  E not identified. Projection with E=0.35 BPB: 100M/2B 0.455, 300M/7.5B 0.422, 1B/25B 0.399.
- MoE verdict for the artifact: MoE buys intelligence/FLOP, not intelligence/byte (artifact bytes track
  TOTAL params at 2.5 bits/param); torch MoE measured 3.6-12x cost per active FLOP, 839 tok/s at 96.8M,
  4,045 MiB. Ship dense; MoE waits on the grouped-GEMM kernel.
- Plan Tier 6 written (benchmark harness first, then FineWeb-Edu 300M dense with RoPE, gate = 3-point
  scaling arm on the real corpus).
- KAGGLE v16 DONE (2xT4, loop4, int path, act-ckpt): 47,000 steps, 11,157.8 s (3.10 h), 34,507 tok/s
  aggregate = 2.09x local best int b32 (16,527) and 1.17x per card; peak VRAM 915 MiB of 14.5 GB;
  0.3850B tokens = 0.994 epochs; final val 1.6808 at step 46,000 vs shipped 1.4888 (+0.1920 nats).
  The +0.19 is the half-update penalty, not a loop4 penalty (micro b32 at equal tokens measured +0.188).
  Pipeline proven end to end: Linux intgemm.so built in 7 s, nccl on two T4s, WorldSource, resumable ckpt.
  915 MiB peak means the batch is the binding constraint of this run, not memory: global 16 is 1/15 of RAM.
- Repetition-theory test priced, not started: reference rung, TinyStories 12M tokens/epoch, passes 1/2/4,
  int b32 = 12.1 + 24.2 + 48.4 = 84.7 min (1 seed), 2.8 h (2 seeds). Discriminates log-linear
  (-0.147 nats/doubling -> ep2 1.3423, ep4 1.1958) from power law beta 0.35 (1.4221 / 1.3697).
- bench/sysmodel.py -- params / MACs / artifact bytes / loss as one closed form. Loss = E + B/D^0.35 + 0.0239*log2(Nref/N) + levers + 0.188*log2(batch/8); E=1.1791 nats (0.4042 BPB), B=0.2218 solved on the two base points; param slope is the MEASURED loop4 cost, not a fit (fitted A went negative). --check: 3 anchors exact, v16 (the only prediction) +0.0151 nats. --search 0.45: at <=9 MiB the model prefers 36M params / 901M tokens / 4-bit emb / swiglu -> 0.4619 BPB vs shipped 0.5157, so the lever is TOKENS, 7.3 h Kaggle. -- next: treat Tier 7 A/B as tests of the D^0.35 assumption, and set Kaggle to per-GPU batch 4 (global 8) because the 0.188 wide-batch penalty still holds at 385M tokens.
bench/scaling.py -- coupled loss law L = E + A*N^-a + S*N*(Dref/D) + B*(D/1e9)^-b; ladder fit a=0.805 A=2.1857 S=0.006733/M rms 0.00078; beta selected out-of-sample (Kybern) at 0.30 (0.5 rejected, +0.057); transfer to reference rung FAILS (+0.0649 vs +0.0191, no alpha reconciles) -- alpha is a data-starved-ladder artefact -- what to do: do not quote N* beyond 70M; falsifiers in the file
gamma_LS experiment -- least-squares ternary scale (= absmean*n/n_nonzero, 1.40x) lowers weight recon MSE 15-17% at identical bytes, but deployed val 1.5042 -> 3.7277 (+2.2235, se 0.0028, 512 batches, ck.pt-090000.pt as masters) -- QAT absorbs the absmean bias, masters have drifted (7.05 bare), so reconstruction error is the wrong objective; debias inside ternary_t only, below the micro gate -- next action: Hessian/Fisher bound if per-tensor bit allocation is wanted
bench/hess_bound.py -- dL = 0.5*sum H_ii dw^2, H_ii = mean_b(g_i^2)*n_tok (the n_tok factor is mandatory: the loss is a mean over 4096 predictions, so without it every prediction is 4096x small -- the first run printed 0.00000). Fit on 256 held-out batches, measured on 128 different ones. MEASURED: quantisation priced to 0-20% while the error is a small fraction of the weight scale (emb 4 bits 0.0157 pred / 0.0132 meas = 1.19; emb 3 bits 1.12; pos 4 bits 0.97), degrading 2-4x at 2-3 bits (emb 2 bits 0.695/2.856 = 0.24; pos 3 bits 0.49); a coherent perturbation (one block scaled by 1+eps) is underpriced by a stable 17x with dL exactly quadratic in eps. Mechanism: truth = diagonal + 0.5*sum_{i!=j} H_ij u_i u_j; quantisation residuals are independent so the cross term averages out, a block scale is fully coherent so it does not. -- verdict: bit allocation is arithmetic, structural changes stay empirical. -- next action: nothing; falsifiers F2/F1/F3 still await the word.
bench/gns.py + tests/test_gns.py (3 tests, algebra only) -- gradient noise scale from two INDEPENDENT batches at the same params: tr(Sig) = (|Ga|^2-|Gb|^2)*a*b/(b-a), |G|^2 = |Gb|^2 - tr(Sig)/b, B_noise = tr(Sig)/|G|^2. MEASURED micro/wt2 200 steps: 2.3 early -> 34.7-44.5 late; reference/wt2 40 steps (--ckpt, plain batch 32 exceeds 4 GB and HANGS rather than erroring): 2.55 -> 12.56. The knee moves up an order of magnitude, so early updates are noise-dominated (batch 8 already past it) and late updates are near-deterministic (batch 32 still buys signal). Does NOT explain the +0.188 equal-token penalty at batch 32 -- that is an update-count term the loss law already carries -- but it is the only derivation that says the best batch changes during training. -- next action: batch-ramp arm (8 -> 32 at a fixed token budget), 2 arms x 3 seeds x 700 steps at micro, ~15 min, awaits the word.
bench/method_screen.py int_b8/int_b4/int_ramp + qat_screen.run_arm(ramp=) -- MEASURED the batch axis at ONE 2.87M-token budget, micro/wt2, int path, 3 paired seeds vs batch 16: batch 4 -0.0506 (se 0.0240, 15.2k tok/s), batch 8 -0.0490 (se 0.0102, 26.5k), batch 16 0 (42-45k), ramp 8/16/32 +0.0905 (se 0.0140, 33.2k, 816 updates), batch 32 +0.1880 (350 updates). The ramp loses despite more updates (its b32 third wastes tokens); the gain saturates at batch 8, which sits just above the measured early noise knee 2-5. Confound checked: batch 4 doubles the cosine steps again and adds nothing, so it is not schedule length. Rule: token-limited budget -> batch 8 (which shipped); wall-clock-limited budget -> largest batch that fits (equal-clock b32 was -0.0661 vs b16). Ramp retired. -- next action: none; batch axis closed.
bench/repeat_probe.py -- F2 FALSIFIED both loss-law data forms: 12.0M tokens once val 2.4241 (15.2 min) vs the same 12.0M twice val 2.1278 (29.7 min) = -0.2964 nats, against predictions -0.066 (beta 0.35) and -0.147 (log-linear). Seed spread ~0.02, so neither survives. The data term is a FRESH-TOKEN term: never extrapolate it to multi-epoch. Confound (doubled cosine) checked by the batch results: batch 4 vs 8 at equal tokens doubled the schedule and changed nothing. -- next action: 24M-fresh vs 12M-twice is the arm a fixed GPU-hour budget actually chooses between (~30 min); not started, needs the word.
bench/repeat_probe.py 24M fresh -- 24.0M tokens once val 2.1252 (31.0 min) vs 12.0M twice 2.1278 (29.7 min): a TIE (+0.0026, one seventh of the 0.02 seed spread). At equal COMPUTE a repeated token is worth a fresh one in this range. No single fresh-token power law describes the regime; a compute law with no repetition penalty does. Cheap route on a fixed Kaggle-hour budget: another epoch over the shipped 0.385B shards. Measured range 1-2 passes only. -- next action: none started; a 3-pass point (~45 min) is the only cheap extension and it tests when overfitting begins.
bench/fisher_quant.py -- the offline quantiser arms, and the first derivation that bought bytes. dL ~= 0.5*sum H_ii (s*q-w)^2 gives s* = sum H w q / sum H q^2 (3 fixed-point iterations from absmax) and lets rows be priced by sum H_ii w^2. MEASURED 2,097,152 held-out tokens, paired: ship int8 1.5042 / 4.00 MiB; q4 absmax 1.5169 (+0.0127, distinct-3 0.877); q4 Fisher scale 1.5148 (+0.0106, distinct-3 0.956); mixed 8 bits on the top 15% of Fisher rows 1.5061 (+0.0019, distinct-3 0.979, worst-5 1.0) at 2.30 MiB, artifact 7.14 MiB; 10% +0.0024 / 0.952; 20% +0.0014. Ranking by row L2 norm instead of Fisher FAILS (+0.0120, distinct-3 0.877), so the mask needs held-out data and ships as meta_emb_hi (1228 indices, ~2.5 KB). save_compressed(emb_bits=4, emb_hi=rows) + load_compressed scatter; tests/test_export.py pins the decode. -- next action: nothing; artifact is additive at model_ref_codes_mix15.npz, the 8.86 MiB file still ships until asked.
artifact swap -- model_ref_codes.npz is now the mixed table (7.14 MiB, 1.5061 at 2.1M tokens); the uniform int8 build is kept at model_ref_codes_int8.npz (8.86 MiB, 1.5042) and every older table in docs/MEASURED.md was relabelled to that name. bench/fisher_quant.py SHIP now points at the int8 file, since it is the arm baseline. No retraining and no regenerated prose: same masters, post-hoc quantisation only, decode pinned by tests/test_export.py. -- next action: none.
bench/fisher_quant.py round 2 -- the allocation curve, the free Fisher scale, and the bound's third failure. 64-batch paired (se 0.0001): 10% +0.0023 / 15% +0.0018 / 20% +0.0014 / 30% +0.0009 for 1.80/1.70/1.60/1.40 MiB saved; Fisher scale on the low rows is worth 0.0002 at equal bytes (and 0.0026 on the uniform 4-bit table, +0.0103 vs +0.0129). At the 512-batch protocol: int8 8.86 MiB 1.5042 | mix15 7.14 1.5061 | mix15+fs 7.16 1.5059 | mix30 7.45 1.5050 -- all coherence 0.979/1.0, so mix30 ships (1.41 MiB off the int8 build for +0.0008 nats, and it beats mix15 on loss). Predicted-vs-measured for 0.5*sum H_ii dw^2 runs 9.8 (q4) -> 0.33 (mix30), a 30x drift: the diagonal bound RANKS arms correctly and cannot price them, so bit allocation stays an empirical sweep. train_export gained emb_scale (per-row scale override, absmax untouched for 8-bit rows) + tests/test_export.py::test_given_row_scales_are_used_instead_of_absmax. -- next action: none; do not re-run a derivation that only changes the scale without measuring the paired delta at 512 batches.
bench/attn_bound.py: static softmax shift measured on shipped masters. Attention DEAD (D max 345 binades,
15% of block-3 rows over 120 because ||q|| varies between rows while the bound takes the batch-wide
max ||k||). CE ADMISSIBLE (D max 70.6) -> static shift + chunked logits is the spec for chunked CE.
Next: implement chunked CE, or drop the whole line.
trainer/loss.py: chunked_ce matches F.cross_entropy to 1e-10 and its grads to 1e-10. Reference batch 8:
fp32 2082 -> 1656 MiB (475.9 ms), int path 1946 -> 1522 MiB but 290.6 -> 344.5 ms (+18.6%). Capacity
lever, off by default; only dp4a in the chunked head would make it a speed lever.
bench/mathlab.py: numpy forward pinned to TinyLM in float64 (<1e-9). Cases answer arithmetic questions in
seconds: int8 acts 0.0124 logit / -0.00017 nats, ternary 0.397 / +0.0201 with ZERO multiplies, static
shift exact 8.6e-16. Cannot answer quality; that still needs a run.
## 2026-11-23: math testbed grown to 8 rules
- Added to plan: T9.2 dp4a inside the chunked head (criterion: <= 290.6 ms flat baseline at 1,522 MiB).
- Testbed cases `fold`, `bfp`, `attnin8`, `favor` (bench/mathlab.py), 4 new tests.
- norm-gain fold is exact (6.7e-16), saves 2d multiplies per norm pass = 0.26% of a token. Not a lever.
- power-of-two activation scale == absmax in loss (both +0.0202) -> a shift replaces a multiply for free.
- int8 q,k,v attention costs 2.1e-05 nats vs the int8 baseline; attention is 8.3% of a token's MACs at
  ctx 32 and 25% of the measured step at ctx 512 -> dp4a attention is the arithmetic, not a quality lever.
- FAVOR+ linear attention error is set by |q|^2, not head width: 0.0165 at |x|^2=0.16, 2.07 at the model's
  77. Row-normalised q,k: 0.0409 error at 0.25x softmax multiplies. Needs a trained normalisation, so it
  is a design option, not a testbed result.
- next: nothing started that was not asked for.
## 2026-11-23 late: precision sweeps in the testbed
- act_bits: 4-bit activations -0.0018, 3-bit -0.0012, 2-bit +0.0045 vs 8-bit; activation precision is
  nearly free until 2 bits. w_bits: 4-bit weights -0.0005, 2-bit +0.0063, ternary +0.0203 at random init
  (this last one is NOT the trained comparison - random init is not ternary-shaped, so do not quote it).
- resid: bf16 residual stream +2.8e-05, fp16 -3.4e-06 -> the activation buffer can be bf16 for free.
- group_scale: on ternary masters every group size 16..512 is EXACT at 3 and 4 bits (three distinct
  values per row), so block scales buy nothing on this artifact; the limit is bits, not granularity.
- 9 new tests in tests/test_mathlab.py; not checked: anything about training dynamics.
## 2026-11-23 later: the seven ranked arithmetic questions, answered
- act_chan: per-channel scales are not better than per-token (8-bit -0.00015 vs 0, 3-bit worse). Keep
  per-token absmax.
- asym ternary {-a,0,+b}: -0.0058 vs -0.0085 symmetric = 0.0028 nats better at the same 2 bits + 1 fp16/row.
  Post-hoc only (gamma is trained), so it is a retrain decision, not an artifact patch.
- ce_prec: bf16 logits +4.8e-05, fp16 +2.4e-06 -> head output buffer can be bf16.
- rot_q: rotation does NOT help a flat matrix (0.1409 vs 0.1370 at 4 bits) and halves the error
  (0.1096 vs 0.2087) when one channel is x20. The real-model 0.0335->0.0166 came from outliers. Honest
  mechanism, not a general lever.
- ef_sr: error feedback between 32-wide groups is EXACTLY no gain at one pass (0.0967 both); stochastic
  rounding is worse per draw (0.1629). EF gains need repeated rounding in training.
- fp8_resid: fp8 weights -0.0199 (format, not compression), fp8 3-bit acts +0.001, int16 residual -0.0045,
  int12 +0.0035 -> the whole activation buffer can be int16/12 or bf16 for free.
- approx: tanh GELU -5.7e-08 (free), exp as (1+z/8)^8 +0.0088 (function change, no device saving).
- Plan: T9.3 records the checked/unchecked surface; items answered here should be struck when the plan is
  next edited.
- Dead ends retested on the real weights (`bench/mathlab.py` cases `real_*`, `adam8_log`): ternary tied head
  +0.491 with an LS row scale (was +0.4265) -> the damage is half arithmetic; post-hoc int8 on the codes is
  EXACT (per-row and even per-tensor -8.5e-05) so the 7.04 reading was about the masters, not the codes;
  best cheap repair of the damped masters 1.816 (row-norm matching) vs codes 1.0772 -> still no repair; rank
  96 +3.79 nats; 8-bit Adam state in log2 is 1.0004x fp64 while uint8 of sqrt(v) is 1.032x -> the encoder
  was the bug.
- mathlab now reproduces the shipped model: `artifact_params()` vs `load_compressed` agree to 8e-06 on
  logits; `tests/test_mathlab.py` pins it. Real-weight cases run GELU as tanh (6e-08, 100x faster).
- Trap: decoding 4-bit codes as `(uint8 & 0x0F) - top` underflows to 255 for negative codes; widen to int16
  first. That single bug produced a fake "mean|x| 141 vs 4" divergence and looked like a loader mismatch.
- 3-bit low embedding rows priced on real weights: 7.10 MiB / +0.0064 nats = 0.018 nats/MiB, vs 0.0025
  for the mask. The mask is the instrument; do not write a 3-bit packer. `mathlab --case real_emb_bits`.
- Re-export of a loaded artifact drifted 0.65 nats: gamma = mean|w| counts the zero codes. Fixed by
  keeping a ternary row's own scale in `quantize_ternary`; 0 of 45,568 master rows affected; regression
  test in `tests/test_export.py`.
- `trainer/opt8.py::Adam8`: fp8 e4m3 m + 8-bit log2 v = 2.19 B/param (2.0 GB -> 1.09 GB), 0.990 of fp32
  Adam's excess loss over 14 decades of curvature. Trap: an all-zero v code with span 1 decodes to 1.0,
  which swallows step 1; initial lo must be -30.
- combo retrain is turnkey: `--rung reference --layers 4 --depth 8 --share-attn --int --act-ckpt
  --qat acts`, 13,902,848 params, 380 ms/step, 812 MiB, export 5.83 MiB with shared blocks stored once.
- trainer/opt8.py: Adam8 wired as `--opt opt8`; measured 7,667 vs 10,373 tok/s, peak VRAM 846 vs 1,010 MiB at the reference rung -- capacity lever, +26% step cost from unfused encode/decode passes -- next: run the `opt8` arm only for a model whose fp32 state does not fit.
- trainer/loop.py: `make_optimizer` gained the opt8 branch with a `shortcut:` note that its state does not round-trip through load_ckpt -- screening-only until save/load encodes it -- next: leave as is unless a long opt8 run is scheduled.
- bench/pack_price.py: base-243 / BITCOS / 3:4 all priced on the shipped codes -- the file already deflates to 1.603 b/w against a 1.5847 b/w entropy bound, so every repacking idea is a sub-1% null -- next: do not build a packer; QAT-side sparsity is the only lever that moves block bytes and it costs a retrain.
- trainer/q158.py: pack_bitcos/unpack_bitcos exist and `save_compressed(bitcos=...)` is off by default; measured exact round trip but only -0.6% of block bytes -- next: leave off; revisit only if block bytes ever dominate a much larger model's artifact.
- lesson: my own bench decoded 2-bit codes with a LUT that mapped code 0 to zero instead of -1, inventing a 42% BITCOS win -- decode with the shipping decoder, compress per array as stored, never a concatenated stream.
## T9.2 int8 chunked head: measured, not a speed win
- `--batch 8` reference rung: flat int8 head 266.2 ms / 15,385 tok/s / 1,946 MiB | chunked fp32 334.0 / 12,264 / 1,522 | chunked int8 298.1 / 13,740 / 1,534. The dp4a chunk recovered 36 of 68 ms; still 12% over flat. Closed as capacity-only; residual cost is two `exp` passes over 8,192 logits plus 16 launches, not matmuls.
- Bug met: `torch.randn(..., generator=g)` with a CPU generator on device="cuda" raises `Expected a 'cuda' device type for generator but found 'cpu'` -> build the generator with `device="cuda"`.
- ruff ARG004 on an autograd Function whose weight arg exists only to return its gradient: rename to `_w`; `apply()` is positional so nothing else changes.
- T9.5 closed: dp4a attention forward priced 62.8 ms all-in vs SDPA 14.07 ms forward (4.5x slower). GEMMs are 18.2 of it; per-row int8 scales for q and P are 37.9. Do not write an attention kernel; attention stays SDPA.
## Adam8 kept 61% of AdamW's update on real gradients (fixed 2026-11-23)
- bench/opt8_fidelity.py (real grads, fixed, 30 steps): first build rel L2 0.555 / cos 0.844, delta 0.70x AdamW. Identity encoders in the same path: 1.5e-07 / 1.000000 -> algorithm exact, encoder wrong.
- Cause: v stored in its own log2 domain; exact-zero grads (absent embedding rows) make a group span 30 decades. Group 16/32/128 all gave 0.612 -> the limit is range, not granularity.
- Fix (2 lines, no bytes): encode sqrt(v), square after decode. 0.612 -> 0.018, cos 0.99983, delta 167.14 vs 167.29. Reference step 6,877 tok/s / 847 MiB vs AdamW 10,373 / 1,010.
- Lesson: a lossy optimizer state must be judged on real gradients. The quadratic has no zeros, so a 61% update error scored 0.999.
- Adam8 quality arm (micro/wt2, 3 paired seeds, 700 steps): base 5.5282 | opt8 5.4699, paired -0.0583 (se 0.0621) = null inside the 0.2 gate. Throughput 43.5k -> 30.8k (-29%). Verdict: keep as OOM rescue for >reference models, AdamW stays default.
- F2b done: 3 passes over a fixed 12.0M stream = 2.0128 (46.1 min) vs 2 passes 2.1278, 1 pass 2.4241. Pre-registered: <2.10 compute law, >=2.13 overfitting -> compute law holds, no repetition cost at 3 passes. A fourth pass costs 61 min, not opened.
- Local speed, two items closed by measurement (bench/data_path.py): loader is 0.40 ms warm (0.5% of a 1046 ms step) -- the 171 ms first reading was cold page faults; Shards(cache=True) added but not used by default. SDPA backend: math 1046.3 vs efficient 1053.8 ms at batch 32 with determinism on = no-op; the earlier 1.36x was noise, do not cite it.
- Remaining local perf: chunked-head epilogue (~12% of the chunked path) and fused Adam8 (removes the 29-34% penalty). Both are small kernels: median build 11 min (tools/buildtime.py), not the 2-4 h I quoted.
- Step profile (batch 32 int, 1,025.9 ms): fmha bwd 65.1 | dp4a fwd 53.5 | dW 33.6 | dX 26.2 | fmha fwd 22.8 | fill 21.0 | qacts 16.9 | sgemm 14.0 | qfixed 10.2 | gelu 8.5 | qmax 8.1. No 1.5x is left in kernels/scheduling; FLOP reduction (GQA, ctx, depth) is the only lever left and it costs nats.
- Perf round: GQA built (n_kv) -> -3.7M params at n_kv=2, step unchanged (1,032 vs 1,047 ms) = parameter lever only. bf16/fp16 attention SLOWER (1,522/1,237 vs 1,044). 4-row quantiser kernels neutral (kept: old form under-read rows > 8192). Chunked head does not rescue batch 40 (1,564 ms / 3,354 MiB). The 21 ms of fills was cold start, 0.0 ms warm. Remaining local: 2.7% launch gaps.
- GQA VRAM measured: n_kv 8->2 = -75 MiB at batch 8 (1,820 -> 1,745), -42 MiB at batch 32 (2,249 -> 2,207). Theoretical param shrink 59 MiB, rest is k/v activations. Real but 12x too small to move the 4 GB batch wall.
## Handoff kit: `tools/jobs.py` + `docs/RUNBOOK.md`
- `python -m tools.jobs doctor|list|run <job> [--dry|--yes]` is now the whole loop. Each pending
  experiment is a record with a cost in minutes, a gate and a `next` line; the runner holds the GPU
  lock, tees to `logs/<job>-<stamp>.log`, prints a `VERDICT` computed from the gate, and appends
  `docs/RUNLOG.md` + `logs/results.jsonl`. `--dry` is 20 steps / <=2 seeds and never writes RUNLOG.
- Dry runs found three bugs that a full arm would have hidden behind 40 minutes of GPU:
  `bench/method_screen.py` ignored `--steps` when an arm carried `_steps` (now `--steps` wins, and
  `_steps` is popped unconditionally or it leaks into `TrainCfg`), and the `verify` job's `bash -lc`
  string lost its quotes so pytest read `-k not bit_exact` as a file name (now two plain argv stages).
- Holding the GPU lock inside the runner deadlocked `tests/test_gpulock.py`; `Job.gpu=False` on
  `verify` is the fix. `tests/test_ddp.py` is deselected from `verify` on this box only: Avast
  hijacks the hostname and gloo cannot bind (verified pre-existing in a worktree).
- Kaggle route wired: `kaggle/kernel/train.py::train_argv` now passes `--share-attn` and
  `--qat-emb4`, `tools/kaggle_drive.py push` grew both flags, and jobs `kaggle-ship-combo` /
  `kaggle-ship-emb4` do upload --code-only then push (47,000 steps at global batch 16 = the same
  385M tokens as 94,000 local steps). `Job.remote` makes `--dry` REFUSE those two: a push starts a
  real run and `kaggle kernels` has no cancel subcommand. I found that by doing it: the first
  `run kaggle-ship-combo --dry` actually pushed the 47,000-step combo kernel (it was QUEUED and
  uncancellable), so the combo retrain is now running on Kaggle unasked. Result to be read from
  `kaggle/out`, not from the training loss.
- `verify` is now a real gate: `_pytest_gate` parses the pytest summary (`PYTEST_SUM`), so the
  verdict is PASS: 283 passed, 0 failed instead of the meaningless "ran". `Job.gpu=False` on it,
  otherwise the runner's own lock deadlocks `tests/test_gpulock.py`.
- bench/score.py -- the protocol is now an artifact of the measurement, not a memory. `BPB = nats /
  (bytes/token) / ln2`; the factor 0.3428 is read from the shard manifest (0.237621 tok/byte on
  TinyStories), and a corpus with no byte budget raises instead of borrowing it. Every row is one JSON
  line with the artifact sha256_16, batches, tokens, corpus and tok/byte, appended to logs/scores.jsonl.
  MEASURED on the shipped file: 512 batches = 2,097,152 tokens -> **1.5050 nats +-0.0053 / 0.5159 BPB**,
  sha `78943033c09321ed`, and `bench/artifact_metrics --batches 512` agrees to 4 dp. So the recorded
  1.5042 headline was 0.0008 stale (an earlier revision of the same 30% mask); REPORT.md and
  docs/MEASURED.md now carry 1.5050. Same file at 8 batches reads 1.4869 +-0.0405 -- 7.6x wider, which
  is why 1.4888/1.4596 were quotable for weeks. -- next action: quote only rows from logs/scores.jsonl.
- mathlab case real_emb_cb -- does the shipped 4-bit embedding grid beat the optimal one? NO, and the
  void check is exact: re-quantising the low rows with the shipped absmax grid gives dCE -0.00000, so the
  testbed reproduces the artifact. A per-row 16-level Lloyd codebook (183 KB of fp16 levels) is +0.00503
  nats and uniform 8-bit on the low rows +0.00251 at +1.40 MiB. Mechanism: Lloyd wins L2 per row but
  loses the row maximum, and the linear readout follows the maximum -- so no codebook, no format change.
  LIMIT: 1,024 tokens here cannot resolve <0.005, so these are ties/negatives, not quantified losses;
  a sub-0.005 arm must be scored at 512 batches. test_mathlab pins codebook-beats-uniform-on-L2.
  -- next action: the only cheap post-hoc lever with real upside is fitting the DEPLOYED scales
  (block gammas + embedding row steps) on train shards, then scoring valid; ~1 h build + 15 min GPU.
2026-11-23 symbolic -- PySR on a MEASURED target (bench/symbolic.py): per-row damage-optimal ternary gamma is
  1.6-2.0x absmean (median per tensor 1.70 qkv / 1.90-2.00 proj / 1.60-1.90 w1 / 1.80 w2, damage left 80.03)
  but 4 cheap row features explain only R2 0.178 of it; deploying either the constant (1.7137) or the searched
  form costs +0.1018 / +0.0237 nats paired at 128 batches vs gate -0.0010. Diagonal bound ranks, cannot price.
  Also closes "predict bit allocation from row stats": the mask must be a measured sweep.
  -- next action: T11.5 fit-the-deployed-scales is still the only cheap post-hoc lever; everything else is
  compute or tokens.
- mathdump: `bench/mathdump.py` traces one real step with make_fx under SDPBackend.MATH and emits verified numpy (`_tmp/mathdump/forward_math.py` 317 nodes, `backward_math.py` 661 nodes, 75 aten targets). Agreement: logits 2.2e-04/scale 1.5, loss 5e-06, every grad 2.0e-05 abs / 2.8e-04 rel. Census: 1.019 G-MAC, the tied head's three matmuls are 39%.
- mathdump rewrite passes: CSE removes 28 duplicate expressions and 0 matmul MACs; reassociation finds no cheaper chained order. The step's 1.019 G-MAC is minimal for the functions it computes; cheaper needs a different function, and the tied head is 39% of it.
- Tier 14 written: exact rewrites closed by mathdump, so remaining levers are novel functions. Measured incumbents: GELU tanh dCE -5.7e-08 (free), exp as degree-8 poly +0.00877 nats / 0.474 logit err. T14.1 page head (n_pages=64) at reference, 3 seeds, ~2.4 h, gate +0.02 nats.
- exp replacement CLOSED: real logits kill the polynomial (+21 nats, not +0.009 as on small shapes); exp is 4.1 ms, fused log_softmax 1.58 ms, all multiply-only forms 20-81 ms and 5-17x slower. Softmax elementwise is 0.16% of a step. Squaring forms read as -0.002 nats = flatter distribution, same top-1, not a gain.
- page head CLOSED as a speed lever before the arm: its three matmuls are 40.1 ms of a 1,026 ms step (3.9%) though 39% of MACs, so a 42.7x MAC cut caps at 3.8% time and fails its own >=10% gate.
- T14.3 feasibility CLEARED: `bench/ste_dump.py` dump = 200 wt2 micro steps, ternary QAT, AdamW, 921,600 rows (g,w,m,v,code,lr + measured dw), 44 s, final loss 6.2144. PySR on the adaptive target: analytic m/sqrt(v) R^2 0.7900, PySR 0.9990 at complexity 15 - `0.9027*(m + 0.1119 g)/sqrt(v + (g/4.2017)^2)`. Symbolic search CAN see the update rule; whether a modification trains faster still needs a paired arm.
- rufl/PLR note: `data/ste_dump.npz` is under the ignored `data/` dir; regenerate with `python -m bench.ste_dump dump --steps 200` (44 s), fit with `python -m bench.ste_dump fit` (122 s).
- rule screen (5 rules x 3 paired seeds, 700 steps wt2 micro, ternary QAT, 18 min): adam 5.4106 / 635 steps to target | grad (PySR form) 5.3221, paired -0.0885 se 0.0114, 521 steps (-18%) | clip 5.4101 null | tag +0.0362 | mix +0.4433. Only the gradient term in the normaliser helps, and it misses the 30% gate. RuleAdamW matches torch AdamW to 1.19e-07. NEXT control: update-norm-matched LR, because grad's step is larger and may just be a higher effective LR.
- T15.6a: boundary bump width monotone down, s=0.05 -0.0984 se 0.0108 (494 steps, -23.7%) vs s=0.25 -0.0616. Inside 0.05-0.15 it is a plateau within noise (between-arm se ~0.015). t15.6-ref launched at s=0.05.
- docs/PAPER.md written: working paper with the distilled rule, the boundary surrogate, the composition, Adam8 log2, depth-sharing asymmetry, the negative ledger and the validity limits. Every number names its protocol. 302 lines, ASCII only.
- COMBO overhead is +8.9% per step (adam 90.6 -> 98.6 ms), NOT the +17% I first quoted from arm wall time (that included startup+eval). Fragmentation: grad +2.8%, boundary +5.3%. Triangular exp-free bump saves only 0.55 ms -> it is bandwidth/launches, not exp. torch.compile(reduce-overhead) on the compiled step: 80.73 ms = 1.22x the same eager step, and 1.58x wall clock to target (451x80.7 vs 634x90.6). Compiled trajectories differ slightly (per-step |dL| up to 2.3e-2, 120-step final 1.9e-04) -> compile for SPEED claims only, eager for nats.
- COMBO (grad + boundary 0.5) at micro: adam 5.4050/634 steps | grad 5.3169/518 (-0.0881) | bnd0.5 5.3439/536 (-0.0612) | COMBO 5.2662/451 = -28.9% steps, paired -0.1389 se 0.0103, 93% of the sum of parts. Costs +17%/step -> wall-clock saving 1.20x (quote that, not 1.41x). `python -m bench.rule_screen --rules adam grad --boundary 0.5`. All 3 seeds improved on both arms.
- BOUNDARY STE (T15.6) PAYS at micro: ternary_boundary(w,a,s) in trainer/qat.py, row-normalised so mean grad scale = 1 (a redistribution, not an LR cut). wt2 micro 700 steps 3 seeds: adam 5.4073 / 634 steps | a=0.5 5.3436 / 534 (-15.8%) paired -0.0637 se 0.0091 | a=1.0 5.3717 paired -0.0356. 13.5 min total. `python -m bench.rule_screen --rules adam --boundary 0.5 1.0`. Not tested: reference rung, and combined with the grad rule.
- grad rule controls: LR-matched. Ratio from the dump 1.0777, but the TRUE trajectory ratio is 1.152 (mean per-step |dw|, last 100 of 200 steps, both rules trained). adam at 1.08x = 5.4193 (+0.0087 worse), at 1.152x = 5.4143 (+0.0037 worse) vs plain 5.4106 -> grad's -0.0885/-0.092 is NOT a bigger step. c sweep in (mh + c g): c 0.1119 5.3221 | 0.3 5.3218 | 0.6 5.3251 | 1.2 5.3244 - FLAT, no tuning left. Gate stays uncleared at 18% vs 30%; AdamW stays default.
- rule_screen bug fixed: with only non-adam arms the target was inf and steps-to-target printed 0 for every arm; it now falls back to the first arm's own final loss.
- surrogate (bench/surrogate.py): 45 recorded arms as (knob, class, delta, se, params, corpus, path). LOO: zero predictor MAE 0.3987, ridge 0.4257 (worse), knob-seen 0.0157 (4 arms), new-knob class 0.4323. CONTROL with a synthetic law 0.30*log2(params/4.7): ridge 0.0077 vs zero 0.1622 -> pipeline works, real deltas have no metadata law. Cannot screen a 0.05 gate; rung transfer priced 0.03 nats/octave.
- trajectory surrogate (bench/trajectory.py): 87 logged 700-step runs from logs/rule_*.json. Paired-delta prediction from the curve alone: K=100 mae 0.0517 (p90 0.092), K=200 0.0320 (p90 0.056), K=400 0.0187. 54/54 decisions kept at K=100, 53/54 at K=200 (one near-tie flip). SCOPE: one config/schedule/corpus, rule+boundary arms only. Usable as: judge an arm at 200 steps instead of 700.
- t15.6-ref PASS at reference rung (89.4 min): adam 5.5381/620 | grad 5.4346/477 (-0.1035 se 0.0310) | bnd s=0.05 5.4358/470 (-0.1023 se 0.0316) | COMBO 5.3774/416 (-0.1607 se 0.0333, -32.9% steps, +9.8%/step, 1.36x eager wall clock). Additivity 78% (micro 93%). Both gradient-side tricks GREW with rung; SwiGLU and depth sharing shrank. Not measured: a/s re-sweep at this rung; TinyStories retrain with the rules.
- advisor (bench/advisor.py): leave-one-SETTING-out prediction of a never-run arm's endpoint = 0.025 nats (K=200, target sd 0.0822), vs 0.0357 ridge; diagnostics add nothing once the curve is the control's. Its first proposal (grad c=0) LOST: grad_c0 5.4233 vs grad_c0.1119 5.3278, and inside the boundary arm 5.3210 vs 5.2497 -> c is flat at 0.11/0.3/0.6/1.2 and the fit extrapolated past the edge. Propose only inside the measured box.
- amplitude x width interaction (micro, 3 seeds, means only): best is a=0.5 s=0.05 = 5.2497; a=1.0 s=0.05 5.4197, a=1.0 s=0.02 5.4031 (non-monotone at narrow width); s=0.02 a=0.5 5.2696 (+0.020, inside noise). The reference rung's single point was the right corner.
- rule_screen label bug: plain arms with a swept --grad-c all shared the label "grad", so one overwrote the other; labels are now grad_c0 / grad_c0.1119. Second crash of the same class: the summary used res[args.rules[0]] as its fallback, which no longer exists when every arm has a suffix -> res[next(iter(res))].
- merge_eval (T17.1): post-hoc merging of trained blocks costs +6.03..+6.68 nats on 32 held-out batches (base 1.4914 at 29,639,680 params; best of 8 rules stride/rowmax 7.5228 at 17,048,576). T17.2's 28-pair search CLOSED unbuilt. Depth sharing must be trained in.
- delta proposer (advisor.py delta_targets/delta_loo/advise-delta): target = run minus same-invocation adam, features = setting only. LOO MAE 0.0501 on 78 rows / 16 settings, delta sd 0.0677; ensemble spread collapsed to 0.0000; top picks a=1 s=0.5 (measured +0.10). NUll -> only the curve-conditioned absolute predictor (0.025) works, and only as an early kill.
- amplitude x width in PAPER.md 3.4: a=1.0 s=0.05 = 5.4197 vs a=0.5 s=0.05 = 5.2497, so amplitude is not monotone at narrow width.
- TRANSFER TO NATURAL TEXT (logs/rule_ts_small.json, 3.4 h not 100 min: small rung = 18.4M tokens/seed): TinyStories small 3,000 steps 3 paired seeds -- adam 2.2191/2476 | grad 2.1766/2265 (-0.0425 se 0.0043) | bnd a0.5 s0.05 2.1362/2049 (-0.0829 se 0.0049) | COMBO 2.1068/1864 (-0.1123 se 0.0030, -24.7% steps). Both parts add (combo beats grad by 0.0698, bnd by 0.0294); additivity 90%. Ordering SWAPS by corpus: boundary is the stronger half on stories, grad on wt2.
- rule_screen now writes its JSON before the summary (a summary crash once lost the per-seed rows).
- kaggle v18 (94k steps, global b16 = 770M tokens = 2 epochs, int path): train 1.5612, artifact 8.80 MiB scores 1.5973 vs shipped 1.5050 (+0.092). Same update count as the 1-epoch local run but 2x tokens per update = the measured batch penalty, not a second epoch. Cost 6.13 h quota. RULE: price a Kaggle arm's update count against the batch table before pushing.
- kaggle fetch: `kernels output` pulls EVERY checkpoint (47 x ~260 MB); kill it once ck.pt lands. ck.pt = fp32 masters + opt (355 MB). Export path: fresh TinyLM + load_ckpt + save_compressed (apply_qat BEFORE save_compressed breaks the tern detection -> fp16 blocks, 48 MiB file).
proposer_loop.py:live -- two-phase kill works: 2 iters, both a=1.0 arms killed at 200 steps (~65 s each); deltas right (0.021 pred vs 0.022 true), absolute preds biased -0.20 (traintail vs val) -- never quote absolute preds as vals.
proposer_loop -- database is the memory: it re-proposed grad_bnd1s0.05 (falsified in the LOST c_amp rows); kill rule makes re-buys cheap. c_amp lesson: per-seed rows must survive, summaries are not enough.
run_arm -- --val must be data/shards_wt2_valid (shards_valid = TinyStories, wrong tokenizer -> val ~10.3); rule_screen label now always carries s and c.
proposer_loop --live 10 -- 10 kills 0 keeps (~11 min); 12 cells dead total; remaining 30 candidates all predicted +0.02 worse -> null sweep, stopped by gate rule. UCB sd-term explores dead families (iter 10 picked c-variant of a=1.0 on sd 0.073). Chooser upgrade path: diag features (0.0247 vs 0.0353) when the loop next changes.
bench/dola.py -- DoLa DEAD: early1/2/3 = 5.27/5.47/6.29 vs base 1.4919 (128b); dynamic 7.79 (32b). Early layers score 5-6 nats alone; contrast injects their error. Closed without generation. Gotcha: head_nll does NOT shift -- heldout (x,y) are already aligned; my own [:, :-1] shift produced val 10.3.
trainer/diag.py:91 -- enriched gymnasium row: 6 base + 3xN_linear code stats + 4x(L+1) grad/Adam/cos(g,m) per group + 5 token-loss stats (79 keys at micro); RuleAdamW state keys are m/v, torch AdamW exp_avg -- next: re-collect the 18 diag_gym arms with the enriched rows after RHO-1 finishes (~24 min GPU), refit advisor, compare diag-only LOO MAE vs the 0.0247 baseline.
bench/advisor.py:131 -- diag_feats derives feature names from the row itself (legacy 6 or enriched); old and new rows must never mix in one fit -- re-collect before refitting.
bench/slm_screen.py -- RHO-1 screen run alive on GPU (user watching); my wait was killed, not the run; results land in logs/slm.json.
bench/controller.py:1 -- T14.10 online supervisor harness: live (c,a,s,lr_mult) actions clipped to the measured box, transitions logged; trust gate measured (std quartile MAE 0.0136->0.0068) -- next: GPU queue after RHO-1: diag re-collect (24 min) -> controller falsifier corner/ramp_c/ramp_a 3 seeds (~33 min, gate 0.05 paired) -> lr trust traces (~4 min).
- RHO-1/SLM REJECTED: ctrl 4.9914 vs slm 5.1714, paired +0.1800 (se 0.0061, all 3 seeds worse); logs/slm.json; the screen's printed line has the sign flipped -- trust the JSON.
- Controller falsifier (bench/controller.py, logs/ctrl.json): corner 5.2506 | ramp_c (c 0->1.2) 5.2084 (-0.0422, se 0.0046, below 0.05 gate) | ramp_a (a 1.0->0.5, hard early soft late) 5.1565 (-0.0942, se 0.0039, 24 sigma) -- TIME-VARYING a BEATS the static corner; closed-loop control has headroom. Next: ramp_a horizon/rung confirmation (unasked).
- lr trust traces (logs/ctrl_lr.json, 1 seed): lr08 5.2784 | lr12 5.2586 | lr_delay 5.2688 vs corner 5.2506 -- all within +-0.03, weak lr response as expected.
- Enriched diag re-collected (18 arms, 22 min, logs/diag_gym.json now 99-key rows). Raw 192 diag features OVERFIT (own-curve LOO 0.0246 vs old-6 0.0188); raising lam makes it worse (0.0306 at 3e-2). FIX ADOPTED: diag_summary() 15 aggregates (flip mean/std/max/early-late, near/zero/gamma means, g mean/std, cos(g,m), m/v means, t_p90/t_frac2, flip drift) -> own-curve LOO 0.0144 (K=200), best chooser number yet; ctrl-curve summary 0.0273 ~ no-diag 0.0251.
- bench/advisor.py: design()/control_feats() zero-pad mixed legacy(12)/enriched(192) diag widths into one matrix (crash: inhomogeneous shape (96,)); diag_summary(row, k) added; loo(..., summary=), fit() prints summary rows. tests/test_advisor.py (3). Curve slices shorter than 2*TAIL give an empty prev window -> nan (synthetic-test-only trap).
- bench/rule_screen.py:76 device fix: lg = model(torch.from_numpy(x).to(device)).
- UPDATE RULE EXACTLY RECOVERABLE: replay of data/ste_dump.npz (m1=0.9m+0.1g, v1=0.95v+0.05g^2, bias corr at t=step+1, decoupled wd 0.1) gives R2 1.000000 over 921,600 rows; residual = fp32 rounding (4e-4 at step 0 -> 6e-6 by step 50). bench/ste_engines.py. Earlier R2 0.777 was the bug: pre-step m,v used without replaying the moment update.
- Engine comparison on dw/lr (20k/20k split, logs/ste_engines.json): exact replay 1.000000 | jax refit of PySR form+wd 0.9667 | PySR form 0.9339 (ternary 0.9640; b*g term load-bearing, 0.738 without) | pyoperon 0.1577 | gplearn+sqrt 0.1576 | pysindy poly2 0.1278 | pykan constant. GP engines cannot express m/sqrt(v). feyn has no distribution; AI-Feynman needs FORTRAN.
- ramp_a at small rung (1335 steps, 3 seeds, logs/ctrl_ramp_small.json): corner 4.8238 vs ramp_a 4.8198 = -0.0040 +- 0.0017 (2.4 sigma, 12x under gate). Micro -0.0942 did NOT transfer (24x shrink). Schedule VALUE transfers and grows with rung; schedule SHAPE does not.
- Installed (user permission): gplearn 0.4.3, pyoperon 0.6.1 (import pyoperon), pykan 0.2.8 (import kan), pysindy 2.1.0, jax 0.12.1. feyn unavailable.
- rule_grad arm (PySR normaliser in AdamW) at micro/wt2 700 steps, 3 paired seeds: adam 5.4112 | grad 5.3190 = -0.0923 (se 0.0046), 637 -> 518 steps to target. PASSES the 0.05 gate. LR-matched control (adam lr 1.2x) 5.4132 = +0.0020, so the win is the DIRECTION, not the bigger step. logs/rule_pyrule.json, logs/rule_lr12.json. Transfer to the small rung NOT tested (45 min).
- bench/rule_geometry.py (first-order screen on the real dump, replay residual 9.3e-05): grad has cos(u,g) 0.2883 -> 0.4872, |u| +20.7%, descent 1.56x adam, and the gain sits entirely in the top |g| quintile (1.58x) -> a high-gradient-coordinate response, not a denoiser. `mix` scores highest (2.91x) and would train worse: a first-order screen cannot decide a rule.
- bench/symbolic_chooser.py: the endpoint is a 2-term law. 105 runs/17 settings, K=200, LOO by setting: tail 0.7399 | linear extrapolation 0.8824 | OLS on 8 features 0.0169 | 1.20*t + 70.6*sl - 1.71 with per-fold constant refit 0.0133. Self-tests: synthetic law + 0.01 noise recovered at 0.0084, permuted target 0.49 (tests/test_symbolic_chooser.py). Consequence: the endpoint does not need the diag MLP; its remaining value would be in settings a law cannot see.
- Bugs found by those self-tests: a boolean array used as a list index, and sympy literals being Numbers not Symbols so "refit constants" refit nothing (the first 0.0123 was a fixed-constant number).
- bench/depth_law.py on ck.pt-090000.pt: V_l(s)=mean((2g-1)^2) spread over 34 matrices is 1.03x at s=0.25 (0.659-0.704), so equalising per-layer boundary amplitude returns a_l 0.496-0.497. A depth-dependent s(l)/a(l) has nothing to correct: closed by derivation, no arm needed.
- flip law from logs/diag_gym.json (8,064 rows, 16 layers, 18 runs): flip = 0.3555 * near^0.826 * (1-tau)^0.671, MAE 0.021, corr 0.727, leave-one-run-out 0.024, permuted control corr 0.006. Flips are sublinear in band mass and front-loaded in time -- same shape as ramp_a beating the static corner.
- bench/rule_math.py: u = (a + c x)/sqrt(1+(x/b)^2) with x=g/sqrt(v), a=m/sqrt(v); v cancels. r(0)=1, r(inf)=c*b=0.4702, crossover x*=2acb^2/(a^2-c^2b^2)=5.0723 (numeric 5.0725), peak 1.105 at x=1.98. The rule IS Adam with a soft trust region on g>5*sqrt(v). No N/d/T in the form, so a closed-form scale-transfer law does not exist here.
- tests/test_rule_math.py pins the identity against trainer/steopt.py plus both limits; the first version of the test had a stray sqrt(v) factor, and the first closed form for the crossover was wrong (4.62 vs 5.07) until dp/dx was solved properly.
- Rule mechanism corrected by measurement (late-step coords of data/ste_dump.npz): |u|/|adam| = 1.087 (numerator 1.126, denominator 0.974), corr(change, g) = 0.557, corr(change, m) = 0.000, cos(u,g) 0.0369 -> 0.2733, and only 1.3% of coordinates sit above the crossover x*=5.07 (median x 0.55). The rule is Adam PLUS a bounded gradient-direction term; the 0.47 cap is a consequence, not the mechanism. An lr-matched control cannot reproduce a direction change.
- Approximation under test: (g/b)^2 in the denominator only rescales by sqrt(1+(x/b)^2) = 1.012 at median x, so `aug` = (m + c g)/sqrt(v) should keep most of the gain for one fewer op. trainer/steopt.py RULES gained "aug"; bench/rule_screen.py RULES gained it too.
- APPROXIMATION CONFIRMED (logs/rule_aug.json, micro/wt2 700 steps, 3 paired seeds): adam 5.4108 (635 steps) | grad 5.3279 -0.0829 (se 0.0084) 522 steps | aug=(m+c g)/sqrt(v) 5.3257 -0.0851 (se 0.0123) 522 steps. Dropping the (g/b)^2 denominator term is a tie, so the fitted b can go: the rule reduces to Adam + c * RMS-normalised gradient.
- data/ste_dump.npz came from an ADAMW run (adam replay residual 5.78e-05 vs grad form 6.99e-02), so the LS optimum of c on it is 0 (c* = -0.00003). PySR was reparameterising Adam's own update (R2 0.9990); 0.1119 is a by-product of the fit, and only val can settle c.
- c sweep on `aug` (logs/rule_caug.json, micro/wt2 700 steps, 3 paired seeds, vs that run's adam 5.4108): c=0.06 5.3367 (-0.0741 se 0.0046) 634 steps | c=0.1119 5.3178 (-0.0930 se 0.0121) 620 | c=0.25 5.3265 (-0.0843 se 0.0084) 625 | c=0.5 5.7239 (+0.3132) never reaches target. Interior plateau 0.06-0.25, collapse above ~0.3; the PySR by-product constant sits inside the plateau.
- Repeatability of the SAME arm across processes is ~0.008 nats (aug c=0.1119: 5.3257 in logs/rule_aug.json vs 5.3178 in logs/rule_caug.json), the same size as the gap between c=0.1119 and c=0.25 -- so the optimum's exact location is not resolvable, and that caveat belongs next to the number.
- Paper status recorded (plan Tier 19): docs/PAPER.md is 357 lines but has NO benchmark axis -- every quality number is nats on two small corpora. Reviewer-killers listed: nats-only, one corpus family for most arms, n=3 seeds with two c-plateau numbers inside 0.008 same-arm repeatability, novelty overlaps to cite (Muennighoff 2023 repetition, BitNet ternary QAT, ALBERT/UT depth sharing). Scope verdict: workshop paper as it stands; main conference needs P19.1 (lm_eval on the shipped artifact, 1 day, no training) and P19.2 (grad+combo at TinyStories reference on Kaggle, ~3.1 h quota).
- Plan Tier 20 written (2026-11-25): the user's 25-problem closed-form map triaged with status codes ANSWERED / PRICED / BLOCKED / OUT. 11 of 25 are already answered or blocked by a measured result (A1 uP law needs 4+ rungs and the ladder fit does not transfer; B7 layer-wise bits already at the corner via Lagrange; B12 KV 2-bit has no payoff on a launch-bound 4 GB box; C19 repetition law closed for 1-3 passes; D24 merged into T13.3; D25 needs Russian+code corpora). Six PRICED under 2 h: A3 c* vs beta1 (27 min), A5 freeze law (1 h + arm), C20 early exit (1 h, real speed payoff), B11 flatness (~30 min), C17 grokking (~1 h), B8 V sweep (~90 min). Also noted: A2's premise "gap to fp16" is 0.0096 nats here, not 0.04-0.07.
- Plan Tier 21 written (2026-11-25): seven open problems with costs, gates and falsifiers -- P21.1 ternary threshold t* from a zero-inflated mixture (CPU, then 1 arm), P21.2 is `aug` about ternary or about stale v (30 min), P21.3 flip-rate bit allocation vs Fisher (CPU 1 h), P21.4 flatness at equal loss (40 min), P21.5 ternary PTQ of a real fp16 model with gamma-only polish (Pythia-160M downloaded, 360 MB in 33 s), P21.6 loop placement, P21.7 noise scale ternary vs fp16. Plus a "closed -- do not retry" table with the number that closed each idea (entropy coding 0.7%, KV 0.1% of allocator, lr laws 3 rungs and non-transferring ladder, MoE 3.6-12x per active FLOP, ARM unverifiable here).
- data/hf/pythia-160m = 360 MB (config, model.safetensors, tokenizer.json, tokenizer_config, special_tokens_map). safetensors 0.8.0 and tokenizers 0.15.2 were already installed, so no new dependencies for P21.5.
- T21.1 ternary dead zone MEASURED and CLOSED: bench/thresh_law.py (34 matrices of ck.pt-090000.pt, LS-refit per-row gamma) gives t* mean 0.897 sd 0.058 (range 0.76 emb/pos to 1.00 blocks.0/2.proj), corr(t*, zero frac) +0.902, corr(t*, log-kurt) -0.587, MSE gain vs t=0.5 mean 18.2% max 27.0%. On val (logs/rule_thresh.json, micro/wt2 700 steps, 3 seeds): t=0.5 5.4142 (634 steps) | t=0.75 5.4123 | t=0.9 5.4151 -> NULL. Second time an MSE optimum failed to move val (gamma* gave -15% MSE and val 3.7277). Rule: under QAT the master's reconstruction error is not the objective.
- trainer/qat.py ternary_ste/ternary_boundary gained `t` (dead zone in units of gamma), QATLinear/QATActLinear/apply_qat gained `thresh`; bench/rule_screen.py gained --thresh (label suffix _t<t>) and --no-qat (T21.2). Test tests/test_qat.py::test_a_wider_dead_zone_zeroes_more_of_the_row pins t=0.5 to quantize_ternary bit for bit.
- T21.2 ANSWERED: `aug` is NOT a quantisation effect. Plain fp32 (no QAT, --no-qat), micro/wt2 700 steps, 3 paired seeds: adam 5.7670 (626 steps) | aug 5.6780 (-0.0891, sd 0.0257, se 0.0148) 490 steps. Same size as the ternary result (-0.0851), so the mechanism is stale second moments and the citation is a general optimizer claim. fp16 replication is the remaining test (needs autocast + grad scaler).
bench/pythia_obs.py: OBS with exact calibration Hessian gains only 1.04-1.16x output error on layer 0 -> a solver's PPL ceiling is 1.3x vs the measured 5,300x collapse; solver class DEAD, post-hoc only QAT or int8.
bench/pythia_ppl.py: Pythia-160M WT2 full test -- fp32 26.759 | int8 26.906 | int4 91.1 | ternary 142,036.8 | LS scale 322,919 (4th 'MSE-optimal scale is worse' instance) | l0 int8 23,501.9 | l0-l2 int8 9,846.7 (still 368x fp32) -> capacity-bound, not solver-bound.
bench/hfmodel.py: GPT-NeoX qkv is interleaved per head and rotary is HALF-SPLIT (channel i vs i+rd/2); interleaved pairs give NLL 6.28 vs the correct 3.683138. Loader now batch-aware (B) with a _grab hook for calibration activations.
tools/bench_lint.py: 3 static checks for bug classes ruff cannot see (corpus mismatch, summary-before-JSON, missing encoding); 0 findings on the tree, 3 tests.
Gotcha: a whole-tree scan counts _tmp/ and kaggle/out/ copies of trainer/ as duplicates -- exclude them, they are untracked and imported by nothing.
python -m tools.jobs doctor now runs tools.bench_lint --strict and exits 1 on a finding; self-tested (a crafted bad module in bench/ makes it exit 1, removing it exits 0).
bench/windows.py: three-window screen beats the one-number screen at every K (K=200 MAE 0.0312->0.0280, p90 0.0806->0.0691) -- adopt it.
bench/windows.py: kept arms' gap is 86% formed in the first seventh of the run (-0.0942 of -0.1098) -- early kill reads a real effect.
bench/windows.py: 2 seeds reproduce the 3-seed keep/kill call 100% on 25 arms; 1 seed is wrong 6.7% of the time on arms within one gate. Two-seed screens from now on.
Repeatability floor 0.008 nats (aug c=0.1119 measured twice): no claim below that is real.
Lesson: standardising the intercept column (sd 0, scaled by 1e-12) inflated the MAE 2.4x; always keep the intercept unscaled in a ridge fit.
bench/control_cache.py -- 44,505 banked control seed-steps = 63.6 arm-equivalents; default micro control trained 8 times, spread 0.0092 sd 0.0027 -- reuse it.
bench/control_cache.py -- determinism ON: two 60-step runs bit-identical; OFF: vals 0.0057 apart, curve max diff 0.1896 -- noise is reduction scheduling.
bench/control_cache.py -- determinism shifts the level (+0.0115 at 200 steps micro), so `deterministic` is in the cache key and absolute vals never cross the flag.
bench/rule_screen.py -- cache: 4 seed-runs 28 s -> 6 s, identical vals; --fresh / --cache "" / --no-deterministic.
trainer/sketch.py -- +-1 fold sketch, k floats/tensor/step; cos error 0.044 at k=32; 22.06 ms per diag step at reference; raw per-step g would be 83 GB/run -- next: M10.1 re-collect diag_gym with --sketch (22 min GPU), gate LOO <= 0.0125
docs/MEASURED.md: bounded telemetry section; PLAN M10 -- sketch built, payoff parked behind a gate
bench/decay_law.py -- 138 curves: power law rmse/sd 0.1892 vs exponential 0.3354; tau from a 100-step prefix matches the full run 0% of the time -- next: ship the power form in the streaming fit, stop quoting tau as an early summary
bench/kill_gate.py -- keep if d < -1.5*se loses 0 true wins and drops 3 bad keeps, -9.4% spend; banked sample is win-heavy -- next: put m=1.5 into the proposer's gate
A3: lzma -9 on the model's own scored prefix = 0.2049 BPB vs model 0.5159 -- xz wins 2.52x on TinyStories; quote beside every BPB claim -- next: same comparison on WikiText text
M10.1 CLOSED (capability only): sketch adds 0.0032 LOO on curve+diag (0.0228 vs 0.0255 run-out; arm-out 0.0253 vs 0.0285), gate was 0.0125 -- next: leave it, do not plumb into advisor
trainer/diag.py resid_stats -> h_std{i}/h_spike{i} behind --acts; NaN when unmeasured (vp rule) -- next: one 22-min re-collect to test it, unasked
diag.py: v{g} stored ||exp_avg_sq||, so trust ratio computed NOWHERE -> s{g}=||sqrt(v)|| added; x_mean/x_hi/x_lo census vs the 5.07 crossover; sr = ||m||/||sqrt(v)||.
diag.py: p_max/p_ent from the diag step's existing logits; head is near one-hot (E[p(1-p)] 3.09e-08) = why closed forms priced damage at 1e-11.
diag.py: fb = sum(dcode)/count(dcode!=0) separates churn from commitment; tested by zeroing half of each row (codes 1 -> 0, fb = -1).
diag.py: per-group dw_mean/dw_max/dw_spread (upd was global only) and t{g}/gtail gradient heavy tail. Gate for the shared 22-min re-collect: all LOO <= 0.0200 (now 0.0228), leave-one-arm <= 0.0225 (now 0.0253).
- [[A2]] advisor calibration: spearman(spread,|err|) +0.441 at K=100 with the 15 summary features, -0.018 raw -> spread is an error bar only after summarisation.
- [[A3]] model 0.5159 bits/byte vs lzma 1.6389 on the same 8.83M-byte held-out prefix -> 3.2x better than the best generic compressor.
- [[M1]] corr(w^2,g^2) mean +0.012 (36 tensors) -> curvature is orthogonal to magnitude; that is why gamma* (15% better MSE) moves val 1.5042 -> 3.7277.
- [[A1]] proposer kill gate is now min(0.05, max(0.02, 1.5*se)); at 1.5 se every true win survived and 3 bad arms died.
- [[A4]] power-law shape fit on a prefix loses to the ridge (paired MAE 0.0758 vs 0.0517 at K=100) -> closed.
small/wt2 1335s: grad -0.1005 | bnd(a.5,s.05) -0.1051 | stacked -0.1861 (se .0006), steps 1281->871.
  micro stacked -0.1535. Both additive at two rungs. --boundary sets AMPLITUDE, --boundary-s the width:
  a .05/s .25 gives only -0.023. Next: reference-rung arm before any retrain.
## Cost bookkeeping (measured 2026-11-25, replaces the estimates)
Reference-rung arm on wt2, int path, 1335 steps = 978 s per seed-run, against the 490 s that
tools/jobs.py assumed -> every registered local estimate is 2x low (fixed cost per run ~45 s is
on top for the micro arms). Kaggle: 3.1 h wall and 6.2 quota-h per push, 25.5 quota-h left.
Local registered queue ~12 h corrected; build-only backlog ~2-4 days CPU; artifact levers = 3 pushes.
## T11.5 post-hoc scale refit (measured 2026-11-25)
bench/fit_scales.py: codes fixed, 54,272 row scales fitted on data/shards_full, scored on data/shards_valid.
200 steps -0.0109 | 200 clamped +-5% -0.0123 | 600 clamped -0.0152 | 1500 clamped -0.0158 (1.4893 nats,
0.5105 BPB, top-1 61.28%) at IDENTICAL bytes: patch_npz rewrites only the |gamma / |scale arrays
(7,813,473 vs 7,812,863). Greedy distinct-3 0.980 -> 0.865, but a +-1.2% random jitter that scores
WORSE (1.5065) also drops it to 0.924, and top-k sampling is neutral for both -> greedy is chaos, not
evidence. Kept as model_ref_scales_d0.05_1500.npz; shipped name untouched until asked.
Metric rule added: a decoder-quality metric must react to a perturbation that cannot improve the model
before its reaction to a fitted one is believed.
## Round 2026-11-25 pm (measured)
- vocab 4096 CLOSED: micro/wt2_v4k 700 steps 3 seeds val 4.9320 -> 2.1038 BPB vs 8192's 1.9435 at equal
  steps. The 4096 tokenizer fragments text (3.38 bytes/token vs 4.01) so it reads less text per step.
  Prize was ~0.008 nats of bytes. Do not re-run; no equal-bytes arm.
- T11.5 checks: OOD wt103 -0.0046 nats (same sign); optimal temperature T=1.00 for BOTH artifacts
  (so not a sharpening artifact); diagonal Fisher bound predicts +0.0014 against measured -0.0154 at
  |dw|/|w| = 0.0322 -> sixth instance, sign wrong. All gain is off-diagonal.
- GQA TinyStories small (3662 steps, 22.5M tokens, 2 seeds): int_15m 2.3427 vs gqa2_15m 2.3312,
  paired -0.0114 se 0.0067, -12.5% params, no speed cost. Two corpora agree; adopt n_kv=2.
## The arithmetic arm (measured 2026-11-25)
- micro rung 5,313,024 params on `data/math/shards_train` (9.83M tokens, one pass), `--qat acts --opt
  rule_grad --boundary 0.5 0.05 --int`: val 0.5275 -> 0.3651, 341.6 s, 878 MiB.
- SCORING TRAP (4th): fp32 masters of a `--qat` run AND a ternary `save_compressed` export both read as
  garbage (EM 0.010). The trained function is the QAT forward: `apply_qat(model, "token",
  boundary=(0.5, 0.05))` after `load_ckpt`. `bench/gsm8k.py --ckpt --rung micro --int --qat acts
  --boundary 0.5 0.05` is the only honest scoring path.
- RESULT: EM 0.010, but the model's own `EXPR:` evaluates to the gold number 80/80 and its `ANSWER:` is
  wrong 80/80 (1d/2d/3d all 0.0). The parse and the operator are learned; the digit arithmetic is not.
- T22.2 tool: EM 0.010 -> **0.990** on 100 held-out questions, same 48 tokens. Real GSM8K: 0.000 both
  ways. Next lever is data shape (GSM8K-like prose), not more steps on six templates.
- GSM8K-shaped generator (8 templates, 250k records, 27.35M tokens) trains tool EM 1.000 synthetic but
  0.000 on real GSM8K; real-only and mixed arms are 0.000 too, and the dump shows why: arm A ignores the
  question and emits a template problem, arms C/D condition but loop arithmetically ("EXPR: 9999-999").
  Verdict: capacity+human-prose gap, not grammar. `bench.gsm8k --dump N` is the diagnostic that settled it.
## Distil to math (measured 2026-11-25)
Symbolic target: grammar 1.00 valid at every arm, mapping 0.00-0.02 held out. Small number alphabet does not help.
13M memorises 46% of 4171 rows (0.02 held out); with fresh numbers it cannot compile. Synthetic templates = 1.000.
Next lever is capacity/data volume, not format.
- bench/knn_math.py: parameter-free retrieval on the 4171 distilled rows, self excluded, gives EM
  0.015 (top-1) / 0.044 (top-5 oracle); 3302 distinct expressions among 4171 rows. 13M model held-out
  0.02 = the retrieval floor, so the wall is data structure, not capacity. Success only on
  near-duplicate phrasings (sim >= 0.9 -> 0.25, n 24). Next: repeat the structure (TinyGSM /
  OpenMathInstruct-2) or enumerate templates and let the model rank (T13.8).
## Part III class B (measured 2026-11-26)
- `bench/math_b.py` + 4 tests. M2 CONSISTENT at the early noise scale only (late noise predicts a
  bucket that measures +0.1880 worse). M6 NO COMPOUNDING (1.078 vs naive 16.32). M7 formula exact per
  element, allocator 1.56x. M8 CLOSED: step ratio 1.1121 prices +0.0011 nats vs measured -0.0851.
  M9 law in trend: S=1/8/32/128/512/3302/4171 -> EM .989/.766/.595/.301/.319/.042/.039, 128->512
  inverts on 3 seeds; real corpus floor 0.015 at S=3302.
- M9 without per-template wording gives 0.000 everywhere: similarity needs a wording signal.
- Next: T22.11 candidate enumeration is the only route with arithmetic left (T22.12 needs a corpus
  whose structural uniqueness is far below 0.79).
## Symbolic regression engines: the control kills the whole class (measured 2026-11-26)
- Every constant the stack produced matches a 3-node form of pi, e, sqrt2 and small integers at 1e-3.
  The control matched **12/12 random targets** at the same tolerance, so those matches mean nothing.
  At 1e-6 and 1e-9 nothing matches, and nothing can: our constants have four significant digits.
  `bench/ries.py --control 12`, 6 min 40 s.
- Exhaustive enumeration (`bench/sym_search.py`, complete to a node bound, two fitted parameters) leaves
  two approximations and no laws: `MRE ~ 94/sqrt(L) - 8.8` (12.9% rel rmse) and
  `EM ~ 0.98 - 0.115*log S` (15.5%), against shuffled controls at 0.45-0.46. Every better-fitting form
  uses 4+ nodes on 7 points and is algebraically meaningless.
- gplearn, a different engine family, matches the plateau on the quantiser table (0.0521 vs 0.0487) and
  is worse on the transfer table (0.2231 vs 0.1553). Two engines agreeing on where they stop is the
  resolution floor of a 7-point table, not a discovered law.
- Blocked engines: `dsr` needs TF1 (dead on 3.14), AI-Feynman needs FORTRAN, `feyn` has no wheel,
  TuringBot is commercial, SymbolicRegressionPackage needs Mathematica. HeuristicLab is .NET and
  installable but is the same enumeration class already run.
- RULE: an inverse search whose control hits 100% at the tolerance of interest cannot falsify anything.
  Identifiability needs the quantity known to more digits than the search tolerance.
## Candidate enumeration priced (measured 2026-11-26)
- `bench/enum_math.py`: 2-node formulas over the question's numbers reach the gold value in 91.7% of
  the 4,171 distilled GSM8K rows, at a median of 4,064 distinct values per row (uncapped probe
  agrees: 4,064 / max 14,482). A wrong answer is reachable in 76.4% of rows. The ranker is the whole
  problem; the enumerator is not.
- value coverage overstates structural coverage 2x (44.3% of golds are <=2 nodes, 91.7% of values
  are reachable); 22% of hits are trivial (gold equals a number already in the question).
- `docs/MATH.md` written: tier 0 useful (16 rows), tier 1 trivia/insight (16 rows), and the six
  classes of unanswerable question with their closing numbers.
## Candidate ranker (measured 2026-11-26)
- bench/enum_rank.py, 800 rows, set = 2-node reachable values + 11 constants (median 4,000, cap 4,000).
- recall@1 / @8 / @32: knn 0.0123 / 0.1341 / 0.3995 | trivial 0.0014 / 0.1395 / 0.3926 | plausible
  0.0178 / 0.0807 / 0.2298 | both 0.0233 / 0.0903 / 0.3037 | random 0.0003 / 0.0023 / 0.0092.
- Without constants the set is median 102 and everything rises (knn 0.0229 / 0.1298 / 0.5267).
- Self-check: knn @1 brackets the 0.015 retrieval floor -> ordering machinery is right.
- Consequence: pool recall is NOT the obstacle (0.40 inside k=32); ordering is. A perfect ranker of the
  top 32 would score 0.40 EM vs the 0.015 greedy floor.
## Constant vs statistic (measured 2026-11-26)
- E|g|/rms(g) over 36 tensors: mean 0.5869, spread 2.71x (0.2831-0.7678); Gaussian would be 0.7979.
- c plateau on val: 0.06-0.25 all within 0.019 nats = 4.2x in c that costs nothing.
- Statistic narrower than plateau => lever 3 CLOSED unmeasurable by construction. LARS trust ratio
  degenerate here (u carries 1/sqrt(v), ratio runs to 1e12).
## Rank law (measured 2026-11-26)
- Gold rank under a ranker: geometric head. Fit p at k=32, predict k=1/k=8: max err 0.012-0.022 over
  five rankers. p = knn 0.0158 | trivial 0.0155 | plausible 0.0081 | both 0.0112 | random 0.0003.
- Tail is heavier: mean rank 228 (observed) vs 63 (geometric) at a 4,000-wide set; agrees at 102 wide
  (58 vs 43). Head law only, k <= ~32.
- knn concentrates 4,000 values into ~230 plausible slots => a scorer orders hundreds, not thousands.
- enum_score.py: model log-prob on `EXPR:` doubles mid-rank recall (@8 0.205 vs 0.131 knn) but @1 0.0164
  = retrieval floor -> reranker not solver; T22.11 argmax closed, T22.3 search+check ceiling 0.45 EM.
- patch_delta controls PASS: fitted -0.0065 vs base, magnitude-matched noise +0.0097; both files
  calibrated at T=1.00 and the patch wins at every T. 0.0282 nats/MiB, best rate measured.
- HVP prices the scale refit exactly: pred -0.01549 vs measured -0.01555 (16 batches), shuffled
  control +0.03314. lin alone 1.84x too big, curvature cancels 47.9% -> the diagonal Fisher bound
  was never its approximation. Tests pin the small-perturbation regime and its break at 60%.
- CG-Newton on HVPs (4 batches, 20 iters): predicted -0.0454, measured -0.0011 at 512 batches =
  40x mispriced, while the SAME instrument prices the Adam scale step to 6e-05. It follows
  surrogate low-curvature directions = sample noise. Pricing YES, optimising NO. Route CLOSED.
- bench/diversity.py: distinct-n at 400 tokens has 1-2% headroom, so the 4-bit embedding (+0.0120 nats) is invisible to it at 8/16/64 samples (t +0.3 at n=64, sign not stable); the jitter control reads BETWEEN the two real files, so the instrument is out of range, not the damage absent. forward_cached is 3.89x faster than re-running the prefix when the input grows from a short prompt (6.7 s -> 1.7 s per 100 tokens).
- Level law cross-checks on logs/results.jsonl (163 runs, 6 settings): 1-NN on the mean of the first 200 steps 0.5644 vs chance 0.3900, perm p 0.0020.
kaggle v24 (26.5M, 72k steps, 590M tok): scored 1.7731 nats = +0.268 vs shipped, dominated; v16 baseline is also ~0.4 behind locally -> next kaggle spend is an attribution run (local recipe, 12k steps, 1.5 quota-h), not cfg_v25.
trainer/export.py: tern set was isinstance(nn.Linear) -> a QAT-wrapped model exported every block as fp16 (42.3 vs 5.55 MiB); now duck-typed, test added.
trainer/train.py:215 -- --batch is per process: gpus 2 + batch 8 = global 16, which is the Kaggle deficit (v24 artifact 1.7731 vs shipped 1.5050) -- Kaggle kernels must pass --batch 4
trainer/export.py --865ad4a: the ternary set was isinstance(nn.Linear), so a QAT-wrapped model shipped fp16 (42.3 vs 8.102 MiB) -- print a file size in any export script before trusting it
bench/refit_codes.py:30 -- a code flip moves a weight by gamma (row max), mean gamma 0.041964 vs the helpful rank-2 correction mean|dW| 0.001793 = 23.4x coarser (14.7-37.7x per matrix); first-order flips 1.4703->9.3423 nats, with a backtracking line search 1.4703->3.6715 (batch loss still fell) -- zero-byte repair ends at the stored scales -- next: real-GSM8K structure enumeration
bench/enum_real.py:54 -- real GSM8K golds: median 7 nodes, 0.112 at <=3; value search reaches 0.146/0.562/0.771 at depth 1/2/3 with median candidate sets 21/910/2.0M -- search explodes exactly where it would help -- next: only a corpus that contains the language->tree step is left
bench/vram_law.py -- peak = 12.1 B/param + 65.0 B per B*S*d*L element + 15.9 B per logit + 20 MiB; LOO 18.3 MiB on 3,103 (0.6%) over 10 arms to 70.4M; 147M endpoint fits at global batch 4 only -- next: checkpointing buys the batch back if that run is ever made
bench/speed_law.py -- fp32 ms = 0.483/G-MAC + 10.02/k-token + 14.8 (LOO 31.8 on 803 ms); int recipe 0.233 + 1.26 + 92.7, slope 0.485x, intercept = quantiser launches; 147M endpoint 14.5 days fp32 vs 8.4 days int at b4. Real run = 1.73x the harness step: determinism 22%, rule 10%, loop 5% -- next: that 1.73x is the biggest local speed lever left
bench/tokens_law.py -- nats = 0.6134 + 2.4417*D^-0.1514 (LOO 0.018 above 82M); doubling worth -0.128@100M, -0.103@400M; anneal worth 0.12 nats (mid-run law misses the 368M point by that); 3 points do not identify it -- next: epoch 2 at 385M is a ~0.10 nats prediction (12 h test)
bench/mre_law.py -- MRE = (k/2L)*P_in*sqrt(pi/2) + clip, k = min(4, 1+0.4log2 L); measured ladder matched within 1.5% at 64/255 levels, 14% at L=4 (heavy tails); the sqrt law was the wrong family
bench/mre_law.py::k_star -- optimal grid half-width 1.35..3.10 sigma for L 2..255; deployed rule optimal to 8 levels, 18.6% wide at 255 (embedding only), worth ~0.0002 nats => not pursued
bench/energy.py -- idle 23.5-24.4 W; int path 6.586 mJ/token total, 3.378 marginal, lever stack 6.680/3.775; 385M epoch = 0.36 kWh -- J/nat needs a loss rate, not quoted
bench/kv_rank.py -- K 99% energy rank 10/64 (95% at rank 1), V 40/64; layer-0 K r=16 moves scores 0.13% -> K half cheap to try, V needs an arm -- next: K-only latent arm (40 min) if wanted
bench/kv_rank.py bug -- .transpose(-3,-2).reshape(-1,hd) merged tokens into batch (reported K 50.5, V 25.5 = opposite conclusion); batched SVD slices with [:, :r] hit the batch dim -- keep t.reshape(-1, t.shape[-2], t.shape[-1])
A10 closed FAIL: relative-weight-noise drift is 26-32x higher on the ternary artifact than on fp32 Pythia (flat over 0.2-10%, linear in sigma) and reverses at sigma 0.4 (shipped +5.0% NLL vs +12.2%) -- an architecture statistic, not a ternary readiness test. bench/ready.py.
K3 closed PASS: int8 KV costs +0.000033 nats at -74% cache bytes (262k paired tokens); 4-bit +0.002729 at -86% still passes, 3-bit +0.0186 fails. 1-bit control +0.346 proves the patch reaches attention. bench/kv_int8.py + tests/test_kv_int8.py.
trainer/csrc/rule_step.cu + trainer/rulestep.py -- fused optimiser: step 280.8 -> 204.3 ms (1.37x), optimizer 24.6 -> 1.8 ms/step, launches 5,488 -> 1,095; matches torch to 1.4e-07/step, 200-step val gap +0.0011 vs 0.0055 spread. Next: _IntLinearBackward 21 + quantiser trio ~8 ms/step.

- int-vs-fp32 numeric probes (2026-11-26): `int_linear` fwd/dx matched fp32 exactly and dw to 1.3% on all four shapes incl. GQA `kv` (256,512); tiny 4-arm synthetic (V64 d64 200 steps) int+GQA learns (0.0224 vs 0.0213); forward int cost on trained models = MHA -0.0004 nats, GQA +0.0416 nats and ALL of it from `int_head` (gemm -0.0006). 30-step probe at recipe LR 1.5e-3 collapses BOTH arms on a mid-run checkpoint (2.29 -> 5.62 fp32), so that instrument cannot judge int. Ternary code error: shipped 0.54-0.65 uniform, v25 0.087-0.80 (blocks.0.kv worst). No code bug found; my earlier "int+GQA kernel bug" claim is unsupported.
Fused rule kernel x int path: STALLS and is now guarded off. --int + rule_adam/rule_grad/rule_aug (fused on) sits at 7.57-7.75 nats at step 200; --int + adamw 4.11, --int + rule_adam on the torch path 4.12, no-int + rule_adam fused 3.85. Kernel is API-correct: persistent-state probe against the torch formula over 20 steps reads 3.3e-06 on dense / int8-like / tiny / denormal gradients, and no stream exists in the int path. Cost of the guard: int throughput 18.2k -> 13.7k tok/s. Kaggle v24/v25 ran int:True with opt:rule_grad, i.e. exactly this combination. trainer/loop.py::make_optimizer sets mode None when cfg.int_gemm; tests/test_steopt_rules.py.

## 2026-11-26 -- int+fused-rule stall: the int8 HEAD cache, not the kernel
- `trainer/model.py::TinyLM._head` keyed its int8 pack on `m._version` only; a `rule_step.cu` write never
  bumps it, so the head kept its step-0 scale. Key is now `(m._version, rulestep.WEIGHT_EPOCH[0])`.
- Found by: bit-identical weights, train-mode loss 8.5708 vs 8.4379, eval-mode equal to 6 dp; a fresh
  model with a copied state_dict read the torch value; dropping `_intp` changed nothing.
- Optimizer exonerated by replay (6 identical gradient sets: 3.6e-07; fp32 2.4e-07). Three of my probes
  were vacuous because their reference formula omitted `mm = b1*m + (1-b1)*g`.
- After the fix: `--int --opt rule_adam` 200 steps 4.2281 -> 4.0387, 16,220 tok/s (was 7.7452).
- Guard `if cfg.int_gemm: opt.mode = None` removed. Test
  `tests/test_steopt_rules.py::test_a_fused_weight_write_does_not_leave_a_stale_int8_head` fails on the
  old key and passes on the new one.


## 2026-11-26 -- batch-16 penalty re-measured after the head-cache fix: +0.083 nats, not +0.25
`docs/MEASURED.md:4903` (the +0.25 figure) was measured with the stale int8 HEAD scale, so the number
was inflated. Post-fix, both arms on the same lever stack, 8.39M tokens, exported and scored on 128
batches: `--batch 8` 2.6194 +-0.0131 | `--batch 16` 2.7023 +-0.0131 => **+0.0829** nats. Artifacts
`_tmp/b8fix.npz` (sha 20eb313ac11dafe7) and `_tmp/b16fix.npz` (sha 81de6f152ff815f4) are in
`logs/scores.jsonl`. The rule `--batch 4` per rank on Kaggle still stands; only the size changed.
Next: mine `logs/diag_gym_tel.json` (129 channels, 18 runs) and `logs/diag_gym_all.json` (36 runs) with
`bench/tel_mine.py` -- linear vs rules vs kernel ridge, clusters, PC, itemsets, each with a control.
- `bench/tel_mine.py` (five finders + linear baseline, controls): leave-one-RUN-out RuleFit 0.0091 vs
  linear 0.0442 looks like a win; leave-one-ARM-out REVERSES it (0.0651 vs 0.0548 at 36 runs) => the
  advantage was arm identification. Control proves RuleFit sees injected nonlinearity (0.1153 vs
  14.41). umap/hdbscan, causal PC and apriori are VOID (fail their own control); stumpy ranks arms only.
  Consequence: no finder layer in `bench/advisor.py`. Section in docs/MEASURED.md.
- Incremental LOO ridge on the 36-run db: no channel beats the loss curve. `t_top10 -0.0376` only
  because the baseline was the first 3 loss rows; against the full curve it is +0.0018 (worse), against
  a 6-number curve summary -0.0034 (inside the 0.008 floor). And the 6-number summary predicts better
  than the 28-point curve (0.0106 vs 0.0244). Telemetry verdict final: aggregate features only.

2026-11-26 -- inverse problem was unposed: arm databases store outcomes, not knobs. `bench/knob_table.py` builds `logs/arms.jsonl` (163 rows, 71 recorded + 92 inferred). Self-test: quadratic surface recovers a known knob optimum (a 0.5394/s 0.0501, MAE 0.0020) where lightgbm as optimiser reads 0.0206 and lands 0.018 below truth -> trees rank, surfaces locate. Plan Part IX has the assignment per package.

2026-11-26 -- S2 inverse problem measured: `bench/knob_fit.py` on `logs/arms.jsonl` (92 rows with a val, 31 settings). Ridge beats the mean under leave-one-run-out (0.2123 vs 0.2970) but only 0.2715 vs 0.2932 leave-one-arm-out, and LOSES on the boundary knob (0.6010 vs 0.5853) => no extrapolation. Resolved knobs: aug_p3 +0.1404, grad_c +0.1027, seed -0.0567. Five knobs never varied = untested not null. Gate 0.008 needs 11 rows per knob value at seed noise 0.0092; the matrix holds 2. Positive control passes (t 132.65), so the FAIL is valid. Next: designed sweep, one knob at a time.
- bench/knob_sweep.py + bench/knob_law.py (m17009 LHS): 16-point Latin hypercube on (grad_c, bnd_a) under rule=adam at 500 steps micro = DEAD KNOB for c (RuleAdamW ignores c unless rule is grad/aug) -> 32 arms measured bnd_a only. Guard check_live() refuses that combination now. Result on the live knob: linear in the boundary amplitude, loss ~ 5.5609 - 0.1290*a, quad leave-one-point-out MAE 0.0063 (baseline 0.0310), within-point seed gap 0.0084 vs 0.12 across the box. CORRECTION: the a-ordering does NOT move with step count inside a run (train-curve slope in a is negative at every checkpoint 51..500, -0.238 -> -0.168, best point a>=0.90 throughout). The 200-step diag_sweep interior optimum (a=1.0 6.1905 worst) is a different protocol (acts=True), so a matched 200-step table is queued before any horizon claim. knob_fit on 195 rows: leave-out `a!=0.5` holdout 0.5853 -> 0.0976 (6x better extrapolation), best ridge holdout 0.0995, still FAIL vs the 0.008 gate.

- Boundary surface is a PLANE, both knobs first order: `loss = 5.5211 - 0.0732*a + 0.2199*s`,
  resid sd 0.0096 = the seed gap 0.0084, t(a) -7.17 / t(s) +6.93, each knob worth ~0.062 nats over
  its measured range. Smaller `s` is better and `s = 0.05` is only a hardcoded constant in the lever
  stack, never tuned. a-slope does NOT reproduce between two same-protocol tables (-0.1290 vs
  -0.0732) so quote 0.5 -> 1.0 as 0.035-0.065 nats. Bump holds a constant |g| MASS (|g| inside ==
  outside), it moves scale onto near-threshold coords; not a learning-rate change. Next: confirm
  (a 1.0, s 0.02) against (a 1.0, s 0.05) at 700 steps.
- Pooled 64-arm plane (both 500-step tables): `5.5343 - 0.1013*a + 0.2339*s`, resid sd 0.0116,
  t -17.8 / +12.4. Same two knobs inside the 156-row matrix across rules read t -0.18 / +0.05: a knob
  is only identified in a table where it is the only thing varying. Quote the pooled plane.
- CORRECTION: the plane's corner is falsified. 700-step a-curve 0.25 5.3443 / 0.5 5.3048 /
  0.75 5.2821 / 0.9 5.2591 / **1.0 5.4633 (+0.204 cliff)**. Interior optimum ~0.9; never run a=1.0
  as "the corner". knob_law on it FAILs (LOO 0.1479) with its control passing, which is the right
  kind of failure. Queued chain arms rewritten from a=1.0 to a=0.9 before they ran.
- MECHANISM for the a=1.0 cliff: `ternary_boundary` divides k by mean(k), and mean(k) = 1+a(2p-1)
  with p the bump fraction, so the peak multiplier is (1+a)/(1+a(2p-1)) -> 1/p at a=1. Measured on
  921,600 coords: 2.82x at a=0.5, 12.1 at a=0.9, 31.7 at a=1.0 (s=0.05), 71.3 at (a=1, s=0.02).
  The lever is a localised lr multiplier, so (a,s) must interact; additive plane holds only low a.
- The boundary lever is NOT one scalar: on the same 16 points `a+s` resid 0.0096, `log G` 0.0131,
  `a+s+a*s` 0.0077 (below the 0.0084 seed gap), with t(s) +0.19 (null) and t(a*s) +2.54. So
  `dval/ds = 0.016+0.294*a`; the additive plane's s term was the interaction. bench/gain_curve.py
  maps (a,s,p,G,val); tests/test_gain_curve.py 3 tests.

bench/tool_controls.py:489s of a 900s budget: ridge/gam power 1.00 linear but 0.00 interaction, ridge2 0.88/0.88, kridge 0.00 linear yet 0.62 interaction => power is shape-specific, so a ridge null rules out additive effects only; rulefit 8.47 s/fit = 5,580 s at the minimum 19-perm resolution => excluded on price.
bench/tel_pairs.py:36 runs / 12 arms / 8 pre-declared aggregates: leave-one-ARM-out additive 0.0806 best vs +28 pairs 0.0914 best => the interaction channel was NOT hiding a telemetry signal; ceiling is n, not model class.
trainer/qat.py::ternary_boundary: the forward value is EXACTLY ternary_ste's (boundary only rescales the backward), so a != 0 changes the search direction and never the deployed artifact; k is row-normalised by its own mean, so it is not an lr change in disguise.
a=0.95 DIVERGES on TinyStories small: adam_bnd0.95s0.05 steps-to-target [2239, 2505] mean 2372 | paired vs adam mean +7.9958 (sd 0.12). Same setting is -0.1219 on wt2 small and -0.0942 micro/wt2, so the (a 0.95, s 0.05) ship candidate is CORPUS-DEPENDENT and unsafe; a=0.5 gives -0.0861 se 0.0071 here. The boundary is a bounded-gain DIRECTION change whose optimum sits at fixed amplification G, and G depends on p = bump mass, which the corpus moves.
- exact_simplify (bench/exact_simplify.py, 921,600 real coords): E1/E3 EXACT, E2 FREE (bias corrections fold into one scalar), E4/E5/E6 PRICED -- dropping (g/b)^2 under the sqrt moves >1% of the update for 47% of coords. E3 applied in trainer/qat.py.
- trainer/gctrl.py: hold G = (1+a)/(1+a(2p-1)) fixed by solving a from the live bump mass; caps G<=18 and a<=0.98. The boundary forward is unchanged so a controller is always safe for a shipped artifact. --g-ctrl wired into bench/rule_screen.py.
- bench/hump.py: at a=1.0 (G=23.3) the code flip rate FALLS 100x (0.049 -> 0.0004) and the near-threshold mass falls 4x -> the cliff is a collapse (pole at |w|/gamma->0 saturates the run), not excess churn. Interior optimum G 11-16 is outside this table's coverage.
- bench/ns_poly.py: Muon's per-singular-value map is f(s)=a*s+b*s^3+c*s^5, so the coefficient triple is a function of the STEP COUNT. Stock 5-step band 0.3182 (steps 4 and 5 identical => the 5th iteration is dead); refit 4 steps 0.1206 at 80% cost, refit 5 steps 0.0290 (61% of directions within 1% of 1 vs 2% stock). Cubic-only refit (2 matmuls/iter) needs a sign-flipped a => closed. Next: bench.muon2 equal-wall-clock table (queued behind gctrl).
- bench/muon_cost.py: NS5 MACs = 150.3 G at reference = 20.6% of a step's 728.4 G (matches the +23% step time) => the overhead is arithmetic, fusion cannot help. Sketched polar (k=32/64/128, lift Q^T u P) cosine 0.000 vs exact polar => cheap polar CLOSED.
- bench/p_drift.py: threshold mass p(s=0.05) grows LINEARLY in steps, p = 0.05946 + 3.863e-7*t over 0-85k (rms 0.0032; log and power laws fit worse). G at a=0.5 falls only 7% over 90k, at a=0.9315 falls 31% => a=0.95 leaves its band by itself; only a=0.5 is safe.
- 2026-11-27 00:05: session handed off. Read docs/HANDOFF.md first: the GPU chain (_tmp/a_ref.sh -> rep4 -> gctrl -> muon2) is RUNNING; a_ref's first arm already diverged at a=0.95 (val 10.0641), confirmation arms still running. Do not launch a second GPU job.
- 00:14 a_ref (reference rung, --train data/shards_full) is INVALID: rule_screen's --val defaults to data/shards_wt2_valid (bench/rule_screen.py:246), so TinyStories-trained arms were scored on wt2 text with a different tokenizer -> flat 10.06-10.07 for every arm. Killed PIDs 16364/21328 mid-arm3; _tmp/a_ref_done written so the rep4 watcher (`bash _tmp/rep4.sh`, PID alive since 22:58) fires. The HANDOFF claim "a=0.95 diverges at reference on TinyStories" is therefore UNSETTLED, not confirmed; the real small-rung evidence stays logs/a_ts_small.json (a=0.95 -> 10.2975/10.1322 vs a=0.5 2.1226/2.1434, same run, valid set consistent). Correct rerun must pass --val data/shards_valid, ~23 min/arm.
- 00:15 _tmp/chain4.sh no longer exists, so the gctrl and muon2 stages have NO watcher: after rep4_done I must launch `bash _tmp/gctrl.sh` then `bash _tmp/muon2.sh` by hand.
- 00:23 rep4 NULL: rank-2 table delta 1.4837 nats vs 1.4845 shipped / gate 1.4835 -> -0.0008, does not pay its 0.019 MiB. Patch reproducible on reload (1.4966 in-sample -> 1.4837). Written to docs/MEASURED.md.
- 00:24 GPU chain relaunched by hand because _tmp/chain4.sh is gone: gctrl (now running) -> muon2 watcher (waits gctrl_done) -> _tmp/a_ref2.sh (waits muon2_done; correct --val data/shards_valid, adam+0.5+0.95 at reference on TinyStories, ~23 min/arm, logs/a_ref2.json). ~2.5 h total, no idle.
- 00:24 trainer/gctrl.py::bump_mass now returns E[g] (gaussian mean) so the controller targets the amplification it claims; test renamed to test_bump_mass_is_the_gaussian_mean_the_normaliser_uses. The gctrl constant arm a=0.9315 sits at G~12.8 under the corrected p, so the pair is now fairly matched.
- 00:37 gctrl WIN: holding G=13 beats fixed a=0.9315 by 0.0196 +- 0.0053 (3 seeds paired, t 3.7) -> logs/gctrl.json, MEASURED 00:37, MATH 1.20. muon2 auto-started 00:38 (adam seed0 2387 steps/242 s). a_ref2 then gctrl2 are queued as watchers.
- 00:41 live_mass read the first 8 tensors only (-11% on p) -> now strides rows over all tensors (bias +0.0002); gctrl2 re-runs the same arm set after a_ref2 to confirm the 0.0196.
- 00:39 DESTRUCTION avoided: a script that renumbered MATH rows by list index deleted five rows; repaired from refs/agent-checkpoint/last + edit. Never reorder table rows with index math.
- 00:55 Muon frontier (CPU, no GPU): degree-7 family is dead (same band, +33% matmuls); refit quintic 5 steps 0.0295 vs stock 0.3182 at equal cost; 6/7 steps 0.00625/0.00043 but only warm-started (cold refit diverges). -> MEASURED 00:55, MATH 1.21, tests/test_ns_poly.py
- 00:50 lever width 200 vs 700 steps: -0.1158 vs -0.1037 (a=0.25 -> 0.9, read against a=0.25 because no a=0 control exists) => lever survives 3.5x steps. Queued _tmp/stackchk.sh (rule_grad + gctrl13 + bnd0.9315, one paired run) after shipchk.
- 01:18 lever is a SPEED lever: in-run gap = c*s^-alpha (adam 2.2514*s^-0.393, grad 0.7282*s^-0.273), held-out gap agrees (pred 0.099 vs meas 0.083). bench/gain_curve.py::lever_decay + test; MATH 1.22, MEASURED 01:18. Next: muon2 verdict ~01:42, then a_ref2.
- 01:24 lever horizon: gap = p + q ln s, adam -0.3454+0.0295 ln s (zero at 1.2e5 steps), grad -0.2070+0.0147 (1.3e6). Predicts no benefit on 100k-step adam runs -> falsifiable test. lever_horizon() + test (10 passed), MATH 1.22 updated.
- 01:35 NS is launch-bound: 0.45 TFLOP/s (24% of peak), 36% of flops on the tied embedding. Added Muon2(exclude=), Muon2(batch_ns=), bench/ns_batch.py (18->5 launches, 4.5e-7 diff), tests 3 passed. Arms queued: muon3.sh waits gsweep_done -> refit4_noemb, refit4_batch, refit4_batch_noemb.
- 01:40 MATH 1.24: no smooth bit-depth price (4/3/2 bits = +0.0127/+0.0759/+2.9009 -> 6.0x then 38x per bit vs 4x for error variance). Closes the "pricing law with no HVP" question as a negative: price is a point measurement. PLAN X.2b added (horizon, controller, Muon launch physics). job lever-horizon registered (120k steps, remote).
- 01:44 muon2 verdict: ALL Muon arms lose at equal wall clock on micro/wt2 (best refit4 +0.1285, se 0.0009, 1886 steps vs adam 2392). Equal-steps gain -0.1877 (v1) => the NS overhead is exactly what it costs. Written to MEASURED. Next: muon3 batched/exclusion arms decide if it flips.
- 01:50 PRE-REGISTERED (before stackchk runs): single-lever deltas at micro/wt2 700 steps are bnd0.9315 -0.1513, gctrl13 -0.1710, rule_grad -0.0851. Additive prediction for the three-lever stack = -0.4074; if the measured stack is inside -0.30..-0.41 the levers are sub-additive but compose, > -0.30 means interaction eats the stack, and the pairwise (gctrl+grad) prediction alone is -0.2561.
- 01:58 tests/test_skeleton.py also tracks docs headings: every docs/*.md edit makes it fail -> re-run `python -m tools.skeleton` after ANY doc edit (full suite: 558 passed, 6 skipped after regen).
- 02:00 refined pre-registration from EXISTING data (logs/knob_sweep_a_curve.json vs logs/knob_sweep_s_confirm.json, both micro/wt2 700 steps s=0.05): at a=0.9 the rule's benefit is -0.0557 (5.2034 grad vs 5.2591 adam) against -0.0851 with no boundary, so rule and boundary are SUBSTITUTES, factor 0.66. Predicted three-lever stack = -0.1710 + 0.66*(-0.0851) = -0.227, i.e. -0.20..-0.26. Additive -0.41 is the wrong model. Second corroboration: the recorded plane logs/knob_sweep_gradc700.json has t(c*a) = -0.99, i.e. no interaction between c and a.
- 02:11 PRE-REGISTERED for a_ref2 (still running): TinyStories reference rung adam control landed val 2.3227 (1451 s/arm, 2930 steps). Prediction from logs/a_ts_small.json (a=0.95 -> 10.29 vs a=0.5 -> 2.12 at small rung) plus p_crit(0.95)=0.0226 as a LOWER bound (p above it keeps G inside the band): a=0.5 stays within ~0.05 of 2.3227, and a=0.95 diverges only if TinyStories bump mass p < 0.0226, i.e. the weight density at the threshold is far lower than wt2 (p 0.059-0.10, which measures G 10.9-11.9 and is safe). If a=0.95 survives at reference, TinyStories p at 2930 steps is above 0.0226 and the small-rung collapse was a horizon effect, not a corpus effect.
- 02:06 MATH 1.25: controller ceiling G_max(p) = (1+a_max)/(1-a_max+2 a_max p); G=13 unreachable above p=0.0675 (20.7k steps on the p series), G=11 above 0.0816 (57k), G_max(0.1012)=9.07 at 90k. Degrades silently, no divergence. The lever has a horizon in p, not only in steps.
- 02:15 PRE-REGISTERED for _tmp/gsweep.sh: at 700 steps p is ~0.059 so the ceiling is G_max(0.98)=14.6 and the G=16 arm CANNOT reach 16 (it sits at 14.6). The lnG law (MATH 1.17: 5.3711-0.06649 lnG+0.00897 lnG^2) predicts val 5.2656 at G=10 against 5.2574 at G=14.6, i.e. a difference of only -0.008, inside the flat basin. So gsweep must come back a NULL; if it does not, the law is wrong and that is the interesting news.
- 02:18 pre-registration REVISED (the authority is docs/PAPER.md 3.5/3.6, same-invocation four-arm runs): the (grad x boundary) pair keeps 93% of the sum of parts at micro and 78% at the reference rung. My 0.66 factor came from comparing two protocols (2-seed 700-step s-sweep vs 3-seed) and is the weakest of the three. So stackchk (micro, 3 seeds) should land near -0.1710 + 0.93*(-0.0851) = -0.250, range -0.23..-0.27; below -0.30 means gctrl composes better than the fixed boundary did, above -0.22 means it interacts more.
- 02:20 hazard: the _tmp/*.sh watcher scripts do NOT take trainer/gpulock, so `python -m tools.jobs doctor` reports "gpu lock free" while a chained arm trains. Do not start any jobs.py run during a chain; check `nvidia-smi` first instead.
- 02:40 a_ref2 arm 2 (TinyStories, reference rung, 2930 steps, correct --val now): adam 2.3227, bnd0.5 2.2551 (-0.0676 for 1373 s vs 1451 s). a=0.5 converges fine on TinyStories (prediction was -0.05, measured -0.068). a=0.95 arm still running, expected ~03:03; that arm decides whether the small-rung collapse (10.29 vs 2.12) reproduces at the reference rung.
- 03:02 a_ref2 VERDICT: TinyStories reference rung, correct --val: adam 2.3227, a=0.5 2.2551 (-0.0676), a=0.95 2.3169 (-0.0058, NO divergence). So the small-rung collapse is a RUNG effect, not a corpus effect -> MATH 1.26, PLAN X.1 row corrected, MEASURED written. Earlier "a=0.95 DIVERGES on TinyStories" claim is now scoped to the small rung.
- 03:21 muon3 VERDICT: batch + noemb fixes Muon. refit4_batch_noemb 2293 steps (adam 2392), val 4.8583 vs adam 4.8628 = tie (-0.0045). NS implied rate 1.72 TFLOP/s (91% of peak) vs 0.45 per-matrix -> launch-bound confirmed and cured. Next candidate: refit5_batch_noemb (extra 2 GFLOP buys a tighter polar factor).
- 03:25 TWO CACHE BUGS found while reading gsweep16: (a) KEY_FIELDS lacked `g_target`, so gctrl10 and gctrl16 hashed identically and gsweep16 "reused 9 of 9" -- the G-sweep was NEVER measured (same numbers to 4 decimals as gsweep10 gave it away); (b) no code hash, so the live_mass fix was invisible (gctrl2 reused stale rows). Fixed: `g_target` in KEY_FIELDS + passed from rule_screen._arm_rows, `code_stamp()` over trainer/{gctrl,qat,loop,model}.py inside signature(). Tests 5 passed. Chain rebuilt all --fresh: stackchk2 -> gctrl3 -> gsweep10b -> gsweep16b -> horizon60k.
- 03:57 stackchk2 (valid now, --fresh, grad rule): grad 5.3174 (-0.0982), grad+bnd0.9315 5.2146 (-0.2010), grad+gctrl13 5.2039 (-0.2117) vs adam 5.4156. Pre-registered -0.25 (93% keep) came in at -0.212 (79% keep) -> substitution is STRONGER at high amplitude; matches the 78% at the reference rung with a=0.05, so that drop was saturation not capacity. MATH 1.27 + MEASURED written. Wall-clock caveat: rule costs 2.2x/step so to adam's target this stack is 1.19x SLOWER eager.
- 04:00 near-miss: `python -m bench.muon2 --dry` OVERWROTE logs/muon2.json with a 48-step arm. Rebuilt the JSON summary from _tmp/muon2.log (vals+steps survive, per-seed curves lost) and made --dry default to logs/muon_dry.json. Also added arm muon_refit5_batch_noemb and queued _tmp/muon4.sh (after horizon_done).
- 04:22 gctrl3 (fresh, code-stamped key): adam 5.4114, bnd0.9315 -0.1471, gctrl13 -0.1708. The live_mass fix is NEUTRAL (<0.005) -> earlier numbers were right in magnitude but unverified; now verified. Controller beats the tuned constant by +0.024 (2.5 se). MEASURED written. Queue: stacksmall (small rung, 3000 steps, adam+grad x bnd/gctrl, 1 seed) after muon4.
- 04:48 CONTENTION found: a stale horizon.sh (PID 197758, started 03:23 from the FIRST version of the script, whose only wait was _tmp/gsweep_done which already existed) had been running the 60k job since 03:23 -- so everything between 03:23 and 04:48 (stackchk2, gctrl3, gsweep10b) ran with two trainers on the 4 GB card. Step COUNTS and vals stay valid (determinism), wall-clock timings are polluted (adam 333 s/arm vs 169 s). Killed it and the 60k python; the properly-queued horizon (PID 197877, waits score_w30_done) will start clean. Lesson: after editing a watcher script, check `ps -ef | grep _tmp/` for a duplicate -- editing a file does not change a running bash's already-read wait line.
- 05:23 gsweep (fresh): G=10 -0.1527, G=13 -0.1708, G=16 -0.1803, fixed 0.9315 -0.1471 -> monotone, G=16 best; the lnG "flat basin" reading is FALSIFIED above G=12 (law fitted only on G 9.2-12.0). MATH 1.28 + MEASURED. stacksmall switched to --g-ctrl 16. w30 (2nd scale pass) = 1.4841 vs w15 1.4845 -> refit converges in one pass; SHIP.md updated.
- 06:01 horizon60k PRE-REGISTRATION CORRECTION (before the result lands): at 60k the two candidate decay forms are nearly degenerate -- ln `-0.3454+0.0295 ln s` gives -0.0205, the power law `-2.2514 s^-0.393` gives -0.0299 -- so the endpoint alone confirms "the lever decayed 3-5x" and separates neither form. What DOES separate them is the local slope d(gap)/d(ln s) at the tail: ln form keeps 0.0295, power form has fallen to 0.885 s^-0.393 = 0.0117 at 60k. rule_screen records the whole 25-step-mean curve, so the analysis is free: fit gap(t) in both forms over the run, report MAE and the tail slope.
- 08:24 horizon60k VERDICT: adam 2.0868 -> bnd0.9315 1.9880 (-0.0988 nats, 28,254 steps to adam's 42,324 = -33%). MATH 1.22 FALSIFIED; refit on the run's own curve: gap=-0.2331+0.0119 ln s (zero 3.1e8), power exponent 0.089 not 0.393. The lever is permanent. bench/horizon_fit.py built for this (11 tests in test_gain_curve.py).
- 10:05 stacksmall FAILED (`--rules adam,grad` is not a comma list) -> never ran; rewritten as two sequential invocations (_tmp/stacksmall2.sh, adam 2 seeds + grad 1 seed). Started 10:06, KILLED at user's request 10:07 (no new GPU jobs). muon4 landed: refit5_batch_noemb 4.8468 vs adam 4.8471 (-0.0004) at 2289 steps -- the 5th iteration buys nothing over refit4_batch_noemb.
- 10:40 tools/sched.py NEW (12 tests, docs/PLAN.md Part Y): durable queue replacing _tmp watchers. `serve` (foreground) / `start` (detached) / `halt` / `kill` / `reconcile` / `status --json` / `plan` / `add` / `set --park|--prio|--cost` / `tail` / `mode auto|manual` / `offline on|off`. State: `_sched/queue.json` atomic+fsync, heartbeat `_sched/heartbeat.json`, halt flag `_sched/halt`, offline flag `_sched/offline`. Registry jobs delegate to `tools.jobs run NAME --yes`, so VERDICT + RUNLOG keep working. GPU lane 1 + gpulock held per child; CPU lane `--cpu-workers`. Not started (user said no new GPU work).

## 2026-11-28 11:0x -- defence against a tired agent
- threat is not hostility, it is a weak agent inheriting 240k tokens of context. Answer: fewer places to be wrong.
- `tools/check.py` (new, 8 gates -> one VERDICT line, 5 min; `--quick` 10 s): files, artifacts, skeleton, queue, paused, runlog, lint, tests. Each gate cites the failure that created it.
- `tools/sched.py`: `pause`/`resume` verbs, real `_sched/paused` gate in serve, auto-pause after MAX_FAILURES=2 consecutive failures, `add` refuses a registry job whose gate has no number. tests/test_sched.py 16 passed.
- tests gotcha: PAUSED is a module constant built from STATE_DIR at import, so a tmp-dir fixture MUST patch PAUSED too or the test writes the real `_sched/paused` (bit me once).
- `docs/START_HERE.md` one screen. `python -m tools.check` PASS 8/8 at 11:12.
- lesson: skeleton goes stale on ANY source edit (line numbers), not only doc edits. Regenerate after sched.py/check.py changes.

## 2026-11-28 11:25 -- wrong-but-silent eliminated
- `bench/data_guard.py` (new): corpus from each shard set's manifest `source`; guard(train, val) raises SystemExit with a STOP line on mismatch, env `FLOAT_OPS_ALLOW_CROSS=1` or `--allow-cross-corpus` for a deliberate transfer. Wired into `bench/rule_screen.py` (after parse_args), `tools/jobs.py` (every stage, before spawn) and `tools/sched.py` (`_start_ready`, parks the entry). This is the 46-min `--val data/shards_wt2_valid` bug, closed at the root.
- `tools/check.py` gained the `silent` gate: `parse_known_args`, `except: pass`/`continue`, `|| true`, `set +e`, and shell scripts that run python without `set -e` or `||`. Skips itself and `_tmp/`.
- `tools.check` default is now FAST (7 gates, ~10 s); `--full` adds skeleton freshness + the suite, and that is the round-end check. Skeleton regen is once per round, not per edit.
- tests/test_check_gates.py 7 passed; tests/test_sched.py 16 passed.
- 11:40 AiO submit in `tools/sched.py add`: preflight = corpus guard -> import target module (SyntaxError/typo) -> every `--flag` must exist in that module's source -> price from measured step time (micro 16 ms, small 371, reference 495, ±30%) or refuse without --cost. `--force` bypasses loudly; `serve` re-checks before spawn. `--cpu-workers auto` sizes CPU lanes from free RAM (1.6 GiB each, max 3). tests/test_sched.py 24 passed, tests/test_check_gates.py 7 passed.

2026-11-28 12:45 -- Muon on the SMALL rung is not a tie: equal steps 4.8231 vs AdamW 5.3246 = -0.5016 nats
  (se 0.0190, 26x the gate). Muon's step is 2.2x slower there, so the equal-WALL-CLOCK pair (queued: 1332
  AdamW steps vs 592 Muon steps, both ~240 s/seed) is the open question, not the quality. docs/MEASURED.md
  2026-11-28 12:45, PLAN X.6 row 1 rewritten.
2026-11-28 12:52 -- TWO SUPERVISORS ran two GPU jobs at once: both launched queue id 3, each wrote its own
  pid, so the file held the pid of the process that was NOT training; `sched kill` stopped that one and the
  real job (pid 13708) survived as an orphan until killed by hand. Fix at the root: `cmd_serve` refuses to
  start when the heartbeat pid is alive (`_other_supervisor`, rc 3, test in tests/test_sched.py). 468 lines
  in logs/sched/supervisor.log, two "cpu workers auto" banners: that is how to spot it next time.
2026-11-28 12:50 -- a colon in a queue name (`cmd:python`) turned the job log into an NTFS alternate data
  stream on a 0-byte file called `logs/sched/cmd`: the run was blind from the first second. `log_name()`
  sanitises, and `_raw_name()` names a raw command after its `-m` module so `cmd:python` cannot recur.
2026-11-28 13:05 -- Muon x boundary x controller is now runnable: `bench/rule_screen.py --opt muon` builds
  Muon instead of RuleAdamW, labels every arm `muon_`, and `control_cache.KEY_FIELDS` gained `opt` (a Muon
  row must never satisfy an Adam signature). CPU dry at micro/20 steps printed muon_grad 8.7387 vs
  muon_grad_bnd0.9s0.05 8.5444.
2026-11-28 13:10 -- `bench/fn_price.py` prices the reciprocal square root inside LayerNorm/RMSNorm: on the
  shipped artifact the bit-hack seed + 1 Newton step costs +0.0001 nats (4 batches, CPU, hack2 +0.0000), so
  an rsqrt replacement is free in nats; it is NOT faster on CPU (0.95x) because the step is matmul-bound.
  Bug found while writing it: seeding the bit hack from `rsqrt(x)`'s bits instead of x's gave 87x relative
  error, and a second Newton step made it worse -- the seed must read the bits of x.
tools/mem.py -- RAM guard added after two arms took commit to 30 GB of 16 GB: float64 logit cache (8192 floats/pos) and a 3.4 GB dense fit; sched now refuses to stack a launch below 800 MiB free -- next: keep one CPU-heavy arm at a time
