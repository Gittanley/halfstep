# Build-time calibration

My estimates for build work were 5-10x too high. This file exists so the next one is not a guess.

Measure it, do not remember it: `python -m tools.buildtime` prints every commit with the minutes since
the previous one, and the median x 1.5 for a comparable build. Commit spacing includes any GPU run that
happened between commits, so read the commits that were build-only.

Measured, 2026-11-23 (95 commits, median 11.1 min):

| commit | what was built | minutes |
|---|---|---:|
| `f425e6a` | T9.2 chunked int8 head: new autograd Function, 2 kernels wired, model flag, CLI flag, CUDA test, docs | 7.3 |
| `31058bd` | T9.5 attention price: new `.cu` bench, new `.py` bench with SDPA and pass timers, docs | 4.6 |
| `a0b45e8` | `--qat-emb4`: new STE + embedding QAT path, test, plan tier | 6.0 |
| `2a79ab3` | Adam8 sqrt-domain fix, sparse-gradient test, fidelity table | 9.7 |
| `3eff499` | ternary packing price: new bench over 32 tensors, BITCOS pack/unpack, export flag, 2 tests | 51.0 (includes two measurement runs) |
| `a7ce545` | Adam8 from scratch (encoders, decode, state, tests) + export idempotence fix + `docs/REPORT.md` | 19.6 |
| `91f00d2` | F2b 3-pass arm (46 min of GPU) + plan + docs | 64.5 |

Rules that follow:

1. A kernel wrapper, bench, or flag with a test costs **5-20 min**, not hours. Quote the median.
2. GPU time is the only large cost. Quote it separately and in minutes, never folded into "build".
3. A 2-3 h estimate for a CUDA kernel is 5-10x high: the fused attention forward (72 registers, 44 KB
   smem, bit-exact against SDPA) fit in one session, and a CE epilogue is simpler than that.
4. Re-estimate with `python -m tools.buildtime --tag <prefix>` before quoting anything over 30 min.
