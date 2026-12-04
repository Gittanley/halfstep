# onepass -- a compression benchmark for compressors people actually run

Not a record hunt for 40-hour mixture models. The bar is a general-purpose compressor that is fast,
small on disk, small in RAM, and good on data it was not tuned for.

## Why a new one

The Large Text Compression Benchmark is one file: 100 MB of Wikipedia prose. A model trained on English
can be excellent there and useless on a database, an executable or a scan, and nothing on that board
notices. The general-purpose set has been measured here and the spread is not a detail:

| file | genre | bytes | gzip -9 | bzip2 -9 | zstd -19 | 7z PPMd |
|---|---|---|---|---|---|---|
| dickens | English prose | 10,192,446 | 3.0233 | 2.1973 | 2.2369 | 1.7893 |
| reymont | Polish prose | 6,627,202 | 2.1980 | 1.5044 | 1.6278 | 1.2315 |
| webster | dictionary | 41,458,703 | 2.3274 | 1.6681 | 1.6749 | 1.2917 |
| samba | C source | 21,606,400 | 2.0025 | 1.6846 | 1.4420 | 1.4047 |
| osdb | database | 10,085,684 | 2.9478 | 2.2232 | 2.4591 | 1.8834 |
| nci | chemical text | 33,553,445 | 0.7123 | 0.4322 | 0.3970 | 0.4385 |
| xml | XML | 5,345,280 | 0.9912 | 0.6603 | 0.6783 | 0.5682 |
| ooffice | OO.org binary | 6,152,192 | 4.0187 | 3.7223 | 3.3749 | 3.2722 |
| mozilla | executable/tar | 51,220,480 | 2.9666 | 2.7980 | 2.3540 | 2.4746 |
| mr | medical image | 9,970,564 | 2.9478 | 1.9588 | 2.4927 | 1.8607 |
| x-ray | medical scan | 8,474,240 | 5.6998 | 3.8244 | 4.8427 | 3.6354 |
| sao | star catalog | 7,251,944 | 5.8765 | 5.4502 | 5.5164 | 5.2773 |
| **aggregate** | | **211,938,580** | **2.5529** | **2.0575** | **1.9966** | **1.8003** |

Bits per byte, whole files, this rig, one process at a time (`_tmp/corpus/probe_silesia.py`;
Silesia is the 12-file set above, canonical sizes verified byte for byte).

## Rules

1. **Corpus.** The `general` class is 100 MB sampled from those 12 files: 47.19% of each, taken as 64
   evenly spaced chunks, so no file's prefix and no single genre decides the score. The `text` class is
   the 100 MB enwik8 file, kept only because every other board quotes it. Both are pinned by sha256 in
   `corpus.md`; they are fetched, never vendored.
2. **Any number of threads**, declared. Wall clock is the gate, and every entry reports child
   CPU-seconds, so a row that hides eight cores inside one second of wall time is visible. This is not
   hypothetical: at 100 MB on this rig `lz4 -9` uses 7.96 cores, `zstd -3` 3.06 and `zstd -19` 2.83,
   while `gzip -9` uses 1.02 and `bzip2 -9` 1.00.
3. **Time gate: one hour each way on a 100 MB class**, encode and decode measured separately. Fast,
   small, or don't enter: 100 MB per hour is 27,778 B/s. There is no ratio-only class.
4. **Disk cost is archive + artifact + binary.** Whatever the decoder needs to exist counts, in both
   directions. Embedding the corpus in the executable buys nothing.
5. **Decoder memory: 32 MiB peak working set** measured from the OS, not self-reported. The encoder may
   use more, and must report it.
6. **Output must be byte-identical** to the input and the decode must not read anything but the archive
   and the artifact.
7. **Exactly one pass over the corpus at training time**, on the class being compressed. Pretraining on
   other data must be declared with its size, and the artifact it produces counts in rule 4. Unlimited
   pretraining is unlimited memorisation, and this board is about what one look buys.
8. **The submitted binary is what runs.** Submissions are PRs carrying the binary URL, its sha256, and
   the exact command line.
9. **Energy is a disclosure, not a gate.** CPU is exact (child CPU-seconds); joules are refused as a
   class. Measured on the reference rig, not assumed: RAPL needs a kernel driver and an admin token, and
   with both LibreHardwareMonitor reports 2.86 W idle and 6.07 W under a verified 10.8-core saturation of
   an 85 W TDP part, with temperature flat at 43 C -- off by 10-14x, so it is not a number anyone can
   score. GPU energy, when a GPU is involved, is `nvidia-smi power.draw` at 1 Hz and is reported as a
   lower bound.

### `E_est`: an estimated energy column, disclosed and never scored

A joules column is worth publishing even though RAPL is unusable here, as long as the estimate says so.
`E_est` is this, and only this:

```
P(u)  = 40 + 45 * u/12   W      u = cores_used = cpu_s / wall_s        (P_idle 40 W, TDP 85 W)
E_est = P(u) * wall_seconds      J
```

Error bar **+-30-50%**: it assumes package power scales with thread occupancy, which is roughly true for
scalar code and optimistic for AVX-class loads. An entrant reports their own `E_est` with the same formula
and their own `P_idle`/TDP, stated. Disclosure, like rule 9 -- never a gate, never a rank.

Reference rows, measured on this rig (100,000,000 B; `_tmp/ltcb_probe2.json` + `_tmp/ltcb_cores.json`;
`ours` is the decodable native path at 682.6 B/s):

| tool | bits/byte | wall | cores_used | P_est | E_est | whole 100 MB |
|---|---|---|---|---|---|---|
| zstd -3 | 2.8356 | 0.47 s | 3.06 | 51.5 W | 2.4e-7 J/B | 24 J |
| lz4 -9 | 3.3821 | 0.96 s | 7.96 | 69.9 W | 6.7e-7 J/B | 67 J |
| gzip -9 | 2.9156 | 7.15 s | 1.02 | 43.8 W | 3.1e-6 J/B | 314 J |
| bzip2 -9 | 2.3207 | 9.56 s | 1.00 | 43.8 W | 4.2e-6 J/B | 418 J |
| 7z PPMd o16 | 1.8316 | 28.2 s | 1.00 | 43.8 W | 1.2e-5 J/B | 1,233 J |
| zstd -19 | 2.1555 | 31.9 s | 2.83 | 50.6 W | 1.6e-5 J/B | 1,613 J |
| brotli -q 11 -w 24 | 2.0594 | 280.6 s | 1.00 | 43.8 W | 1.2e-4 J/B | 12,276 J |
| **ours** (decodable) | 1.5334 | 40.7 h | 1.00 | 43.8 W | **0.064 J/B** | **6.41 MJ = 1.78 kWh** |

The gap is ~2.7e5 x zstd -3 per byte, the same order as the 3.1e5 x time gap: with one core as the
limit, energy tracks time. Per operation our decoder spends 0.064 J / 12.6 M MAC = **5.1 nJ/MAC**, and the
independent AVX2 matvec measurement (22 G-MAC/s at a ~60 W package) gives **2.7 nJ/MAC**; two unrelated
estimates agreeing within 2x is the accuracy this rig can offer for energy. It is also the honest
counterweight to the ratio: 1.5 bits/byte is worth 1.78 kWh only where nothing else compresses at all
(in-tab, offline, zero install), not where zstd already exists.

## Open, and not decided here

- Whether `general` should also contain a file that is already compressed (to punish expansion) and a
  JSON/log slice. The 12 above cover text, source, XML, database, binary, image and numeric, but no
  log-format file.
- The trimming policy. The gate goes from 1 h to 30 min the round someone clears 55,556 B/s, announced
  before the round, never silently.

## Where this stands as a target, not a trophy

The shipped ternary codec is a prose specialist. On 16 KiB slices of each genre above it reaches
2.4243 b/B on dickens, 2.2383 on samba, and **6.2822 on osdb, 6.9341 on x-ray, 3.5015 on xml** -- worse
than gzip -9 on ten of twelve genres. That is the honest reason to publish a general board: it measures
what has to be fixed (a model that picks or mixes backends per block) rather than what is already good
(English prose at 1.4991 b/B over the whole 100 MB file).
