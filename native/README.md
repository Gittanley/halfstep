# native -- the decoder outside a browser, one process, under 32 MiB

`hstcodec` reads the same flat artifact `web/hst.wasm` reads and decodes the same archive, but as a
native process: no WebAssembly, no CPython, no torch. The memory-class claim (`PeakWorkingSet` below
32 MiB while decoding) can only be measured here, because the Python decoder is 1.1 GB of CPython plus
torch and the wasm page asks for 128 MiB of initial memory.

One file of arithmetic, no dependencies beyond the CRT, and every kernel is the same code the browser
runs: `wasm/hst.c` compiles unchanged for both targets.

## Build

```
gcc -O3 -mavx2 -ffp-contract=off -DHST_NATIVE -I native \
    native/hstcodec.c native/coder.c native/order1.c wasm/hst.c -o native/hstcodec -lpsapi
```

* `-DHST_NATIVE` makes `wasm/hst.c` include `native/hst_simd.h` (an SSE2 shim for the wasm SIMD
  intrinsics it uses) and typedef `usize` as `uint64_t`.
* `-ffp-contract=off` keeps the compiler from fusing a multiply and an add into an FMA the wasm build
  does not have, so both targets round identically.
* `-lpsapi` is for `GetProcessMemoryInfo`, which is where the measured working set comes from.

## Verbs

```
native/hstcodec encode --model native/enwik8_d384.bin --in raw.bin --n 100001 --out a.hsz
native/hstcodec encode --model native/enwik8_d384.bin --in raw.bin --n 4000 --fallback --out a.hsz
native/hstcodec decode --model native/enwik8_d384.bin --in a.hsz --out back.bin
native/hstcodec probe  --model native/enwik8_d384.bin --in raw.bin --n 12
```

`probe` prints the 256 logits the coder sees at each position, for the torch parity check. Encode and
decode stream both sides: input in 1 MiB chunks, archive in a sliding 1 MiB window, decoded bytes out in
1 MiB blocks, so peak memory is the model plus two buffers, not the corpus.

`--fallback` codes the input twice, once with the byte LM and once with the adaptive order-1 model of
`native/order1.c` (the C port of `zoo/order1.py`), keeps the smaller, and puts one flag byte in front:
`0` = LM, `1` = order-1. The flag costs a byte on prose to save the expansion below.

## Measured

Protocol: `--rung small` artifact, alibi, ctx 512, d 384, 6 layers, 4 heads, ffn 576, tied, emb 8 bits,
1,747,508-byte packed file; enwik8 held-out text from `data/shards_enwik8_test` (bytes 95,000,000+ of
the file). Numbers below are the last recorded run; every run ends with a `cmp` against the input.

| n | archive | bits/byte | encode | decode | peak working set | private |
|---|---------|-----------|--------|--------|------------------|---------|
| 100,001 | 19,185 B | 1.5334 | 146.7 s, 681.7 B/s | 146.5 s, 682.6 B/s | 14,980 KiB | 25,344 KiB |
| 1,000,001 | 188,823 B | 1.5104 | 1,481.9 s, 674.8 B/s | 1,474.2 s, 678.3 B/s | 15,912 KiB | 25,352 KiB |

Medians of three alternating encode/decode rounds at 100,001 bytes (`logs/w1_native_bench.log`: encode
152.6 / 146.7 / 145.7 s, decode 147.1 / 146.5 / 146.5 s) and one round at 1,000,001 bytes
(`logs/w1_native_bench_1m.log`). Every round ends with `cmp` identical, and the three 100 kB archives
are byte-identical (`sha256 24df42f50e70b0cb...`), so the codec is deterministic as well as exact.

`bits/byte` counts the coded bits over the input; the 17-byte archive header is extra, so the 100 kB
payload is 19,185 B on disk = 1.5348 bits/byte including the header. Peak working set does not grow with
n: 14,980 KiB at 100 kB against 15,912 KiB at 1 MB, so the window keeps memory at the model plus two
1 MiB buffers, not at the corpus.

The Python reference path (`zoo/byte_lm_archive.py --exact`) codes the same 100,001 bytes to 19,161 B
(1.5329 bits/byte) at 83.5 B/s, so the native decoder is **8.2x faster** for +0.0023 bits/byte. The 1 MB
row is 1.5104 because the model has more context to work with, not because the coder changed.

## Off-domain input

A model trained on enwik8 prose is confidently wrong on anything else, and a confidently wrong model
codes worse than a counter. 4,000 bytes of the MIDI pieces:

| input | plain | with `--fallback` | bits/byte | round trip |
|-------|-------|-------------------|-----------|------------|
| `web/midi_a.mid` | 4,311 B (8.5862) | **1,858 B** (1,857 payload + 1 flag) | **3.6793** | exact, `cmp` identical |
| `web/midi_b.mid` | — | 1,761 B (1,743 payload + 1 flag) | 3.5220 | exact |
| 4,000 B of `docs/NUMBERS.md` | 1,772 B (3.5440) | 1,773 B, LM kept | 3.5460 | exact |

Encode 7.8 s / 514.2 B/s, peak working set 17,240 KiB encoding and 5,900 KiB decoding (the order-1 model
is 257x256 int32 counts, 263 KiB). So the archive stops expanding by 2,311 bytes on input the model has
never seen, and pays exactly one flag byte on input it has.

`tests/test_native_order1.py` pins this. The C order-1 stream is the same *length* as `zoo/order1.py`'s
(1,840 and 1,743 payload bytes on the two MIDI slices) but not the same last bits, from byte 159 and 178
on: Python divides a float64 probability sum, the C multiplies an exact integer row. That is the same
relationship the LM path already has (Python 19,161 B, native 19,185 B on 100 kB), so each side decodes
only the stream it wrote.

## What this does not prove

Audible/textual output was verified by `cmp`, but no independent decoder exists: the archive format is
ours end to end. The memory number is for this artifact and this corpus; it is not a claim that any
larger model in the same family decodes under 32 MiB.
