"""bench/run_codec.py -- the compressor ladder on whatever text you point it at.

  python -m bench.run_codec [--in-domain FILE] [--train-bytes N] [--test-bytes N]

Prints bits/byte for uniform, order-2 Markov, and the four standard codecs.
A trained LM adapter slots in at the marked place and should land ~5x below
brotli *in domain* and above it out of domain (Part 9).
"""
import argparse
import pathlib
import time

from bench.codec import MarkovByteModel, UniformModel, baselines, bits_per_byte, encode


def main():
    ap = argparse.ArgumentParser()
    # MEASURED.md: the largest English prose file in the repo (the plan doc was compressed to 11 KB)
    ap.add_argument("--in-domain", default="docs/MEASURED.md")
    ap.add_argument("--train-bytes", type=int, default=20000)
    ap.add_argument("--test-bytes", type=int, default=4000)
    a = ap.parse_args()

    raw = pathlib.Path(a.in_domain).read_bytes()
    train, test = raw[: a.train_bytes], raw[a.train_bytes: a.train_bytes + a.test_bytes]
    print("file          : %s" % a.in_domain)
    print("train / test  : %d / %d bytes" % (len(train), len(test)))

    rows = [("uniform (8 bits, no model)", bits_per_byte(UniformModel(256), test))]
    t0 = time.perf_counter()
    m = MarkovByteModel.train(train)
    train_s = time.perf_counter() - t0
    rows.append(("order-2 byte Markov", bits_per_byte(m, test)))
    for name, bpb in baselines(test).items():
        rows.append((name, bpb))
    # rows.append(("trained LM (Task U1)", bits_per_byte(TorchModelAdapter(lm), test)))

    print()
    print("%-28s %10s %8s" % ("model / codec", "bits/byte", "ratio"))
    for name, bpb in sorted(rows, key=lambda r: r[1]):
        print("%-28s %10.3f %7.2fx" % (name, bpb, 8.0 / bpb))

    blob = encode(m, list(test))
    print()
    print("lossless check: %d bytes -> %d bytes (roundtrip verified in tests)" % (len(test), len(blob)))
    print("markov train time: %.2f s (advisory only; this box is shared and noisy)" % train_s)


if __name__ == "__main__":
    main()
