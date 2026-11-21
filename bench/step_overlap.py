"""Does a real integer GEMM overlap a real float GEMM? (Task I8 follow-up)

The synthetic co-residency microbenchmark reached 1.8x wall-time overlap, but only by capping each
kernel at half occupancy. This measures the question the step actually asks: with the real kernels,
at their own occupancy, how much of the integer work hides behind the float wgrad?

Answer on this device: almost none. The f32 wgrad fills every SM, so the integer kernel waits.
Run: python -m bench.step_overlap
"""
from trainer import intops

# ffn_down at the reference block shape: int forward on T tokens against float wgrad over T tokens
M, N, K = 2048, 512, 512


def measure(T, reps=5, tries=3):
    """Best of `tries` runs each way. Timing on this host moves ~25% between runs, so take the min."""
    serial = min(intops.bench_pair(M, N, K, T, reps, False) for _ in range(tries))
    overlap = min(intops.bench_pair(M, N, K, T, reps, True) for _ in range(tries))
    return serial, overlap


def main():
    print("reference block ffn_down: int fwd (%d x %d, K=%d) vs float wgrad (reduction T)" % (M, N, K))
    for T in (512, 2048):
        serial, overlap = measure(T)
        available = M * N * K / (M * N * K + M * N * T)      # share of the pair the int side is
        print("  T=%4d  int %5.1fM vs f32 %6.1fM MACs" % (T, M * N * K / 1e6, M * N * T / 1e6))
        print("        serial %.3f ms, two streams %.3f ms, gain %+.1f%%, factor %.2fx"
              % (serial, overlap, 100 * (serial / overlap - 1), serial / overlap))
        print("        upper bound from the work split: %+.1f%%" % (100 * available))


if __name__ == "__main__":
    main()
