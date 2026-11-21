// ---------------------------------------------------------------
//  ints.cu  --  TIER 0: how many integer ops per second, naive
//
//  Same idea as flops.cu, but with whole numbers:
//
//      a = a * 1664525 + 1013904223      (an LCG, the classic
//                                         "do some math" loop)
//
//  unsigned arithmetic wraps by definition, so this is well defined
//  and the CPU can check it exactly.
//
//  Tier 0 = whatever a beginner writes, no tricks. Keep in mind it
//  may not measure what you think: see the warning at the end.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define ITERATIONS 400000
#define THREADS    512
#define REPEATS    5
#define ACC        4

#define MUL 1664525u
#define ADD 1013904223u

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)


__global__ void int_kernel(unsigned *out, int items, int iterations)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= items) return;

    unsigned a1 = (unsigned)id + 1u;
    unsigned a2 = (unsigned)id + 2u;
    unsigned a3 = (unsigned)id + 3u;
    unsigned a4 = (unsigned)id + 4u;

    for (int i = 0; i < iterations; i++) {
        a1 = a1 * MUL + ADD;
        a2 = a2 * MUL + ADD;
        a3 = a3 * MUL + ADD;
        a4 = a4 * MUL + ADD;
    }

    out[id] = a1 + a2 + a3 + a4;
}


// same loop on the CPU, exact (unsigned wraps identically)
unsigned cpu_reference(int id, int iterations)
{
    unsigned a1 = (unsigned)id + 1u;
    unsigned a2 = (unsigned)id + 2u;
    unsigned a3 = (unsigned)id + 3u;
    unsigned a4 = (unsigned)id + 4u;

    for (int i = 0; i < iterations; i++) {
        a1 = a1 * MUL + ADD;
        a2 = a2 * MUL + ADD;
        a3 = a3 * MUL + ADD;
        a4 = a4 * MUL + ADD;
    }
    return a1 + a2 + a3 + a4;
}


int main()
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    int blocks = prop.multiProcessorCount * 2;
    int items  = blocks * THREADS;

    printf("GPU          : %s\n", prop.name);
    printf("Grid         : %d blocks x %d threads = %d threads\n",
           blocks, THREADS, items);
    printf("Per thread   : %d accumulators, %d iterations\n\n", ACC, ITERATIONS);

    unsigned *d_out = NULL;
    CHECK(cudaMalloc(&d_out, (size_t)items * sizeof(unsigned)));
    unsigned *h_out = (unsigned *)malloc((size_t)items * sizeof(unsigned));

    int_kernel<<<blocks, THREADS>>>(d_out, items, ITERATIONS);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float best_ms = 1.0e30f;
    for (int r = 0; r < REPEATS; r++) {
        CHECK(cudaEventRecord(start));
        int_kernel<<<blocks, THREADS>>>(d_out, items, ITERATIONS);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (ms < best_ms) best_ms = ms;
    }

    CHECK(cudaMemcpy(h_out, d_out, (size_t)items * sizeof(unsigned),
                     cudaMemcpyDeviceToHost));

    // integer math is exact, so this is a bit-for-bit check
    unsigned expected = cpu_reference(0, ITERATIONS);
    printf("GPU out[0]   : %u\n", h_out[0]);
    printf("CPU out[0]   : %u\n", expected);
    printf("verification : %s\n\n", h_out[0] == expected ? "OK (exact)" : "MISMATCH");

    // one IMAD instruction = 1 32-bit multiply + 1 add, counted as 1 MAC
    double macs = (double)items * ACC * (double)ITERATIONS;
    double tmac = macs / ((double)best_ms / 1000.0) / 1e12;

    // hardware ceiling: 1 IMAD per core per clock
    double peak = (double)prop.multiProcessorCount * 64.0 *
                  (double)clock_khz * 1000.0 / 1e12;

    printf("Best time    : %.3f ms\n", best_ms);
    printf(">>> integer throughput: %.2f T-MAC/s (%u-bit multiply-add)\n",
           tmac, 32);
    printf("    hardware ceiling is about %.2f T-MAC/s (1 IMAD per core per "
           "clock at the driver clock)\n", peak);

    if (tmac > peak) {
        printf("\n    WARNING: %.2f T-MAC/s is far above the %.2f T-MAC/s the "
               "hardware can do.\n", tmac, peak);
        printf("    That is not a fast kernel, that is a deleted kernel: the "
               "compiler\n");
        printf("    folded this constant recurrence into a closed formula and "
               "removed\n");
        printf("    the loop. The answer is still correct, so the verification "
               "passes -\n");
        printf("    only a peak check catches it. ints_tier1.cu uses a "
               "recurrence that\n");
        printf("    cannot be folded, and measures the real thing.\n");
    }

    CHECK(cudaFree(d_out));
    free(h_out);
    return 0;
}
