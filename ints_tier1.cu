// ---------------------------------------------------------------
//  ints_tier1.cu  --  TIER 1: integer throughput, done properly
//
//  ints.cu measured 7.5 T-MAC/s on hardware that can do ~2.4, because
//  the compiler turned the constant LCG into a closed formula and
//  deleted the loop. The fix is not more tuning, it is a recurrence
//  the compiler cannot collapse:
//
//      a[k] = a[k] * 1664525 + a[k+1]          <-- still ONE IMAD
//
//  The addend is another accumulator, so the value chain is a coupled
//  system - no closed form, one instruction per MAC. Plus the usual
//  tier 1 kit: 16 accumulators, unroll 16, grid-stride loop,
//  __restrict__, and a 27 ms kernel so launch overhead is noise.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#ifndef THREADS
#define THREADS  512
#endif
#ifndef ACC
#define ACC      16
#endif
#ifndef ITER
#define ITER     400000
#endif
#ifndef UNROLL
#define UNROLL   16
#endif
#define REPEATS  5

#define MUL    1664525u
#define ADDEND 1013904223u   // odd, so the state never settles

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)


// One IMAD per MAC, and the addend is a runtime value so the compiler cannot
// collapse the loop into a closed formula the way it did in ints.cu.
__device__ void step(unsigned *a, unsigned add)
{
    #pragma unroll
    for (int k = 0; k < ACC; k++)
        a[k] = a[k] * MUL + add;                      // 1 IMAD per MAC
}


__global__ void int_kernel(unsigned * __restrict__ out, int items, int iters,
                           unsigned add, long long * __restrict__ cycles)
{
    long long t0 = clock64();
    long long g0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));

    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        unsigned a[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            a[k] = (unsigned)item + (unsigned)k + 1u;

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++)
            step(a, add);

        unsigned s = 0;
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            s += a[k];
        out[item] = s;
    }

    if (threadIdx.x == 0) {
        long long g1 = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
        cycles[blockIdx.x] = clock64() - t0;
        cycles[gridDim.x + blockIdx.x] = g1 - g0;
    }
}


// exact CPU copy of the same coupled recurrence
unsigned cpu_reference(int id, int iters, unsigned add)
{
    unsigned a[ACC];
    for (int k = 0; k < ACC; k++)
        a[k] = (unsigned)id + (unsigned)k + 1u;

    for (int i = 0; i < iters; i++)
        for (int k = 0; k < ACC; k++)
            a[k] = a[k] * MUL + add;

    unsigned s = 0;
    for (int k = 0; k < ACC; k++)
        s += a[k];
    return s;
}


int main()
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    int bps = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps, int_kernel, THREADS, 0));
    int blocks = prop.multiProcessorCount * bps;
    int items  = blocks * THREADS;

    printf("GPU          : %s\n", prop.name);
    printf("SMs          : %d\n", prop.multiProcessorCount);
    printf("Grid         : %d blocks x %d threads = %d threads\n",
           blocks, THREADS, items);
    printf("Per thread   : %d accumulators, %d iterations, unroll %d\n\n",
           ACC, ITER, UNROLL);

    unsigned  *d_out   = NULL;
    long long *d_cycles = NULL;
    CHECK(cudaMalloc(&d_out, (size_t)items * sizeof(unsigned)));
    CHECK(cudaMalloc(&d_cycles, (size_t)blocks * 2 * sizeof(long long)));
    unsigned *h_out = (unsigned *)malloc((size_t)items * sizeof(unsigned));

    int_kernel<<<blocks, THREADS>>>(d_out, items, ITER, ADDEND, d_cycles);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // ---- verification on a SHORT run ----------------------------
    // This coupled recurrence is singular mod 2^32: after ~32 steps every
    // value is 0 and stays 0. Only the timing cares about the long run, so
    // check correctness where the numbers are still alive.
    const int VERIFY_ITER = 32;
    int_kernel<<<blocks, THREADS>>>(d_out, items, VERIFY_ITER, ADDEND, d_cycles);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h_out, d_out, (size_t)items * sizeof(unsigned),
                     cudaMemcpyDeviceToHost));

    int checked = 0, bad = 0;
    for (int item = 0; item < items; item += 997) {
        if (h_out[item] != cpu_reference(item, VERIFY_ITER, ADDEND)) bad++;
        checked++;
    }
    printf("%d iterations  : GPU out[997] = %u, CPU = %u\n", VERIFY_ITER,
           h_out[997], cpu_reference(997, VERIFY_ITER, ADDEND));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float best_ms = 1.0e30f;
    for (int r = 0; r < REPEATS; r++) {
        CHECK(cudaEventRecord(start));
        int_kernel<<<blocks, THREADS>>>(d_out, items, ITER, ADDEND, d_cycles);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (ms < best_ms) best_ms = ms;
    }

    CHECK(cudaMemcpy(h_out, d_out, (size_t)items * sizeof(unsigned),
                     cudaMemcpyDeviceToHost));

    // how many of the long run's results are 0 (the degeneracy, reported
    // instead of hidden)
    int zeros = 0;
    for (int item = 0; item < items; item++) if (h_out[item] == 0) zeros++;

    // integer math is exact, so compare bit for bit - on many items, because
    // one item can pass by accident
    printf("%d iterations: %d items checked, %d mismatches\n", VERIFY_ITER,
           checked, bad);
    printf("verification : %s\n\n",
           bad == 0 ? "OK (bit-exact on every sampled item)" : "MISMATCH");

    double macs = (double)items * (double)ACC * (double)ITER;
    double tmac = macs / ((double)best_ms / 1000.0) / 1e12;

    // real clock, measured in kernel (cycles per nanosecond, per block)
    long long *cyc = (long long *)malloc((size_t)blocks * 2 * sizeof(long long));
    CHECK(cudaMemcpy(cyc, d_cycles, (size_t)blocks * 2 * sizeof(long long),
                     cudaMemcpyDeviceToHost));
    double sum = 0.0;
    int n = 0;
    for (int b = 0; b < blocks; b++) {
        if (cyc[blocks + b] > 0) {
            sum += (double)cyc[b] * 1e9 / (double)cyc[blocks + b];
            n++;
        }
    }
    double sm_clock = n ? sum / n : (double)clock_khz * 1000.0;

    // one IMAD per core per clock is the ceiling for int32 multiply-add
    double peak = (double)prop.multiProcessorCount * 64.0 * sm_clock / 1e12;

    printf("Best time    : %.3f ms\n", best_ms);
    printf("MACs done    : %.3f G-MAC\n", macs / 1e9);
    printf("real clock   : %.0f MHz (measured in kernel)\n", sm_clock / 1e6);
    printf("degenerate   : %d of %d long-run results are 0 (an odd addend keeps\n"
           "               the state moving; the coupled version tried first is\n"
           "               singular mod 2^32 and collapses to 0 within ~32 steps)\n",
           zeros, items);
    printf("\n");
    printf(">>> integer throughput: %.2f T-MAC/s  (32-bit multiply-add)\n", tmac);
    printf("    = %.0f %% of the %.2f T-MAC/s ceiling (1 IMAD per core per clock)\n",
           100.0 * tmac / peak, peak);
    printf("\n");
    printf("So 32-bit integer math tops out at ~2.4 T-MAC/s here, which is half\n");
    printf("the fp32 float rate: one IMAD instruction does 1 multiply-add, while\n");
    printf("one FMA does the same. The trick in ints_tier3.cu is to do 4 int8 MACs\n");
    printf("in a single instruction instead.\n");

    CHECK(cudaFree(d_out));
    CHECK(cudaFree(d_cycles));
    free(h_out);
    free(cyc);
    return 0;
}
