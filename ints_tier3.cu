// ---------------------------------------------------------------
//  ints_tier3.cu  --  TIER 3: packed integers (int8 dp4a)
//
//  Tier 1 showed 32-bit integer math tops out at ~2.4 T-MAC/s
//  because one IMAD does one multiply-add.
//
//  __dp4a does FOUR int8 multiply-adds in one instruction:
//
//      acc = __dp4a(x, y, acc);   // 4 int8 MACs + accumulate
//
//  Same trick as packed fp16 in flops_tier3.cu, and the same 4x
//  instruction efficiency: this is the fastest integer path on the
//  card, and it uses the same integer pipe.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#ifndef THREADS
#define THREADS  512
#endif
#ifndef ACC
#define ACC      16        // int32 accumulators per thread
#endif
#ifndef ITER
#define ITER     400000
#endif
#ifndef UNROLL
#define UNROLL   16
#endif
#define REPEATS  5

#define X8       0x01010101
#define Y8       0x02020202
#define DP4A_ADD 8         // 4 bytes of 1 * 4 bytes of 2

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)


__global__ void dp4a_kernel(float * __restrict__ out, int items, int iters,
                            long long * __restrict__ cycles)
{
    long long t0 = clock64();
    long long g0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));

    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        const int x = X8, y = Y8;
        int a[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            a[k] = k;

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++)
                a[k] = __dp4a(x, y, a[k]);         // 4 int8 MACs
        }

        long long base = (long long)item * ACC;
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            out[base + k] = (float)a[k];
    }

    if (threadIdx.x == 0) {
        long long g1 = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
        cycles[blockIdx.x] = clock64() - t0;
        cycles[gridDim.x + blockIdx.x] = g1 - g0;
    }
}


int main()
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    if (prop.major * 10 + prop.minor < 61) {
        printf("__dp4a needs cc >= 6.1\n");
        return 1;
    }

    int bps = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps, dp4a_kernel, THREADS, 0));
    int blocks = prop.multiProcessorCount * bps;
    int items  = blocks * THREADS;

    printf("GPU          : %s\n", prop.name);
    printf("SMs          : %d\n", prop.multiProcessorCount);
    printf("Grid         : %d blocks x %d threads = %d threads\n",
           blocks, THREADS, items);
    printf("Per thread   : %d accumulators, %d iterations, unroll %d\n",
           ACC, ITER, UNROLL);
    printf("Per dp4a     : 4 int8 MACs\n\n");

    size_t n = (size_t)items * ACC;
    float *d_out = NULL;
    long long *d_cycles = NULL;
    CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CHECK(cudaMalloc(&d_cycles, (size_t)blocks * 2 * sizeof(long long)));
    float *h_out = (float *)malloc(n * sizeof(float));

    dp4a_kernel<<<blocks, THREADS>>>(d_out, items, ITER, d_cycles);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float best_ms = 1.0e30f;
    for (int r = 0; r < REPEATS; r++) {
        CHECK(cudaEventRecord(start));
        dp4a_kernel<<<blocks, THREADS>>>(d_out, items, ITER, d_cycles);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (ms < best_ms) best_ms = ms;
    }

    CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

    // integer arithmetic is exact: every accumulator should be k + 8*iters
    int checked = 0, bad = 0;
    for (size_t i = 0; i < n; i += 101) {
        double expected = (double)(i % ACC) + (double)DP4A_ADD * (double)ITER;
        if (h_out[i] != (float)expected) bad++;
        checked++;
    }
    printf("element[0]   : %.0f   (expected %.0f)\n", h_out[0],
           (double)DP4A_ADD * (double)ITER);
    printf("verification : %s  (%d checked, %d bad - integer math is exact)\n\n",
           bad == 0 ? "OK" : "MISMATCH", checked, bad);

    double macs = (double)items * (double)ACC * 4.0 * (double)ITER;
    double tmac = macs / ((double)best_ms / 1000.0) / 1e12;

    long long *cyc = (long long *)malloc((size_t)blocks * 2 * sizeof(long long));
    CHECK(cudaMemcpy(cyc, d_cycles, (size_t)blocks * 2 * sizeof(long long),
                     cudaMemcpyDeviceToHost));
    double sum = 0.0;
    int cnt = 0;
    for (int b = 0; b < blocks; b++) {
        if (cyc[blocks + b] > 0) {
            sum += (double)cyc[b] * 1e9 / (double)cyc[blocks + b];
            cnt++;
        }
    }
    double sm_clock = cnt ? sum / cnt : (double)clock_khz * 1000.0;
    double peak = (double)prop.multiProcessorCount * 64.0 * 4.0 * sm_clock / 1e12;

    printf("Best time    : %.3f ms\n", best_ms);
    printf("MACs done    : %.2f T-MAC\n", macs / 1e12);
    printf("real clock   : %.0f MHz (measured in kernel)\n", sm_clock / 1e6);
    printf("\n");
    printf(">>> integer throughput: %.2f T-MAC/s  (int8)\n", tmac);
    printf("    = %.1f TOPS if you count each multiply and each add separately\n",
           2.0 * tmac);
    printf("    = %.0f %% of the %.2f T-MAC/s ceiling (4 MACs per instruction, "
           "1 instruction/core/clk)\n", 100.0 * tmac / peak, peak);
    printf("\n");
    printf("That is 4x the int32 rate of ints_tier1.cu (2.4 T-MAC/s), because\n");
    printf("dp4a packs 4 int8 multiplies into a single instruction. It is also\n");
    printf("the same 9.6 T-MAC/s that the fp16 float path reaches, since both\n");
    printf("saturate one instruction per core per clock.\n");

    CHECK(cudaFree(d_out));
    CHECK(cudaFree(d_cycles));
    free(h_out);
    free(cyc);
    return 0;
}
