// ---------------------------------------------------------------
//  flops_tier1.cu  --  same question as flops.cu, one level up
//
//  Tier 1 changes vs Tier 0 (and nothing else):
//    1. 16 accumulators instead of 4
//    2. #pragma unroll 16 on the hot loop (kills most of the loop
//       counter / compare / branch overhead)
//    3. __restrict__ on the output pointer
//    4. grid-stride loop, so the block count no longer depends on
//       the work size
//    5. compiled with -use_fast_math -arch=native
//    6. tunable from the command line:  -DACC=8 -DITER=12500 -DUNROLL=8
//
//  Still no shared memory, no streams, no tensor cores, no inline PTX.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#ifndef THREADS
#define THREADS    512     // threads per block
#endif
#ifndef ACC
#define ACC        16      // independent accumulators per thread
#endif
#ifndef ITER
#define ITER       62500   // loop iterations  -> ITER * ACC FMAs per thread
                             // (~9 ms per launch, so launch overhead is <1 %)
#endif
#ifndef UNROLL
#define UNROLL     16      // manual unroll of the hot loop
#endif
#define REPEATS    20      // timed launches, we keep the fastest

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)


// ---------------------------------------------------------------
//  The kernel
// ---------------------------------------------------------------
__global__ void flops_kernel(float * __restrict__ out, int items)
{
    // grid-stride loop: each of the gridDim.x * blockDim.x threads
    // walks over the work items, however many there are
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        const float b = 1.000001f;
        const float c = 0.000001f;

        // 8 independent FMA chains. More chains = more instructions in
        // flight = the FMA pipeline stays full instead of waiting on
        // the ~4 cycle latency of a single dependent chain.
        float a[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            a[k] = (float)item + (float)k + 1.0f;

        // hot loop, unrolled 8x
        #pragma unroll UNROLL
        for (int i = 0; i < ITER; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++)
                a[k] = a[k] * b + c;          // 1 FMA = 2 FLOPs
        }

        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            sum += a[k];

        out[item] = sum;                       // so the loop cannot be deleted
    }
}


// CPU version of the same math, just to verify item 0
float cpu_reference(int item)
{
    const float b = 1.000001f;
    const float c = 0.000001f;

    float a[ACC];
    for (int k = 0; k < ACC; k++)
        a[k] = (float)item + (float)k + 1.0f;

    for (int i = 0; i < ITER; i++)
        for (int k = 0; k < ACC; k++)
            a[k] = a[k] * b + c;

    float sum = 0.0f;
    for (int k = 0; k < ACC; k++)
        sum += a[k];
    return sum;
}


int main()
{
    // ---- 1. the GPU --------------------------------------------
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    // rough FP32 core count per SM, keyed on compute capability.
    // (This is where the "approx" in "approx peak" comes from.)
    int cc = prop.major * 10 + prop.minor;
    int cores_per_sm;
    switch (cc) {
        case 70:            cores_per_sm = 64;  break;   // Volta V100
        case 75:            cores_per_sm = 64;  break;   // Turing TU10x/TU11x
        case 80:            cores_per_sm = 64;  break;   // Ampere A100
        case 86: case 87:
        case 89:            cores_per_sm = 128; break;   // Ampere GA10x / Ada
        case 90:            cores_per_sm = 128; break;   // Hopper
        case 100: case 120: cores_per_sm = 128; break;   // Blackwell
        default:            cores_per_sm = 128; break;
    }
    int cores = prop.multiProcessorCount * cores_per_sm;
    double peak = (double)cores * 2.0 * (double)clock_khz * 1000.0;   // FLOP/s

    printf("GPU            : %s\n", prop.name);
    printf("SMs            : %d\n", prop.multiProcessorCount);
    printf("Clock (max)    : %.0f MHz  (driver value)\n", clock_khz / 1000.0);
    printf("                 (under load this card runs ~1890 MHz per nvidia-smi, so\n");
    printf("                  the real peak is higher than the number below)\n");
    printf("Approx cores   : %d  (%d per SM, cc %d.%d)\n",
           cores, cores_per_sm, prop.major, prop.minor);
    printf("Approx peak    : %.0f GFLOP/s FP32\n\n", peak / 1e9);

    // ---- 2. grid sized to what really fits ---------------------
    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, flops_kernel, THREADS, 0));

    int resident_blocks = prop.multiProcessorCount * blocks_per_sm;

    // items covered by one full wave of the GPU
    int items = resident_blocks * THREADS;
    int blocks = resident_blocks;

    printf("Blocks per SM  : %d\n", blocks_per_sm);
    printf("Grid           : %d blocks x %d threads\n", blocks, THREADS);
    printf("Work items     : %d\n", items);
    printf("FMAs / thread  : %d\n\n", ACC * ITER);

    // ---- 3. memory ---------------------------------------------
    float *d_out = NULL;
    CHECK(cudaMalloc(&d_out, (size_t)items * sizeof(float)));
    float *h_out = (float *)malloc((size_t)items * sizeof(float));

    // ---- 4. warm up --------------------------------------------
    flops_kernel<<<blocks, THREADS>>>(d_out, items);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // ---- 5. time it --------------------------------------------
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float best_ms = 1.0e30f;

    for (int r = 0; r < REPEATS; r++) {
        CHECK(cudaEventRecord(start));
        flops_kernel<<<blocks, THREADS>>>(d_out, items);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (ms < best_ms) best_ms = ms;
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    // ---- 6. verify ---------------------------------------------
    CHECK(cudaMemcpy(h_out, d_out, (size_t)items * sizeof(float),
                     cudaMemcpyDeviceToHost));

    float expected = cpu_reference(0);
    float diff = fabsf(h_out[0] - expected) / fabsf(expected);

    printf("GPU out[0]     : %.9f\n", h_out[0]);
    printf("CPU reference  : %.9f\n", expected);
    printf("Difference     : %.4f %%  -> %s\n\n", diff * 100.0f,
           diff < 0.01f ? "OK" : "MISMATCH");

    // ---- 7. the number -----------------------------------------
    // threads = items, one item per thread, each item does ACC*ITER FMAs
    double flops = (double)items * (double)ACC * (double)ITER * 2.0;
    double seconds = (double)best_ms / 1000.0;
    double gflops = flops / seconds / 1e9;

    printf("Work per launch: %.3f GFLOP\n", flops / 1e9);
    printf("Best time      : %.3f ms  (best of %d)\n", best_ms, REPEATS);
    printf("\n");
    printf(">>> FLOPS in one second: %.2f GFLOP/s  (%.3f TFLOP/s)\n",
           gflops, gflops / 1000.0);

    double ratio = 100.0 * (gflops * 1e9) / peak;
    printf("    = %.1f %% of the %.0f GFLOP/s peak implied by the driver clock",
           ratio, peak / 1e9);
    if (ratio > 100.0)
        printf("\n      (over 100 %% means the card boosts above that clock)\n");
    else
        printf("\n");

    CHECK(cudaFree(d_out));
    free(h_out);
    return 0;
}
