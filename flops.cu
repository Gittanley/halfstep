// ---------------------------------------------------------------
//  flops.cu  --  "How many FLOPs can my GPU do in one second?"
//
//  Tier 0 CUDA program. No streams, no shared memory, no launch
//  tuning beyond what cudaOccupancy gives us, no __restrict__,
//  no fast-math flags. Just a kernel, two events and a division.
//
//  The idea is the simplest one possible:
//
//      every thread does the same math again and again:
//          a = a * b + c;          <-- 1 FMA  = 2 floating point ops
//
//  we count all the FMAs we did, we measure how long it took,
//  and we divide. FLOPs / seconds = FLOP/s.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>

#define ITERATIONS 1000000   // how many times each thread repeats the loop
                             // (~40 ms per launch: short kernels pay a large
                             //  fixed launch overhead on Windows/WDDM)
#define THREADS    256       // threads per block
#define REPEATS    10        // how often we time the kernel (we keep the fastest)
#define FMAS       4         // FMAs per loop iteration (see note in kernel)

// tiny error check, nothing fancy
#define CHECK(call)                                                      \
    do {                                                                 \
        cudaError_t err = (call);                                        \
        if (err != cudaSuccess) {                                        \
            printf("CUDA error %s at line %d\n",                         \
                   cudaGetErrorString(err), __LINE__);                   \
            exit(1);                                                     \
        }                                                                \
    } while (0)


// ---------------------------------------------------------------
//  The kernel
// ---------------------------------------------------------------
__global__ void flops_kernel(float *out, int iterations)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    // numbers that grow slowly so they never turn into inf or NaN
    float b = 1.000001f;
    float c = 0.000001f;

    // We use 4 accumulators instead of 1. A single a = a*b + c chain
    // would make every FMA wait for the previous one (~4 cycle latency)
    // and we would measure latency, not throughput. 4 chains is a
    // one-line change and it is what everybody writes first anyway.
    float a1 = (float)id + 1.0f;
    float a2 = (float)id + 2.0f;
    float a3 = (float)id + 3.0f;
    float a4 = (float)id + 4.0f;

    for (int i = 0; i < iterations; i++) {
        a1 = a1 * b + c;
        a2 = a2 * b + c;
        a3 = a3 * b + c;
        a4 = a4 * b + c;
    }

    // write the result out so the compiler cannot delete the loop
    out[id] = a1 + a2 + a3 + a4;
}


// ---------------------------------------------------------------
//  Same math on the CPU, only to check that the GPU really did it
// ---------------------------------------------------------------
float cpu_reference(int id, int iterations)
{
    float b = 1.000001f;
    float c = 0.000001f;

    float a1 = (float)id + 1.0f;
    float a2 = (float)id + 2.0f;
    float a3 = (float)id + 3.0f;
    float a4 = (float)id + 4.0f;

    for (int i = 0; i < iterations; i++) {
        a1 = a1 * b + c;
        a2 = a2 * b + c;
        a3 = a3 * b + c;
        a4 = a4 * b + c;
    }
    return a1 + a2 + a3 + a4;
}


int main()
{
    // ---- 1. which GPU do we have --------------------------------
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("GPU            : %s\n", prop.name);
    printf("SMs            : %d\n", prop.multiProcessorCount);
    printf("Max threads/SM : %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Threads/block  : %d, loop iterations: %d, FMAs/loop: %d\n\n",
           THREADS, ITERATIONS, FMAS);

    // ---- 2. how many blocks fit on the GPU at the same time -----
    int blocks_per_sm = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, flops_kernel, THREADS, 0));

    int blocks = prop.multiProcessorCount * blocks_per_sm;
    long long threads = (long long)blocks * THREADS;

    printf("Blocks per SM  : %d\n", blocks_per_sm);
    printf("Blocks         : %d\n", blocks);
    printf("Threads        : %lld\n\n", threads);

    // ---- 3. memory ----------------------------------------------
    float *d_out = NULL;
    CHECK(cudaMalloc(&d_out, threads * sizeof(float)));
    float *h_out = (float *)malloc(threads * sizeof(float));

    // ---- 4. warm up (first launch is always slow) ---------------
    flops_kernel<<<blocks, THREADS>>>(d_out, ITERATIONS);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // ---- 5. time the kernel REPEATS times, keep the fastest -----
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    float best_ms = 1.0e30f;

    for (int r = 0; r < REPEATS; r++) {
        CHECK(cudaEventRecord(start));
        flops_kernel<<<blocks, THREADS>>>(d_out, ITERATIONS);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));

        printf("run %2d : %8.3f ms\n", r + 1, ms);
        if (ms < best_ms) best_ms = ms;
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    // ---- 6. did the GPU really compute something? ---------------
    CHECK(cudaMemcpy(h_out, d_out, threads * sizeof(float), cudaMemcpyDeviceToHost));

    float expected = cpu_reference(0, ITERATIONS);
    float diff = fabsf(h_out[0] - expected) / fabsf(expected);

    printf("\nGPU out[0]     : %.9f\n", h_out[0]);
    printf("CPU reference  : %.9f\n", expected);
    printf("Difference     : %.4f %%\n", diff * 100.0f);
    // The GPU fuses a*b+c into a single FMA instruction, the CPU does not.
    // After 100000 iterations that tiny rounding difference grows a bit,
    // so a few tenths of a percent is expected and means it worked.
    if (diff < 0.01f)
        printf("Verification   : OK (kernel really did the math)\n\n");
    else
        printf("Verification   : something is wrong\n\n");

    // ---- 7. the number you came for -----------------------------
    // one FMA = 1 multiply + 1 add = 2 FLOPs
    double flops = (double)threads * (double)ITERATIONS * (double)FMAS * 2.0;
    double seconds = (double)best_ms / 1000.0;

    double flops_per_second = flops / seconds;

    printf("Work per launch: %.3f GFLOP\n", flops / 1e9);
    printf("Best time      : %.3f ms\n", best_ms);
    printf("\n");
    printf(">>> FLOPS in one second: %.2f GFLOP/s  (%.3f TFLOP/s)\n",
           flops_per_second / 1e9, flops_per_second / 1e12);

    // ---- 8. clean up --------------------------------------------
    CHECK(cudaFree(d_out));
    free(h_out);

    // (and yes: this is a "peak FP32 throughput" measurement. The real
    //  peak is roughly cores * 2 * boost_clock, which for this card is
    //  well above the number above - the kernel is naive, and loop
    //  counter + branch instructions eat issue slots. That is fine,
    //  that is what Tier 0 means.)
    return 0;
}
