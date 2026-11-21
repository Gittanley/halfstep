// ---------------------------------------------------------------
//  flops_tier3.cu  --  packed FP16 (half2 / HFMA2) vs plain FP32
//
//  Tier 2 showed the tensor cores on this GPU are slower than plain
//  FP32. There is one more path that does not use tensor cores at
//  all: packed FP16 arithmetic.
//
//  A float FMA works on one value.  A half2 FMA works on two:
//
//      __half2 a, b, c;
//      a = __hfma2(a, b, c);     -> 2 FMAs = 4 FLOPs, ONE instruction
//
//  On paper that doubles FP32 throughput, and it uses the ordinary
//  CUDA cores, not the tensor cores.
//
//  Same harness as tier 2: the FP32 SIMT kernel runs too, as a
//  baseline, in the same process.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// ---- knobs -----------------------------------------------------
#ifndef THREADS
#define THREADS  512
#endif
#ifndef ACC
#define ACC      8         // half2 accumulators per thread (x2 lanes = 16 values)
#endif
#ifndef ITER
#define ITER     400000    // iterations -> ACC*ITER HFMA2 per thread
                             // (~28 ms of fp16 work per launch: short kernels
                             //  lose a lot to the fixed launch overhead)
#endif
#define REPEATS  10

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)

// Values chosen so the recurrence is bounded AND verifiable:
//     a -> a * b + c      with b = 0.984375, and c different per lane
//     c_lo = 1 -> converges to 1 / (1 - b) = 64
//     c_hi = 3 -> converges to 3 / (1 - b) = 192
// Nothing overflows (fp16 tops out at 65504), nothing stalls (the step
// near the fixed point is ~1.0, far above the fp16 ulp there), and the
// two lanes end on different numbers, so swapped lanes would be obvious.
#define B_VAL   0.984375f
#define B_LANE  0.984375f
#define C_LO    1.0f
#define C_HI    3.0f


// ===============================================================
//  TIER 3 KERNEL: packed FP16, two FMAs per instruction
// ===============================================================
__global__ void half2_kernel(float * __restrict__ out, int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        // broadcast the constants into both fp16 lanes
        const __half2 b = __float2half2_rn(B_LANE);
        const __half2 c = __floats2half2_rn(C_LO, C_HI);

        // ACC independent accumulator pairs = 2*ACC independent chains
        __half2 a[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            // low lane and high lane start at different values, so a
            // lane-mixup bug would show up in the verification
            float lo = (float)item + (float)k + 1.0f;
            float hi = lo + 1000.0f;
            a[k] = __floats2half2_rn(lo, hi);
        }

        #pragma unroll 8
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++)
                a[k] = __hfma2(a[k], b, c);       // 2 FMAs, 4 FLOPs
        }

        // write both lanes out separately
        long long base = (long long)item * ACC * 2;
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            out[base + k * 2 + 0] = __low2float(a[k]);
            out[base + k * 2 + 1] = __high2float(a[k]);
        }
    }
}


// ===============================================================
//  BASELINE: FP32 SIMT (the tier 1 kernel)
// ===============================================================
__global__ void fp32_kernel(float * __restrict__ out, int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        const float b = 1.000001f;
        const float c = 0.000001f;

        float acc[16];
        #pragma unroll
        for (int k = 0; k < 16; k++)
            acc[k] = (float)item + (float)k + 1.0f;

        #pragma unroll 8
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < 16; k++)
                acc[k] = acc[k] * b + c;
        }

        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; k++)
            sum += acc[k];

        out[item] = sum;
    }
}


// ---------------------------------------------------------------
//  CPU reference: the same recurrence in float
// ---------------------------------------------------------------
float cpu_half2_reference(int item, int k, int iters, bool high_lane)
{
    float a = (float)item + (float)k + 1.0f;
    float c = high_lane ? C_HI : C_LO;
    if (high_lane) a += 1000.0f;

    for (int i = 0; i < iters; i++)
        a = a * B_LANE + c;
    return a;
}


template <typename LaunchFn>
float time_launches(LaunchFn launch, int repeats)
{
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    launch();
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    float best = 1.0e30f;
    for (int r = 0; r < repeats; r++) {
        CHECK(cudaEventRecord(start));
        launch();
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));

        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (ms < best) best = ms;
    }

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return best;
}


int main()
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    if (prop.major < 7) {
        printf("Packed fp16 math (__hfma2) needs cc >= 7.0, this is %d.%d\n",
               prop.major, prop.minor);
        return 1;
    }

    // Turing/Ampere/Ada: 64 fp32 cores per SM, but packed fp16 does
    // 2 FMAs per core per clock -> 128 FMA/SM/clk for half2
    int cores_per_sm = 64;
    int cores = prop.multiProcessorCount * cores_per_sm;

    double fp32_peak = (double)cores * 2.0 * (double)clock_khz * 1000.0;
    double fp16_peak = fp32_peak * 2.0;             // packed = double rate

    printf("GPU            : %s\n", prop.name);
    printf("SMs            : %d\n", prop.multiProcessorCount);
    printf("Clock (driver) : %.0f MHz  (card boosts higher under load)\n",
           clock_khz / 1000.0);
    printf("cc             : %d.%d\n", prop.major, prop.minor);
    printf("FP32 peak      : %.0f GFLOP/s   (spec arithmetic)\n",
           fp32_peak / 1e9);
    printf("FP16 packed    : %.0f GFLOP/s   (2 FMAs per instruction)\n\n",
           fp16_peak / 1e9);

    // ---- grid ---------------------------------------------------
    int bps = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps, half2_kernel, THREADS, 0));

    int blocks = prop.multiProcessorCount * bps;
    int items  = blocks * THREADS;

    printf("Grid           : %d blocks x %d threads = %d work items\n",
           blocks, THREADS, items);
    printf("Per thread     : %d half2 accumulators, %d iterations, "
           "%d HFMA2 each\n\n", ACC, ITER, ACC);

    // ---- buffers ------------------------------------------------
    size_t half_n = (size_t)items * ACC * 2;
    float *d_h2 = NULL, *d_f32 = NULL;
    CHECK(cudaMalloc(&d_h2, half_n * sizeof(float)));
    CHECK(cudaMalloc(&d_f32, (size_t)items * sizeof(float)));

    printf("Running %d timed launches each...\n\n", REPEATS);

    // ---- 1. packed fp16 -----------------------------------------
    float ms_h2 = time_launches([&] {
        half2_kernel<<<blocks, THREADS>>>(d_h2, items, ITER);
    }, REPEATS);

    // per thread per iteration: ACC HFMA2 = ACC * 2 FMAs = ACC * 4 FLOPs
    double flops_h2 = (double)items * ACC * 4.0 * (double)ITER;
    double gflops_h2 = flops_h2 / ((double)ms_h2 / 1000.0) / 1e9;

    // ---- 2. fp32 baseline (same idea: 16 FMAs per iteration) ----
    float ms_f32 = time_launches([&] {
        fp32_kernel<<<blocks, THREADS>>>(d_f32, items, ITER);
    }, REPEATS);

    double flops_f32 = (double)items * 16.0 * (double)ITER * 2.0;
    double gflops_f32 = flops_f32 / ((double)ms_f32 / 1000.0) / 1e9;

    // ---- 3. verification ----------------------------------------
    float *h = (float *)malloc(half_n * sizeof(float));
    CHECK(cudaMemcpy(h, d_h2, half_n * sizeof(float), cudaMemcpyDeviceToHost));

    // item 0, accumulator 0, both lanes
    float cpu_lo = cpu_half2_reference(0, 0, ITER, false);
    float cpu_hi = cpu_half2_reference(0, 0, ITER, true);
    float err_lo = fabsf(h[0] - cpu_lo) / cpu_lo;
    float err_hi = fabsf(h[1] - cpu_hi) / cpu_hi;

    printf("lane lo : gpu %.6f   cpu %.6f   (fixed point %.1f, %.3f %% off)\n",
           h[0], cpu_lo, C_LO / (1.0f - B_LANE), err_lo * 100.0f);
    printf("lane hi : gpu %.6f   cpu %.6f   (fixed point %.1f, %.3f %% off)\n",
           h[1], cpu_hi, C_HI / (1.0f - B_LANE), err_hi * 100.0f);
    printf("the two lanes end on different numbers on purpose, so a swapped-lane\n");
    printf("or single-lane bug shows up right here\n");
    // each lane walks to its fixed point and then stops a few fp16 ulps short
    // of it (63 instead of 64, 196 instead of 192), because near the fixed
    // point one step becomes smaller than the ulp. 5 % covers that.
    printf("verification : %s\n\n",
           (err_lo < 0.05f && err_hi < 0.05f)
               ? "OK (each lane lands a few ulps from its fixed point)"
               : "MISMATCH");

    // ---- 4. results ---------------------------------------------
    printf("FLOPS measured:\n");
    printf("  FP32 SIMT       : %8.1f GFLOP/s   %6.3f ms\n", gflops_f32, ms_f32);
    printf("  FP16 packed     : %8.1f GFLOP/s   %6.3f ms  (%.2fx FP32)\n",
           gflops_h2, ms_h2, gflops_h2 / gflops_f32);
    printf("\n");
    printf(">>> FP16 packed in one second: %.2f TFLOP/s  (%.2fx the fp32 rate)\n",
           gflops_h2 / 1000.0, gflops_h2 / gflops_f32);

    double ratio = 100.0 * (gflops_h2 * 1e9) / fp16_peak;
    printf("    = %.1f %% of the %.0f GFLOP/s packed-fp16 peak implied by the "
           "driver clock", ratio, fp16_peak / 1e9);
    if (ratio > 100.0)
        printf("\n      (over 100 %% means the card boosts above that clock)\n");
    else
        printf("\n");

    CHECK(cudaFree(d_h2));
    CHECK(cudaFree(d_f32));
    free(h);
    return 0;
}
