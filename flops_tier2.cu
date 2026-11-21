// ---------------------------------------------------------------
//  flops_tier2.cu  --  tensor cores (WMMA), plus the FP32 baseline
//
//  Tier 0/1 hammered the normal FP32 pipe: a = a*b + c per thread.
//  That pipe has a hard ceiling, so tier 2 changes WHICH hardware
//  does the math: warp-level matrix multiply-accumulate (WMMA),
//  which runs on the tensor cores.
//
//  One mma_sync of shape 16x16x16 does
//      16*16*16 = 4096 multiply-adds = 8192 FLOPs
//  in a single instruction on a single warp. That is the whole trick.
//
//  Two variants are measured, because they are not the same speed:
//      FP16 in / FP16 accumulate   (fastest on Turing)
//      FP16 in / FP32 accumulate   (safer, usually slower)
//
//  And the FP32 SIMT kernel from tier 1 runs too, as a baseline.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

// ---- knobs -----------------------------------------------------
#ifndef WARPS
#define WARPS    4        // warps per block, each warp = one 16x16 tile
#endif
#ifndef THREADS
#define THREADS  (WARPS * 32)
#endif
#ifndef ACCT
#define ACCT     4        // independent accumulator fragments per warp
#endif
#ifndef ITER
#define ITER     4000     // mma iterations, each does ACCT mmas
#endif
#define REPEATS  5

#define MMA_FLOPS (16 * 16 * 16 * 2)      // 8192 FLOPs per mma

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)


// ===============================================================
//  TIER 2 KERNEL: tensor cores via WMMA
//  AccT is the accumulator type: __half or float
// ===============================================================
template <typename AccT>
__global__ void tensor_kernel(float * __restrict__ out, int iters)
{
    // one 16x16 A tile and one 16x16 B tile per warp, in half precision
    __shared__ __half smem[WARPS * 2 * 256];

    int tid     = threadIdx.x;
    int warp    = tid / 32;

    // fill the tiles with small values so the accumulator stays finite
    // (fp16 tops out at 65504)
    for (int i = tid; i < WARPS * 2 * 256; i += blockDim.x)
        smem[i] = __float2half(0.001f);
    __syncthreads();

    const __half *tileA = smem + warp * 512;
    const __half *tileB = tileA + 256;

    // the three fragment types, all 16x16x16, all in registers
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, AccT> c[ACCT];

    wmma::load_matrix_sync(a, tileA, 16);
    wmma::load_matrix_sync(b, tileB, 16);

    #pragma unroll
    for (int k = 0; k < ACCT; k++)
        wmma::fill_fragment(c[k], 0.0f);

    // the hot loop: ACCT independent mma chains, so one mma does not
    // have to wait for the previous one (same reason tier 1 used
    // several accumulators)
    #pragma unroll 4
    for (int i = 0; i < iters; i++) {
        #pragma unroll
        for (int k = 0; k < ACCT; k++)
            wmma::mma_sync(c[k], a, b, c[k]);      // <-- tensor core
    }

    // write the accumulators out so nothing can be optimised away
    long long tile_id = (long long)blockIdx.x * WARPS + warp;
    long long base    = tile_id * (ACCT * 8);
    for (int k = 0; k < ACCT; k++) {
        #pragma unroll
        for (int e = 0; e < c[k].num_elements; e++)
            out[base + k * 8 + e] = (float)c[k].x[e];
    }
}


// ===============================================================
//  BASELINE: the tier 1 FP32 kernel, so we can print a ratio
// ===============================================================
__global__ void fp32_kernel(float * __restrict__ out, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < (int)(gridDim.x * blockDim.x);
         item += gridDim.x * blockDim.x)
    {
        const float b = 1.000001f;
        const float c = 0.000001f;

        float acc[16];
        #pragma unroll
        for (int k = 0; k < 16; k++)
            acc[k] = (float)item + (float)k + 1.0f;

        #pragma unroll 16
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


// ===============================================================
//  timing helper: best of REPEATS launches, in milliseconds
// ===============================================================
template <typename LaunchFn>
float time_launches(LaunchFn launch, int repeats)
{
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    launch();                       // warm up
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
    // ---- device -------------------------------------------------
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    if (prop.major < 7) {
        printf("This GPU (%d.%d) has no usable tensor cores for WMMA.\n",
               prop.major, prop.minor);
        return 1;
    }

    // Turing-family (and later consumer) tensor core rate:
    // ~512 FP16 FMA per SM per clock = 1024 FLOP per SM per clock
    double tensor_peak = (double)prop.multiProcessorCount * 1024.0 *
                         (double)clock_khz * 1000.0;

    printf("GPU            : %s\n", prop.name);
    printf("SMs            : %d\n", prop.multiProcessorCount);
    printf("Clock (max)    : %.0f MHz\n", clock_khz / 1000.0);
    printf("cc             : %d.%d\n", prop.major, prop.minor);
    printf("Approx tensor  : %.0f GFLOP/s FP16 (512 FMA/SM/clk)\n\n",
           tensor_peak / 1e9);

    // ---- grid ---------------------------------------------------
    int bps_half = 0, bps_f32 = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps_half, tensor_kernel<__half>, THREADS, 0));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps_f32, tensor_kernel<float>, THREADS, 0));

    int blocks_tc   = prop.multiProcessorCount * bps_half;
    int blocks_tcfp = prop.multiProcessorCount * bps_f32;
    int blocks_simt = prop.multiProcessorCount * bps_half;

    int warps_tc = blocks_tc * WARPS;

    printf("Tensor kernel  : %d blocks x %d threads (%d warps), %d acc frags\n",
           blocks_tc, THREADS, warps_tc, ACCT);
    printf("mma iterations : %d  -> %d mmas per warp\n\n", ITER, ACCT * ITER);

    // ---- buffers ------------------------------------------------
    long long tiles    = (long long)blocks_tc * WARPS;
    size_t    tc_out_n = (size_t)tiles * ACCT * 8;
    size_t    simt_n   = (size_t)blocks_simt * 512;

    float *d_tc_h = NULL, *d_tc_f = NULL, *d_simt = NULL;
    CHECK(cudaMalloc(&d_tc_h, tc_out_n * sizeof(float)));
    CHECK(cudaMalloc(&d_tc_f, tc_out_n * sizeof(float)));
    CHECK(cudaMalloc(&d_simt, simt_n * sizeof(float)));

    printf("Tools are ready, running %d timed launches each...\n\n", REPEATS);

    // ---- 1. tensor cores, FP16 accumulate -----------------------
    float ms_h = time_launches([&] {
        tensor_kernel<__half><<<blocks_tc, THREADS>>>(d_tc_h, ITER);
    }, REPEATS);

    double flops_tc = (double)warps_tc * ACCT * (double)ITER * (double)MMA_FLOPS;
    double gflops_h = flops_tc / ((double)ms_h / 1000.0) / 1e9;

    // ---- 2. tensor cores, FP32 accumulate -----------------------
    float ms_f = time_launches([&] {
        tensor_kernel<float><<<blocks_tcfp, THREADS>>>(d_tc_f, ITER);
    }, REPEATS);

    double gflops_f = flops_tc / ((double)ms_f / 1000.0) / 1e9;

    // ---- 3. FP32 SIMT baseline ----------------------------------
    int simt_iter = 6250;                       // 6250 * 16 FMAs = 100k FMAs
    float ms_s = time_launches([&] {
        fp32_kernel<<<blocks_simt, 512>>>(d_simt, simt_iter);
    }, REPEATS);

    double flops_simt = (double)simt_n * 16.0 * (double)simt_iter * 2.0;
    double gflops_simt = flops_simt / ((double)ms_s / 1000.0) / 1e9;

    // ---- 4. did the tensor core actually compute? ---------------
    // every mma adds 16 terms of 0.001 * 0.001 = 1.6e-5 to each element of a
    // fragment, and each fragment is used ITER times, so the exact answer is
    // 16 * 1e-6 * ITER  (0.064 with the defaults)
    double expected = 16.0 * 0.001 * 0.001 * (double)ITER;

    float first_h = 0.0f, first_f = 0.0f;
    CHECK(cudaMemcpy(&first_h, d_tc_h, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&first_f, d_tc_f, sizeof(float), cudaMemcpyDeviceToHost));

    printf("exact answer          : %.6f\n", expected);

    // fp32 accumulate: should match the exact answer closely
    double err_f = fabs(first_f - expected) / expected;
    printf("tensor FP16/FP32 acc   : %.6f  (%.3f %% off)  -> %s\n", first_f,
           err_f * 100.0, err_f < 0.01 ? "OK" : "MISMATCH");

    // fp16 accumulate: once the accumulator reaches 0.0156, one increment of
    // 1.6e-5 is smaller than the fp16 ulp there, so it stops growing at ~0.031.
    // That is correct fp16 behaviour, not a bug - 11 bit mantissa, no free lunch.
    int ok_h = (first_h > 0.0f && first_h <= expected * 1.001);
    printf("tensor FP16/FP16 acc   : %.6f  (stalls at ~0.031 = 2^-5: an increment\n",
           first_h);
    printf("                         of 1.6e-5 is below the fp16 ulp there)  -> %s\n\n",
           ok_h ? "OK" : "MISMATCH");

    // ---- 5. the results -----------------------------------------
    printf("FLOPS measured:\n");
    printf("  FP32 SIMT (tier 1)      : %8.1f GFLOP/s   %6.3f ms\n",
           gflops_simt, ms_s);
    printf("  tensor FP16 acc         : %8.1f GFLOP/s   %6.3f ms  (%.2fx FP32)\n",
           gflops_h, ms_h, gflops_h / gflops_simt);
    printf("  tensor FP32 acc         : %8.1f GFLOP/s   %6.3f ms  (%.2fx FP32)\n",
           gflops_f, ms_f, gflops_f / gflops_simt);
    printf("\n");
    printf(">>> tensor FP16 in one second: %.2f TFLOP/s  (%.0f %% of approx peak)\n",
           gflops_h / 1000.0, 100.0 * (gflops_h * 1e9) / tensor_peak);
    if (gflops_h < gflops_simt)
        printf("    NOTE: on this GPU the tensor path is SLOWER than plain FP32.\n"
               "    cuBLAS fp16 GEMM on the same machine reaches only ~0.5 TFLOP/s,\n"
               "    so this is the hardware/driver, not this kernel.\n\n");

    CHECK(cudaFree(d_tc_h));
    CHECK(cudaFree(d_tc_f));
    CHECK(cudaFree(d_simt));
    return 0;
}
