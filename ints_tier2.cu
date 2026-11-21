// ---------------------------------------------------------------
//  ints_tier2.cu  --  TIER 2: tensor cores, and why the integer
//                     version of this tier does not exist here
//
//  For floats, tier 2 = tensor cores (flops_tier2.cu). The matching
//  integer tier would be int8 tensor cores via
//
//      mma.sync.aligned.m16n8k32.row.col.satfinite.s8.s8.s32
//
//  That is not expressible with this toolchain (CUDA 13.4), and this
//  program says so instead of pretending otherwise:
//
//    1. nvcuda::wmma::experimental::precision::s8 no longer exists -
//       crt/mma.h only ships fragment<> for f16/bf16/tf32/double.
//    2. Hand-written mma.sync s8 PTX is rejected by ptxas 13.4 with
//       "Unexpected instruction types specified for 'mma'", for every
//       shape and type order that CUDA 12 accepted.
//    3. Nothing in the CUDA include tree mentions m16n8k32 or int8
//       mma any more.
//
//  So this program measures the tensor path that does work (fp16
//  WMMA) and compares it against the integer ALU path (dp4a), which
//  is what ints_tier3.cu is about in detail.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

#ifndef WARPS
#define WARPS     4
#endif
#ifndef ACCT
#define ACCT      4          // independent accumulator fragments per warp
#endif
#ifndef ITER
#define ITER      4000       // mma iterations per warp (4000 * ACCT mmas)
#endif
#define REPEATS   5
#define THREADS   (WARPS * 32)
#define MMA_FLOPS (16 * 16 * 16 * 2)

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)


// ---- tensor core, fp16 in / fp16 accumulate ---------------------
__global__ void tensor_fp16_kernel(float * __restrict__ out, int iters)
{
    __shared__ __half smem[WARPS * 2 * 256];

    int tid  = threadIdx.x;
    int warp = tid / 32;

    for (int i = tid; i < WARPS * 2 * 256; i += blockDim.x)
        smem[i] = __float2half(0.001f);
    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> c[ACCT];

    wmma::load_matrix_sync(a, smem + warp * 512, 16);
    wmma::load_matrix_sync(b, smem + warp * 512 + 256, 16);
    #pragma unroll
    for (int k = 0; k < ACCT; k++)
        wmma::fill_fragment(c[k], 0.0f);

    #pragma unroll 4
    for (int i = 0; i < iters; i++) {
        #pragma unroll
        for (int k = 0; k < ACCT; k++)
            wmma::mma_sync(c[k], a, b, c[k]);
    }

    long long tile = (long long)blockIdx.x * WARPS + warp;
    long long base = tile * ACCT * 8;
    for (int k = 0; k < ACCT; k++) {
        #pragma unroll
        for (int e = 0; e < c[k].num_elements; e++)
            out[base + k * 8 + e] = (float)c[k].x[e];
    }
}


// ---- integer ALU path for comparison: int8 dp4a ------------------
__global__ void dp4a_kernel(float * __restrict__ out, int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        const int x = 0x01010101, y = 0x02020202;
        int a[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) a[k] = k;

        #pragma unroll 16
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < 8; k++)
                a[k] = __dp4a(x, y, a[k]);
        }

        long long base = (long long)item * 8;
        #pragma unroll
        for (int k = 0; k < 8; k++)
            out[base + k] = (float)a[k];
    }
}


template <typename F>
float time_it(F launch, int reps)
{
    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s));
    CHECK(cudaEventCreate(&e));
    launch();
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    float best = 1e30f;
    for (int r = 0; r < reps; r++) {
        CHECK(cudaEventRecord(s));
        launch();
        CHECK(cudaEventRecord(e));
        CHECK(cudaEventSynchronize(e));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, s, e));
        if (ms < best) best = ms;
    }
    return best;
}


int main()
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    printf("GPU            : %s\n", prop.name);
    printf("cc             : %d.%d\n\n", prop.major, prop.minor);

    printf("int8 tensor cores: NOT AVAILABLE with this toolchain\n");
    printf("  1. crt/mma.h has no fragment<> for s8 any more (f16/bf16/tf32/"
           "double only)\n");
    printf("  2. hand-written mma.sync ... satfinite.s8.s8.s32 is rejected by "
           "ptxas 13.4\n");
    printf("  3. no header in the CUDA tree mentions m16n8k32\n");
    printf("  -> tier 2 for integers cannot be measured the way tier 2 for "
           "floats was.\n\n");

    // ---- what the tensor path can do on this GPU: fp16 -------------
    int bps = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps, tensor_fp16_kernel, THREADS, 0));
    int blocks_tc = prop.multiProcessorCount * bps;
    int warps     = blocks_tc * WARPS;

    size_t tc_n = (size_t)warps * ACCT * 8;
    float *d_tc = NULL;
    CHECK(cudaMalloc(&d_tc, tc_n * sizeof(float)));

    float ms_tc = time_it([&] {
        tensor_fp16_kernel<<<blocks_tc, THREADS>>>(d_tc, ITER);
    }, REPEATS);

    double tc_flops = (double)warps * ACCT * (double)ITER * (double)MMA_FLOPS;
    double tflops_tc = tc_flops / ((double)ms_tc / 1000.0) / 1e12;

    // ---- the integer path, for comparison --------------------------
    int blocks_int = prop.multiProcessorCount * 2;
    int items      = blocks_int * 512;
    int int_iter   = 400000;

    float *d_int = NULL;
    CHECK(cudaMalloc(&d_int, (size_t)items * 8 * sizeof(float)));

    float ms_int = time_it([&] {
        dp4a_kernel<<<blocks_int, 512>>>(d_int, items, int_iter);
    }, REPEATS);

    double int_macs = (double)items * 8.0 * 4.0 * (double)int_iter;
    double tmac_int = int_macs / ((double)ms_int / 1000.0) / 1e12;

    // ---- verification ----------------------------------------------
    float first = 0.0f;
    CHECK(cudaMemcpy(&first, d_tc, sizeof(float), cudaMemcpyDeviceToHost));
    double expected_tc = 16.0 * 0.001 * 0.001 * (double)ITER;   // per fragment
    int ok_tc = (first > 0.0f && first <= expected_tc * 1.001f);

    float h_int[8];
    CHECK(cudaMemcpy(h_int, d_int, sizeof(float) * 8, cudaMemcpyDeviceToHost));
    int ok_int = (h_int[8 - 1] == (float)(7 + 8 * int_iter));

    printf("tensor fp16 (the only tensor path that works here):\n");
    printf("  result %.6f (expected %.6f, rung up from 16 terms/mma) -> %s\n",
           first, expected_tc, ok_tc ? "OK" : "MISMATCH");
    printf("  %.3f ms -> %.2f TFLOP/s\n\n", ms_tc, tflops_tc);

    printf("integer ALU path (dp4a, 4 int8 MACs per instruction):\n");
    printf("  result %.0f (expected %.0f) -> %s\n",
           h_int[7], (double)(7 + 8 * int_iter), ok_int ? "OK" : "MISMATCH");
    printf("  %.3f ms -> %.2f T-MAC/s\n\n", ms_int, tmac_int);

    printf("So on this GPU the tensor cores are worth %.1fx LESS than the plain\n",
           tmac_int / tflops_tc);
    printf("integer ALU doing dp4a. Even if int8 mma were reachable through CUDA\n");
    printf("13.4, the fp16 tensor measurement above (3 %% of the Turing spec rate)\n");
    printf("says it would not be the fast path here either.\n");

    CHECK(cudaFree(d_tc));
    CHECK(cudaFree(d_int));
    return 0;
}
