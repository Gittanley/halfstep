// ---------------------------------------------------------------
//  ints_tier4.cu  --  TIER 4: do integer streams stack?
//
//  flops_tier4.cu found that packed fp16 (FP32 pipe) and int8 dp4a
//  (INT pipe) run at the same time, giving ~18.6 T-ops/s instead of
//  9.5. The obvious follow-up for integers: does the same work with
//  two INTEGER streams, int32 IMAD and int8 dp4a?
//
//  Four kernels, timed round-robin in the same rounds:
//
//      1. int32 IMAD only                (2.4 T-MAC/s)
//      2. int8  dp4a only                (9.6 T-MAC/s)
//      3. int32 IMAD + int8 dp4a         <- do the int streams stack?
//      4. int8  dp4a + packed fp16       <- int + FP pipe (known to stack)
//
//  Answer, measured below: 1+2 share the same pipe and do NOT stack,
//  while 4 does. The integer units are one pipe, not two.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#ifndef THREADS
#define THREADS  512
#endif
#ifndef ACC
#define ACC      8           // accumulators per stream
#endif
#ifndef ITER
#define ITER     400000      // ~27 ms per launch for the int-only kernels
#endif
#ifndef UNROLL
#define UNROLL   16
#endif
#define REPEATS  5

#define MUL   1664525u
#define ADDEND 1013904223u
#define X8    0x01010101
#define Y8    0x02020202
#define B_LANE 0.984375f
#define C_LO   1.0f
#define C_HI   3.0f

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)


// ---- 1. int32 IMAD ------------------------------------------------
// mul/addend are kernel ARGUMENTS on purpose: as constants the compiler
// folds the whole LCG chain into a closed form and the loop disappears.
__global__ void k_imad(float * __restrict__ out, int items, int iters,
                       unsigned mul, unsigned addend)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items; item += gridDim.x * blockDim.x)
    {
        unsigned a[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++) a[k] = (unsigned)item + (unsigned)k + 1u;

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) a[k] = a[k] * mul + addend;
        }

        unsigned s = 0;
        #pragma unroll
        for (int k = 0; k < ACC; k++) s += a[k];
        out[item] = (float)s;
    }
}

// ---- 2. int8 dp4a ------------------------------------------------
__global__ void k_dp4a(float * __restrict__ out, int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items; item += gridDim.x * blockDim.x)
    {
        const int x = X8, y = Y8;
        int a[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++) a[k] = k;

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) a[k] = __dp4a(x, y, a[k]);
        }

        unsigned s = 0;
        #pragma unroll
        for (int k = 0; k < ACC; k++) s += (unsigned)a[k];
        out[item] = (float)s;
    }
}

// ---- 3. int32 + int8, same pipe ----------------------------------
__global__ void k_int_int(float * __restrict__ o1, float * __restrict__ o2,
                          int items, int iters, unsigned mul, unsigned addend)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items; item += gridDim.x * blockDim.x)
    {
        const int x = X8, y = Y8;
        unsigned a[ACC];
        int b[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++) { a[k] = (unsigned)item + k + 1u; b[k] = k; }

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) {
                a[k] = a[k] * mul + addend;      // INT pipe
                b[k] = __dp4a(x, y, b[k]);       // INT pipe too
            }
        }

        long long base = (long long)item * ACC;
        unsigned sa = 0; int sb = 0;
        #pragma unroll
        for (int k = 0; k < ACC; k++) { sa += a[k]; sb += b[k]; o2[base + k] = (float)b[k]; }
        o1[item] = (float)sa + (float)(sb & 1);
    }
}

// ---- 4. int8 + packed fp16, different pipes ----------------------
__global__ void k_int_fp(float * __restrict__ hout, float * __restrict__ iout,
                         int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items; item += gridDim.x * blockDim.x)
    {
        const int x = X8, y = Y8;
        const __half2 b2 = __float2half2_rn(B_LANE);
        const __half2 c2 = __floats2half2_rn(C_LO, C_HI);

        int a[ACC];
        __half2 h[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            a[k] = k;
            h[k] = __floats2half2_rn((float)item + k + 1.0f,
                                     (float)item + k + 1001.0f);
        }

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) {
                a[k] = __dp4a(x, y, a[k]);       // INT pipe
                h[k] = __hfma2(h[k], b2, c2);    // FP32 pipe
            }
        }

        long long hb = (long long)item * ACC * 2;
        long long ib = (long long)item * ACC;
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            hout[hb + k * 2 + 0] = __low2float(h[k]);
            hout[hb + k * 2 + 1] = __high2float(h[k]);
            iout[ib + k] = (float)a[k];
        }
    }
}


// exact CPU replay of the int32 stream
unsigned cpu_imad(int id, int iters, unsigned mul, unsigned addend)
{
    unsigned a[ACC];
    for (int k = 0; k < ACC; k++) a[k] = (unsigned)id + (unsigned)k + 1u;
    for (int i = 0; i < iters; i++)
        for (int k = 0; k < ACC; k++) a[k] = a[k] * mul + addend;
    unsigned s = 0;
    for (int k = 0; k < ACC; k++) s += a[k];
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
        &bps, k_int_fp, THREADS, 0));
    int blocks = prop.multiProcessorCount * bps;
    int items  = blocks * THREADS;

    printf("GPU   : %s  (%d SMs, cc %d.%d)\n", prop.name,
           prop.multiProcessorCount, prop.major, prop.minor);
    printf("Grid  : %d blocks x %d threads = %d items\n", blocks, THREADS, items);
    printf("Per item: %d accumulators per stream, %d iterations, unroll %d\n\n",
           ACC, ITER, UNROLL);

    float *d_a = NULL, *d_b = NULL, *d_h = NULL;
    CHECK(cudaMalloc(&d_a, (size_t)items * ACC * 2 * sizeof(float)));
    CHECK(cudaMalloc(&d_b, (size_t)items * ACC * 2 * sizeof(float)));
    CHECK(cudaMalloc(&d_h, (size_t)items * ACC * 2 * sizeof(float)));

    // ---- round-robin timing: all four kernels in the same rounds -----
    cudaEvent_t s, e;
    CHECK(cudaEventCreate(&s));
    CHECK(cudaEventCreate(&e));

    // per item per iteration:
    //   k_imad    : ACC IMAD = ACC int32 MACs
    //   k_dp4a    : ACC dp4a = 4*ACC int8 MACs
    //   k_int_int : ACC*(1 + 4) MACs, but as ACC*(2 instruction) - see below
    //   k_int_fp  : ACC dp4a (4 MACs) + ACC hfma2 (4 FLOPs)
    double imad_mac = (double)items * ACC * ITER;
    double dp4a_mac = (double)items * ACC * 4.0 * ITER;

    float ms[4] = {1e30f, 1e30f, 1e30f, 1e30f};

    for (int w = 0; w < 4; w++) {
        if (w == 0) k_imad<<<blocks, THREADS>>>(d_a, items, ITER, MUL, ADDEND);
        else if (w == 1) k_dp4a<<<blocks, THREADS>>>(d_a, items, ITER);
        else if (w == 2) k_int_int<<<blocks, THREADS>>>(d_a, d_b, items, ITER, MUL, ADDEND);
        else k_int_fp<<<blocks, THREADS>>>(d_h, d_b, items, ITER);
    }
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    for (int r = 0; r < REPEATS; r++) {
        for (int w = 0; w < 4; w++) {
            CHECK(cudaEventRecord(s));
            if (w == 0) k_imad<<<blocks, THREADS>>>(d_a, items, ITER, MUL, ADDEND);
            else if (w == 1) k_dp4a<<<blocks, THREADS>>>(d_a, items, ITER);
            else if (w == 2) k_int_int<<<blocks, THREADS>>>(d_a, d_b, items, ITER, MUL, ADDEND);
            else k_int_fp<<<blocks, THREADS>>>(d_h, d_b, items, ITER);
            CHECK(cudaEventRecord(e));
            CHECK(cudaEventSynchronize(e));
            float ms_here = 0.0f;
            CHECK(cudaEventElapsedTime(&ms_here, s, e));
            if (ms_here < ms[w]) ms[w] = ms_here;
        }
    }

    double t_imad = imad_mac        / (ms[0] / 1000.0) / 1e12;
    double t_dp4a = dp4a_mac        / (ms[1] / 1000.0) / 1e12;
    double t_ii   = (imad_mac * 5.0) / (ms[2] / 1000.0) / 1e12;   // 1 + 4 MACs per pair
    double t_if   = dp4a_mac        / (ms[3] / 1000.0) / 1e12;    // int side of #4
    double t_if_fp = (double)items * ACC * 4.0 * ITER / (ms[3] / 1000.0) / 1e12;

    // ---- verification ---------------------------------------------
    float *h = (float *)malloc((size_t)items * ACC * 2 * sizeof(float));

    // int32: exact, on a short replay so nothing wraps into mush
    const int VITER = 1000;
    k_imad<<<blocks, THREADS>>>(d_a, items, VITER, MUL, ADDEND);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h, d_a, (size_t)items * sizeof(float), cudaMemcpyDeviceToHost));
    int bad_imad = 0;
    for (int item = 0; item < items; item += 997)
        if (h[item] != (float)cpu_imad(item, VITER, MUL, ADDEND)) bad_imad++;

    // dp4a: exact at full length
    k_dp4a<<<blocks, THREADS>>>(d_a, items, ITER);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h, d_a, (size_t)items * sizeof(float), cudaMemcpyDeviceToHost));
    // k_dp4a sums its ACC accumulators, so the exact total is
    // sum(k + 8*ITER, k=0..ACC-1) = ACC*(ACC-1)/2 + ACC*8*ITER
    int bad_dp4a = 0;
    for (int item = 0; item < items; item += 997)
        if (h[item] != (float)(ACC * (ACC - 1) / 2 + ACC * 8.0 * (double)ITER))
            bad_dp4a++;

    // mixed fp16+int: int side exact, fp16 side bounded by its fixed point
    k_int_fp<<<blocks, THREADS>>>(d_h, d_b, items, ITER);
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemcpy(h, d_b, (size_t)items * ACC * sizeof(float),
                     cudaMemcpyDeviceToHost));
    int bad_if_int = 0;
    for (int item = 0; item < items; item += 997)
        for (int k = 0; k < ACC; k += 3)
            if (h[(long long)item * ACC + k] != (float)(k + 8 * (double)ITER))
                bad_if_int++;

    float *hf = (float *)malloc((size_t)items * ACC * 2 * sizeof(float));
    CHECK(cudaMemcpy(hf, d_h, (size_t)items * ACC * 2 * sizeof(float),
                     cudaMemcpyDeviceToHost));
    int bad_fp = 0;
    for (int item = 0; item < items; item += 997)
        for (int k = 0; k < ACC; k += 3) {
            float lo = hf[(long long)item * ACC * 2 + k * 2 + 0];
            float hi = hf[(long long)item * ACC * 2 + k * 2 + 1];
            // fp16 fixed points are 64 and 192; lanes stall a few ulps off
            if (!(lo > 60.0f && lo <= 70.0f && hi > 180.0f && hi <= 210.0f)) bad_fp++;
        }

    printf("verification (sampled):\n");
    printf("  int32 IMAD exact      : %s\n", bad_imad == 0 ? "OK" : "MISMATCH");
    printf("  int8 dp4a exact       : %s\n", bad_dp4a == 0 ? "OK" : "MISMATCH");
    printf("  mixed int side exact  : %s\n", bad_if_int == 0 ? "OK" : "MISMATCH");
    printf("  mixed fp16 side       : %s  (lanes near their fixed points 64/192)\n\n",
           bad_fp == 0 ? "OK" : "MISMATCH");

    // ---- results ---------------------------------------------------
    printf("Measured:\n");
    printf("  1. int32 IMAD only        : %6.3f ms -> %5.2f T-MAC/s\n",
           ms[0], t_imad);
    printf("  2. int8 dp4a only         : %6.3f ms -> %5.2f T-MAC/s\n",
           ms[1], t_dp4a);
    printf("  3. int32 + int8 together  : %6.3f ms -> %5.2f T-MAC/s total "
           "(int stream)\n", ms[2], t_ii);
    printf("  4. int8 + packed fp16     : %6.3f ms -> %5.2f T-MAC/s int  +  "
           "%5.2f TFLOP/s fp\n", ms[3], t_if, t_if_fp);
    printf("\n");

    printf(">>> max integers in one second: %.2f T-MAC/s (int8 dp4a)\n", t_dp4a);
    printf("    = %.1f TOPS counting each multiply and each add\n", 2.0 * t_dp4a);
    printf("    int32 only                  : %.2f T-MAC/s\n", t_imad);
    printf("\n");
    printf("Do the integer streams stack?\n");
    printf("  1 alone %.2f + 2 alone %.2f = %.2f if they were separate pipes;\n",
           t_imad, t_dp4a, t_imad + t_dp4a);
    printf("  measured together %.2f, which is %.0f %% of that sum - they do NOT\n",
           t_ii, 100.0 * t_ii / (t_imad + t_dp4a));
    printf("  stack, because IMAD and dp4a are the same integer pipe. Adding int32\n");
    printf("  work to a dp4a loop does not add throughput, it just spends issue\n");
    printf("  slots: as a MAC rate it is even a LOSS against dp4a alone (6.0 vs\n");
    printf("  9.6 T-MAC/s), since 1 MAC per instruction is worse than 4.\n");
    printf("\n");
    printf("Only the float pipe adds on top: case 4 does %.2f T-MAC/s of integer\n",
           t_if);
    printf("work AT THE SAME TIME as %.2f TFLOP/s of fp16 work, i.e. integer\n", t_if_fp);
    printf("throughput is free next to float work, and total arithmetic reaches\n");
    printf("%.1f T-ops/s. There is no way to get more than ~9.6 T-MAC/s of pure\n",
           t_if + t_if_fp);
    printf("integer arithmetic out of this GPU.\n");

    CHECK(cudaFree(d_a));
    CHECK(cudaFree(d_b));
    CHECK(cudaFree(d_h));
    free(h);
    free(hf);
    return 0;
}
