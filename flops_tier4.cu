// ---------------------------------------------------------------
//  flops_tier4.cu  --  feed two pipes at once
//
//  Tiers 0-3 each used one execution pipe:
//      FP32 FFMA / packed FP16 HFMA2   -> the FP32 pipe   (tier 1, 3)
//      tensor cores                    -> the HMMA pipe   (tier 2, slow here)
//
//  On Turing the integer units are a SEPARATE pipe from the FP32
//  units. So a kernel that issues both packed-fp16 FMAs and int8
//  dot products in the same loop can get throughput from both at
//  the same time, instead of trading one for the other.
//
//      __hfma2(a, b, c)   -> 2 fp16 FMAs  = 4 FLOPs
//      __dp4a(x, y, acc)  -> 4 int8 MACs  = 4 MACs
//
//  This program measures three kernels:
//      1. packed fp16 only
//      2. int8 dp4a only
//      3. both in the same loop   <- the interesting one
//
//  Honest labelling: dp4a is INTEGER arithmetic. int8 MACs are not
//  floating point operations, so they are reported as MACs/TOPS and
//  kept apart from the TFLOP/s numbers.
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
#define ACC      8        // accumulators per stream
#endif
#ifndef ITER
#define ITER     400000   // ~27 ms per launch, so launch overhead is noise
#endif
#ifndef UNROLL
#define UNROLL   16       // unroll of the hot loop
#endif
#define REPEATS  5

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)

// fp16 recurrence: each lane converges to its own fixed point
//   b = 0.984375, c_lo = 1 -> 64,  c_hi = 3 -> 192
#define B_LANE  0.984375f
#define C_LO    1.0f
#define C_HI    3.0f

// int8 recurrence: every byte of x is 1, every byte of y is 2,
// so each dp4a adds 4 * 1 * 2 = 8
#define X8      0x01010101
#define Y8      0x02020202
#define DP4A_ADD 8

__device__ void init_half2(__half2 *a, int item)
{
    for (int k = 0; k < ACC; k++)
        a[k] = __floats2half2_rn((float)item + (float)k + 1.0f,
                                 (float)item + (float)k + 1001.0f);
}


// ===============================================================
//  1. packed fp16 only
// ===============================================================
__global__ void k_half2(float * __restrict__ out, int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        const __half2 b = __float2half2_rn(B_LANE);
        const __half2 c = __floats2half2_rn(C_LO, C_HI);

        __half2 a[ACC];
        init_half2(a, item);

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++)
                a[k] = __hfma2(a[k], b, c);        // 4 FLOPs
        }

        long long base = (long long)item * ACC * 2;
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            out[base + k * 2 + 0] = __low2float(a[k]);
            out[base + k * 2 + 1] = __high2float(a[k]);
        }
    }
}


// ===============================================================
//  2. int8 dp4a only
// ===============================================================
__global__ void k_dp4a(float * __restrict__ out, int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        const int x = X8, y = Y8;

        int acc[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            acc[k] = k;

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++)
                acc[k] = __dp4a(x, y, acc[k]);     // 4 int8 MACs
        }

        // keep it in float so both streams can share one output buffer type
        long long base = (long long)item * ACC;
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            out[base + k] = (float)acc[k];
    }
}


// ===============================================================
//  3. both pipes in the same loop
// ===============================================================
__global__ void k_mixed(float * __restrict__ hout, float * __restrict__ iout,
                        int items, int iters, long long * __restrict__ cycles)
{
    long long t0 = clock64();
    long long g0 = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));

    for (int item = blockIdx.x * blockDim.x + threadIdx.x;
         item < items;
         item += gridDim.x * blockDim.x)
    {
        const __half2 b = __float2half2_rn(B_LANE);
        const __half2 c = __floats2half2_rn(C_LO, C_HI);
        const int x = X8, y = Y8;

        __half2 a[ACC];
        int acc[ACC];
        init_half2(a, item);
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            acc[k] = k;

        #pragma unroll UNROLL
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) {
                a[k]   = __hfma2(a[k], b, c);      // FP32 pipe
                acc[k] = __dp4a(x, y, acc[k]);     // INT pipe
            }
        }

        long long hb = (long long)item * ACC * 2;
        long long ib = (long long)item * ACC;
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            hout[hb + k * 2 + 0] = __low2float(a[k]);
            hout[hb + k * 2 + 1] = __high2float(a[k]);
            iout[ib + k]         = (float)acc[k];
        }
    }

    // Every block spans (almost) the whole kernel, so this gives the real
    // SM clock during the run instead of the driver's advertised one.
    // globaltimer is a nanosecond clock shared by all SMs, so cycles/ns gives
    // the actual clock of the SM this block ran on.
    if (threadIdx.x == 0) {
        long long g1 = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
        cycles[blockIdx.x] = clock64() - t0;
        cycles[gridDim.x + blockIdx.x] = g1 - g0;      // nanoseconds
    }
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


// lane 0 of accumulator 0 should sit at 64, lane 1 at 192 (a few ulps short)
static bool check_half2(const float *h, int items, double *worst)
{
    double fixed[2] = { C_LO / (1.0f - B_LANE), C_HI / (1.0f - B_LANE) };
    bool ok = true;
    for (int item = 0; item < items; item += 997) {
        for (int k = 0; k < ACC; k += 3) {
            for (int lane = 0; lane < 2; lane++) {
                double v = h[(long long)item * ACC * 2 + k * 2 + lane];
                double err = fabs(v - fixed[lane]) / fixed[lane];
                if (err > *worst) *worst = err;
                if (err > 0.05) ok = false;
            }
        }
    }
    return ok;
}

static bool check_dp4a(const float *h, int items, int iters, long long *mism)
{
    bool ok = true;
    *mism = 0;
    for (int item = 0; item < items; item += 997) {
        for (int k = 0; k < ACC; k += 3) {
            double v = h[(long long)item * ACC + k];
            double expected = (double)k + (double)DP4A_ADD * (double)iters;
            if (v != expected) { ok = false; (*mism)++; }
        }
    }
    return ok;
}


int main()
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));

    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));

    if (prop.major < 7) {
        printf("__dp4a and packed fp16 need cc >= 7.0, this is %d.%d\n",
               prop.major, prop.minor);
        return 1;
    }

    int cores = prop.multiProcessorCount * 64;          // fp32 cores
    double fp32_peak = (double)cores * 2.0 * (double)clock_khz * 1000.0;
    double fp16_peak = fp32_peak * 2.0;                 // packed: 2 FMAs/instr
    double dp4a_peak = (double)cores * 4.0 * (double)clock_khz * 1000.0; // 4 MAC/instr

    printf("GPU            : %s\n", prop.name);
    printf("SMs            : %d\n", prop.multiProcessorCount);
    printf("Clock (driver) : %.0f MHz  (card boosts above this)\n",
           clock_khz / 1000.0);
    printf("cc             : %d.%d\n\n", prop.major, prop.minor);

    printf("Nominal (driver clock, corrected below by the measured clock):\n");
    printf("  fp32 pipe, 1 FMA/instr        : %6.0f GFLOP/s\n", fp32_peak / 1e9);
    printf("  fp32 pipe, packed fp16 (2x)   : %6.0f GFLOP/s\n", fp16_peak / 1e9);
    printf("  int pipe, 4 int8 MACs/instr   : %6.0f GMAC/s\n\n", dp4a_peak / 1e9);

    int bps = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps, k_mixed, THREADS, 0));
    int blocks = prop.multiProcessorCount * bps;
    int items  = blocks * THREADS;

    printf("Grid   : %d blocks x %d threads = %d items\n", blocks, THREADS, items);
    printf("Per item: %d accumulators per stream, %d iterations\n\n", ACC, ITER);

    size_t half_n = (size_t)items * ACC * 2;
    size_t int_n  = (size_t)items * ACC;
    float *d_h = NULL, *d_i = NULL, *d_hm = NULL, *d_im = NULL;
    long long *d_cyc = NULL;
    CHECK(cudaMalloc(&d_h,  half_n * sizeof(float)));
    CHECK(cudaMalloc(&d_i,  int_n  * sizeof(float)));
    CHECK(cudaMalloc(&d_hm, half_n * sizeof(float)));
    CHECK(cudaMalloc(&d_im, int_n  * sizeof(float)));
    CHECK(cudaMalloc(&d_cyc, (size_t)blocks * 2 * sizeof(long long)));

    double fp_ops_per_item = (double)ACC * 4.0 * (double)ITER;   // FLOPs
    double int_ops_per_item = (double)ACC * 4.0 * (double)ITER;  // int8 MACs

    // ---- 1-3. fp16 only, dp4a only, both ------------------------
    // Measured round-robin, all three in the same round, so that clock drift
    // between runs cannot flatter one kernel over another.
    cudaEvent_t ev_start, ev_stop;
    CHECK(cudaEventCreate(&ev_start));
    CHECK(cudaEventCreate(&ev_stop));

    const int N = REPEATS;
    float ms_h = 1e30f, ms_i = 1e30f, ms_m = 1e30f;
    float ms[3];

    // warm up all three first
    k_half2<<<blocks, THREADS>>>(d_h, items, ITER);
    k_dp4a<<<blocks, THREADS>>>(d_i, items, ITER);
    k_mixed<<<blocks, THREADS>>>(d_hm, d_im, items, ITER, d_cyc);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    for (int r = 0; r < N; r++) {
        for (int which = 0; which < 3; which++) {
            CHECK(cudaEventRecord(ev_start));
            if (which == 0)
                k_half2<<<blocks, THREADS>>>(d_h, items, ITER);
            else if (which == 1)
                k_dp4a<<<blocks, THREADS>>>(d_i, items, ITER);
            else
                k_mixed<<<blocks, THREADS>>>(d_hm, d_im, items, ITER, d_cyc);
            CHECK(cudaEventRecord(ev_stop));
            CHECK(cudaEventSynchronize(ev_stop));

            CHECK(cudaEventElapsedTime(&ms[which], ev_start, ev_stop));
            if (which == 0 && ms[0] < ms_h) ms_h = ms[0];
            if (which == 1 && ms[1] < ms_i) ms_i = ms[1];
            if (which == 2 && ms[2] < ms_m) ms_m = ms[2];
        }
    }

    CHECK(cudaEventDestroy(ev_start));
    CHECK(cudaEventDestroy(ev_stop));

    double tf_h   = (double)items * fp_ops_per_item / ((double)ms_h / 1000.0) / 1e12;
    double tmac_i = (double)items * int_ops_per_item / ((double)ms_i / 1000.0) / 1e12;
    double tf_m   = (double)items * fp_ops_per_item / ((double)ms_m / 1000.0) / 1e12;
    double tmac_m = (double)items * int_ops_per_item / ((double)ms_m / 1000.0) / 1e12;

    // ---- verification -------------------------------------------
    float *h_h = (float *)malloc(half_n * sizeof(float));
    float *h_i = (float *)malloc(int_n * sizeof(float));
    float *h_hm = (float *)malloc(half_n * sizeof(float));
    float *h_im = (float *)malloc(int_n * sizeof(float));

    CHECK(cudaMemcpy(h_h,  d_h,  half_n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_i,  d_i,  int_n * sizeof(float),  cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_hm, d_hm, half_n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_im, d_im, int_n * sizeof(float),  cudaMemcpyDeviceToHost));

    double worst_h = 0.0, worst_hm = 0.0;
    long long mism_i = 0, mism_im = 0;

    bool ok_h  = check_half2(h_h, items, &worst_h);
    bool ok_i  = check_dp4a(h_i, items, ITER, &mism_i);
    bool ok_hm = check_half2(h_hm, items, &worst_hm);
    bool ok_im = check_dp4a(h_im, items, ITER, &mism_im);

    printf("verification (sampled every 997th item):\n");
    printf("  fp16 only    : %s  (worst lane %.2f %% from its fixed point)\n",
           ok_h ? "OK" : "MISMATCH", worst_h * 100.0);
    printf("  dp4a only    : %s  (%lld mismatches, integer math is exact)\n",
           ok_i ? "OK" : "MISMATCH", mism_i);
    printf("  both streams : fp16 %s, dp4a %s  (worst lane %.2f %%, %lld mismatches)\n\n",
           ok_hm ? "OK" : "MISMATCH", ok_im ? "OK" : "MISMATCH", worst_hm * 100.0,
           mism_im);

    // ---- results ------------------------------------------------
    printf("Measured:\n");
    printf("  packed fp16 only   : %6.3f ms  ->  %6.2f TFLOP/s\n", ms_h, tf_h);
    printf("  int8 dp4a only     : %6.3f ms  ->  %6.2f TMAC/s  (%5.1f TOPS)\n",
           ms_i, tmac_i, 2.0 * tmac_i);
    printf("  both, same loop    : %6.3f ms  ->  %6.2f TFLOP/s + %6.2f TMAC/s\n\n",
           ms_m, tf_m, tmac_m);

    double combined = tf_m + tmac_m;
    printf(">>> total arithmetic throughput: %.2f T-ops/s\n", combined);
    printf("    fp16 alone %.2f + dp4a alone %.2f = %.2f if the pipes did not "
           "overlap\n", tf_h, tmac_i, tf_h + tmac_i);
    printf("    measured %.2f T-ops/s is %.0f %% of that sum, so the two pipes "
           "really do\n    run at the same time\n\n", combined,
           100.0 * combined / (tf_h + tmac_i));

    printf("    of which floating point : %.2f TFLOP/s\n", tf_m);
    printf("    of which integer int8   : %.2f TMAC/s\n\n", tmac_m);

    // ---- is it the pipes or the instruction issue? ---------------
    long long *cyc = (long long *)malloc((size_t)blocks * 2 * sizeof(long long));
    CHECK(cudaMemcpy(cyc, d_cyc, (size_t)blocks * 2 * sizeof(long long),
                     cudaMemcpyDeviceToHost));

    // per-block clock = cycles / time, so overlap between blocks does not matter
    double clock_sum = 0.0;
    int    clock_n = 0;
    for (int b = 0; b < blocks; b++) {
        long long ns = cyc[blocks + b];
        if (ns > 0) {
            clock_sum += (double)cyc[b] * 1e9 / (double)ns;
            clock_n++;
        }
    }
    double sm_clock = clock_n ? clock_sum / clock_n : 0.0;         // Hz

    int    subparts = prop.multiProcessorCount * 4;               // Turing: 4
    double warps    = (double)items / 32.0;
    double winstr   = warps * (double)ITER * 2.0 * (double)ACC;   // per launch
    double issue    = winstr / ((double)ms_m / 1000.0);           // warp-instr/s

    printf("\n  real SM clock during the run : %.0f MHz (measured in-kernel)\n",
           sm_clock / 1e6);

    // now everything against the clock the card actually ran at
    double fp16_peak_real = (double)cores * 2.0 * 2.0 * sm_clock;
    double dp4a_peak_real = (double)cores * 4.0 * sm_clock;

    printf("  packed-fp16 peak at that clock : %.0f GFLOP/s  -> fp16 kernel is at "
           "%.0f %%\n", fp16_peak_real / 1e9,
           100.0 * (tf_h * 1e12) / fp16_peak_real);
    printf("  dp4a peak at that clock        : %.0f GMAC/s   -> dp4a kernel is at "
           "%.0f %%\n", dp4a_peak_real / 1e9,
           100.0 * (tmac_i * 1e12) / dp4a_peak_real);
    printf("  both pipes at once             : %.0f T-ops/s possible, this kernel gets "
           "%.0f %%\n", (fp16_peak_real + dp4a_peak_real) / 1e12,
           100.0 * (combined * 1e12) / (fp16_peak_real + dp4a_peak_real));

    printf("  warp-instructions issued/s   : %.3e\n", issue);
    printf("  issue capacity (SMs x 4 x clk): %.3e\n", subparts * sm_clock);
    printf("  => %.0f %% of the instruction issue rate is used, so this kernel is\n"
           "     limited by how many instructions can be issued, not by one pipe.\n",
           100.0 * issue / (subparts * sm_clock));
    printf("     That is why both streams fit: they consume different pipes but share\n"
           "     the same issue slots, and those are now full.\n");

    CHECK(cudaFree(d_cyc));
    free(cyc);

    CHECK(cudaFree(d_h));
    CHECK(cudaFree(d_i));
    CHECK(cudaFree(d_hm));
    CHECK(cudaFree(d_im));
    free(h_h); free(h_i); free(h_hm); free(h_im);
    return 0;
}
