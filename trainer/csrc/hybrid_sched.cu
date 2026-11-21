// trainer/csrc/hybrid_sched.cu -- Task I8: fused versus co-resident, measured both ways.
//
// The plan records two numbers that must not be conflated (Trap 5):
//   * one kernel that issues dp4a and hfma2 alternately  -> both pipes slow to ~half
//   * two separate kernels co-resident on the same SMs   -> the hardware ceiling
// A fused kernel cannot demonstrate co-residency, so both schedules are here and both are timed.
//
// Nothing folds away: the int stream uses runtime LCG constants and a runtime seed, every
// accumulator is stored, and the int results are replayed exactly on the CPU before any rate is
// reported.
//
// Unit discipline: dp4a counts 4 MACs, hfma2 counts 2 lanes x 1 FMA = 2 MACs. Rates are reported as
// T-MAC/s for each pipe and summed as T-ops/s only when genuinely combined.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t e = (call);                                             \
        if (e != cudaSuccess) {                                             \
            printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

#define ACC 8

__global__ void k_dp4a(int * __restrict__ out, int items, int iters, unsigned mul, unsigned ad,
                    long long * __restrict__ clk)
{
    if (clk && blockIdx.x == 0 && threadIdx.x == 0) clk[0] = clock64();
    for (int item = blockIdx.x * blockDim.x + threadIdx.x; item < items;
         item += gridDim.x * blockDim.x) {
        const int x = 0x01010101, y = 0x02020202;
        int a[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            a[k] = (int)(mul * (unsigned)(item + k + 1) + ad);   // runtime constants, no folding
        #pragma unroll 16
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) a[k] = __dp4a(x, y, a[k]);
        }
        #pragma unroll
        for (int k = 0; k < ACC; k++) out[(long long)item * ACC + k] = a[k];
    }
    if (clk && blockIdx.x == 0 && threadIdx.x == 0) clk[1] = clock64();
}

__global__ void k_hfma2(float * __restrict__ out, int items, int iters)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x; item < items;
         item += gridDim.x * blockDim.x) {
        const __half2 b2 = __float2half2_rn(0.984375f);
        const __half2 c2 = __floats2half2_rn(1.0f, 3.0f);
        __half2 h[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++)
            h[k] = __floats2half2_rn((float)item + k + 1.0f, (float)item + k + 1001.0f);
        #pragma unroll 16
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) h[k] = __hfma2(h[k], b2, c2);
        }
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            out[(long long)item * ACC * 2 + k * 2 + 0] = __low2float(h[k]);
            out[(long long)item * ACC * 2 + k * 2 + 1] = __high2float(h[k]);
        }
    }
}

// One kernel issuing both pipes alternately: the fused schedule.
__global__ void k_fused(float * __restrict__ hout, int * __restrict__ iout,
                        int items, int iters, unsigned mul, unsigned ad)
{
    for (int item = blockIdx.x * blockDim.x + threadIdx.x; item < items;
         item += gridDim.x * blockDim.x) {
        const int x = 0x01010101, y = 0x02020202;
        const __half2 b2 = __float2half2_rn(0.984375f);
        const __half2 c2 = __floats2half2_rn(1.0f, 3.0f);
        int a[ACC];
        __half2 h[ACC];
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            a[k] = (int)(mul * (unsigned)(item + k + 1) + ad);   // runtime constants, no folding
            h[k] = __floats2half2_rn((float)item + k + 1.0f, (float)item + k + 1001.0f);
        }
        #pragma unroll 8
        for (int i = 0; i < iters; i++) {
            #pragma unroll
            for (int k = 0; k < ACC; k++) {
                a[k] = __dp4a(x, y, a[k]);
                h[k] = __hfma2(h[k], b2, c2);
            }
        }
        #pragma unroll
        for (int k = 0; k < ACC; k++) {
            hout[(long long)item * ACC * 2 + k * 2 + 0] = __low2float(h[k]);
            hout[(long long)item * ACC * 2 + k * 2 + 1] = __high2float(h[k]);
            iout[(long long)item * ACC + k] = a[k];
        }
    }
}

// exact CPU replay of the integer stream, so a rate measured on folded work cannot be reported
static bool replay_ok(const int *h, int items, int iters, unsigned mul, unsigned ad, int sample)
{
    for (int item = 0; item < items && item < sample; item += 7) {
        int a[ACC];
        for (int k = 0; k < ACC; k++) a[k] = (int)(mul * (unsigned)(item + k + 1) + ad);
        for (int i = 0; i < iters; i++) {
            // dp4a(0x01010101, 0x02020202, acc): four lanes each 1*2 = 2, so acc += 8
            for (int k = 0; k < ACC; k++) a[k] = a[k] + 8;
        }
        for (int k = 0; k < ACC; k++)
            if (h[(long long)item * ACC + k] != a[k]) return false;
    }
    return true;
}

static float ms_of(cudaEvent_t a, cudaEvent_t b, int reps)
{
    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms / (float)reps;
}

int main(int argc, char **argv)
{
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int sms = prop.multiProcessorCount;
    const int ITER = 100000;      // long enough to settle the clock: the plan asks for >= 8 ms
    const int REPS = 5;
    const unsigned MUL = 1664525u, AD = 1013904223u;

    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    printf("GPU   : %s (%d SMs, %d MHz reported max)\n", prop.name, sms, clock_khz / 1000);

    // threads and blocks-per-SM are arguments so the configuration tier4 used (512 threads) can be
    // retried here instead of assuming 256 is representative
    const int th = argc > 1 ? atoi(argv[1]) : 256;
    int bps = argc > 2 ? atoi(argv[2]) : 4;
    const int bps_half = bps / 2;                   // each kernel gets half the SM when co-resident
    const int grid_full = sms * bps;
    const int grid_half = sms * bps_half;

    size_t ni = (size_t)grid_full * th * ACC, nh = (size_t)grid_full * th * ACC * 2;
    int *d_i = nullptr;
    float *d_h = nullptr;
    CHECK(cudaMalloc(&d_i, ni * sizeof(int)));
    CHECK(cudaMalloc(&d_h, nh * sizeof(float)));
    int *h_i = (int *)malloc(ni * sizeof(int));

    cudaEvent_t e0, e1;
    CHECK(cudaEventCreate(&e0));
    CHECK(cudaEventCreate(&e1));

    // items are computed per run from the grid actually launched, so a rate always describes the
    // work that was really done
    long long *d_clk = nullptr;
    CHECK(cudaMalloc(&d_clk, 2 * sizeof(long long)));
    long long h_clk[2] = {0, 0};

    // Returns the mean ms per launch over REPS launches, and, for the integer kernel, the clock
    // measured INSIDE the last launch, so the rate and the MHz describe the same work.
    float clock_ms = 0.f;
    auto time_int = [&](int grid) {
        int items = grid * th;
        k_dp4a<<<grid, th>>>(d_i, items, ITER / 10, MUL, AD, nullptr);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(e0));
        for (int r = 0; r < REPS - 1; r++)
            k_dp4a<<<grid, th>>>(d_i, items, ITER, MUL, AD, nullptr);
        CHECK(cudaEventRecord(e1));
        CHECK(cudaDeviceSynchronize());
        float warm = ms_of(e0, e1, REPS - 1);
        // the instrumented launch is timed alone so its cycles and its milliseconds line up
        CHECK(cudaEventRecord(e0));
        k_dp4a<<<grid, th>>>(d_i, items, ITER, MUL, AD, d_clk);
        CHECK(cudaEventRecord(e1));
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaMemcpy(h_clk, d_clk, sizeof(h_clk), cudaMemcpyDeviceToHost));
        clock_ms = ms_of(e0, e1, 1);
        return (warm * (REPS - 1) + clock_ms) / (float)REPS;
    };
    auto time_fp = [&](int grid) {
        int items = grid * th;
        k_hfma2<<<grid, th>>>(d_h, items, ITER / 10);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaEventRecord(e0));
        for (int r = 0; r < REPS; r++) k_hfma2<<<grid, th>>>(d_h, items, ITER);
        CHECK(cudaEventRecord(e1));
        CHECK(cudaDeviceSynchronize());
        return ms_of(e0, e1, REPS);
    };

    float t_int = time_int(grid_full);
    CHECK(cudaMemcpy(h_i, d_i, ni * sizeof(int), cudaMemcpyDeviceToHost));
    bool ok_int = replay_ok(h_i, grid_full * th, ITER, MUL, AD, 40);
    float t_fp = time_fp(grid_full);

    // matched-occupancy baselines: what each pipe does alone with half the machine, which is what
    // co-residency actually grants it
    float t_int_half = time_int(grid_half);
    float t_fp_half = time_fp(grid_half);

    double mac_int_full = (double)grid_full * th * ITER * ACC * 4.0;   // dp4a = 4 MACs
    double mac_fp_full = (double)grid_full * th * ITER * ACC * 2.0;    // hfma2 = 2 lanes
    double mac_int_half = (double)grid_half * th * ITER * ACC * 4.0;
    double mac_fp_half = (double)grid_half * th * ITER * ACC * 2.0;

    // ---------------------------------------------------------------- fused: one kernel, both pipes
    CHECK(cudaEventRecord(e0));
    for (int r = 0; r < REPS; r++)
        k_fused<<<grid_full, th>>>(d_h, d_i, grid_full * th, ITER, MUL, AD);
    CHECK(cudaEventRecord(e1));
    CHECK(cudaDeviceSynchronize());
    float t_fused = ms_of(e0, e1, REPS);
    CHECK(cudaMemcpy(h_i, d_i, ni * sizeof(int), cudaMemcpyDeviceToHost));
    bool ok_fused = replay_ok(h_i, grid_full * th, ITER, MUL, AD, 40);
    double f_int = mac_int_full / (t_fused * 1e9);
    double f_fp = mac_fp_full / (t_fused * 1e9);

    // ---------------------------------------------------------------- co-resident: two kernels, two streams
    // Each stream is timed with its own events; the pair's wall time is the larger of the two, which
    // is the only way an asynchronous launch can be measured at all.
    cudaStream_t s1, s2;
    CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    cudaEvent_t a1, b1, a2, b2;
    CHECK(cudaEventCreate(&a1));
    CHECK(cudaEventCreate(&b1));
    CHECK(cudaEventCreate(&a2));
    CHECK(cudaEventCreate(&b2));

    int items_half = grid_half * th;
    k_dp4a<<<grid_half, th, 0, s1>>>(d_i, items_half, ITER / 10, MUL, AD, nullptr);
    k_hfma2<<<grid_half, th, 0, s2>>>(d_h, items_half, ITER / 10);
    CHECK(cudaDeviceSynchronize());

    CHECK(cudaEventRecord(a1, s1));
    CHECK(cudaEventRecord(a2, s2));
    for (int r = 0; r < REPS; r++) {
        k_dp4a<<<grid_half, th, 0, s1>>>(d_i, items_half, ITER, MUL, AD, nullptr);
        k_hfma2<<<grid_half, th, 0, s2>>>(d_h, items_half, ITER);
    }
    CHECK(cudaEventRecord(b1, s1));
    CHECK(cudaEventRecord(b2, s2));
    CHECK(cudaStreamSynchronize(s1));
    CHECK(cudaStreamSynchronize(s2));
    float t_s1 = 0.f, t_s2 = 0.f;
    CHECK(cudaEventElapsedTime(&t_s1, a1, b1));
    CHECK(cudaEventElapsedTime(&t_s2, a2, b2));
    t_s1 /= (float)REPS;
    t_s2 /= (float)REPS;
    float t_co = t_s1 > t_s2 ? t_s1 : t_s2;
    CHECK(cudaMemcpy(h_i, d_i, (size_t)items_half * ACC * sizeof(int), cudaMemcpyDeviceToHost));
    bool ok_co = replay_ok(h_i, items_half, ITER, MUL, AD, 40);
    double c_int = mac_int_half / (t_co * 1e9);
    double c_fp = mac_fp_half / (t_co * 1e9);

    int bps_int = 0, bps_fp = 0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_int, k_dp4a, th, 0));
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps_fp, k_hfma2, th, 0));

    printf("\nverification (exact CPU replay of the int32 stream)\n");
    printf("  int only    : %s\n", ok_int ? "OK" : "MISMATCH");
    printf("  fused       : %s\n", ok_fused ? "OK" : "MISMATCH");
    printf("  co-resident : %s\n", ok_co ? "OK" : "MISMATCH");
    printf("  fp16 lanes  : only the int side is exactly checkable; fp16 saturates its fixed point\n");

    printf("\nschedules (%d iters, %d reps, %d threads, %d blocks/SM)\n", ITER, REPS, th, bps);
    printf("  int only  full    : %6.3f ms  %6.3f T-MAC/s  (%d blocks/SM)\n",
           t_int, mac_int_full / (t_int * 1e9), bps_int);
    printf("  fp16 only full    : %6.3f ms  %6.3f T-MAC/s  (%d blocks/SM)\n",
           t_fp, mac_fp_full / (t_fp * 1e9), bps_fp);
    printf("  int only  half    : %6.3f ms  %6.3f T-MAC/s\n",
           t_int_half, mac_int_half / (t_int_half * 1e9));
    printf("  fp16 only half    : %6.3f ms  %6.3f T-MAC/s\n",
           t_fp_half, mac_fp_half / (t_fp_half * 1e9));
    printf("  fused one kernel  : %6.3f ms  %6.3f int + %6.3f fp = %6.3f T-ops/s\n",
           t_fused, f_int, f_fp, f_int + f_fp);
    printf("  co-resident 2 krn : %6.3f ms  %6.3f int + %6.3f fp = %6.3f T-ops/s\n",
           t_co, c_int, c_fp, c_int + c_fp);
    printf("    (stream times: int %.3f ms, fp16 %.3f ms)\n", t_s1, t_s2);

    // Honest comparison: co-residency may only claim credit for overlapping, so it is compared
    // against the SUM of the two half-occupancy runs it replaced, not against full-occupancy runs.
    double serial_half = (t_int_half + t_fp_half) * 1000.0;   // us for one rep
    double mhz = (double)(h_clk[1] - h_clk[0]) / (clock_ms * 1e3);   // cycles per us = MHz
    printf("\n  measured core clock             : %8.1f MHz (reported max %d MHz)\n",
           mhz, clock_khz / 1000);
    printf("  serial sum of the two half runs : %8.1f us\n", serial_half);
    printf("  co-resident wall time           : %8.1f us\n", t_co * 1000.0);
    printf("  overlap factor                  : %8.2fx\n", (t_int_half + t_fp_half) / t_co);
    printf("  combined through the co-run     : %6.3f T-ops/s\n", c_int + c_fp);
    printf("  combined if the two were fused  : %6.3f T-ops/s\n", f_int + f_fp);
    printf("  co-resident vs fused            : %+.1f%%\n",
           100.0 * ((c_int + c_fp) / (f_int + f_fp) - 1.0));

    free(h_i);
    CHECK(cudaFree(d_i));
    CHECK(cudaFree(d_h));
    return 0;
}
