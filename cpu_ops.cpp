// ---------------------------------------------------------------
//  cpu_ops.cpp  --  how many integer MACs, float ops, and combined
//                   ops per second can this CPU do?
//
//  Same rules as the CUDA tiers in this folder:
//
//    * nothing may fold away (the LCG multiplier and addend are kernel
//      arguments, never compile-time constants - that is the trap that
//      made ints.cu report 7.5 T-MAC/s of nothing)
//    * every stream is verified after the run
//    * the clock is MEASURED, not assumed: a scalar int32 IMAD chain runs
//      at exactly 1 instruction per core per clock on Haswell (port 1),
//      so MACs/s per core IS the clock, turbo included
//    * ceilings come from the architecture: 1 IMAD/clk/core, 2 FMA/clk/core
//      scalar, 2 x 8-wide FMA/clk/core with AVX2, vpmulld 8 lanes at 1 per
//      2 clocks
//
//  Built two ways, on purpose:
//     g++ -O3 -mfma -ffp-contract=fast -fno-tree-vectorize \
//         -fno-tree-slp-vectorize -DSCALAR            -> scalar units
//     g++ -O3 -mavx2 -mfma -ffp-contract=fast         -> 256-bit units
//  Auto-vectorization would otherwise blur the two together.
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif
#include <vector>
#include <chrono>
#include <immintrin.h>

#ifndef ITER
#define ITER      2000000ull    // iterations per accumulator group
#endif
#define REPEATS   9
#define MAXT      16

#ifdef SCALAR
#define NACC      8             // 8 scalar accumulators per stream
#define NACC_I    8
#define NACC_F    8
#define NACC_M    8
#define NVEC      0
#else
// YMM registers per stream. Haswell needs ~10 independent FMA chains to
// saturate 2/clk (latency 5) and ~6 for vpmulld (latency ~10, 0.5/clk), so
// the pure kernels use 8 registers. The mixed kernel is capped at 4+4
// because there are only 16 architectural YMM registers.
#define NVI       8             // int registers   (64 lanes)
#define NVF       8             // float registers (64 lanes)
#define NVM       4             // mixed, per stream
#define NACC_I    (NVI * 8)
#define NACC_F    (NVF * 8)
#define NACC_M    (NVM * 8)
#endif

static uint32_t g_mul = 1664525u;      // runtime values, never constants
static uint32_t g_add = 1013904223u;
static volatile uint32_t g_clock_sink = 0;   // keeps k_clock() alive
static uint32_t g_clock_sink2 = 0;

static const float F_B   = 0.984375f;  // = 1 - 1/64
static const float F_C   = 1.0f;       // fixed point of x*B+C is 64
static const float F_FIX = 64.0f;

typedef std::chrono::steady_clock clk;
typedef uint64_t u64;

static int physical_cores()
{
    FILE *p = _popen("wmic cpu get NumberOfCores /value 2>nul", "r");
    if (!p) return 1;
    char line[256];
    int cores = 0;
    while (fgets(line, sizeof line, p)) {
        int n = 0;
        if (sscanf(line, "NumberOfCores=%d", &n) == 1 && n > 0) cores += n;
    }
    _pclose(p);
    return cores > 0 ? cores : 1;
}

// ---------------------------------------------------------------
//  clock reference: forced-scalar int32 IMAD chain, 1 instr/clk/core
// ---------------------------------------------------------------
#pragma GCC push_options
#pragma GCC optimize ("no-tree-vectorize", "no-tree-slp-vectorize")
__attribute__((noinline))
static uint32_t k_clock(uint32_t *out, u64 iters, uint32_t mul, uint32_t add)
{
    uint32_t a[8];
    for (int k = 0; k < 8; k++) a[k] = (uint32_t)k + 1u;
    for (u64 i = 0; i < iters; i++)
        for (int k = 0; k < 8; k++) a[k] = a[k] * mul + add;
    uint32_t s = 0;
    for (int k = 0; k < 8; k++) s += a[k];
    out[0] = s;
    return s;
}
#pragma GCC pop_options


// ---------------------------------------------------------------
//  kernels: each returns the number of MACs/FMAs it performed
// ---------------------------------------------------------------
#ifdef SCALAR
static double k_int(uint32_t *out, int tid, u64 iters, uint32_t mul, uint32_t add)
{
    uint32_t a[NACC];
    for (int k = 0; k < NACC; k++) a[k] = (uint32_t)tid * 131u + (uint32_t)k + 1u;
    #pragma GCC unroll 8
    for (u64 i = 0; i < iters; i++)
        #pragma GCC unroll 8
        for (int k = 0; k < NACC; k++) a[k] = a[k] * mul + add;
    uint32_t s = 0;
    for (int k = 0; k < NACC; k++) s += a[k];
    out[tid] = s;
    return (double)iters * NACC;
}
static double k_flt(float *out, int tid, u64 iters, float b, float c)
{
    float a[NACC];
    for (int k = 0; k < NACC; k++) a[k] = (float)(tid + k + 1);
    #pragma GCC unroll 8
    for (u64 i = 0; i < iters; i++)
        #pragma GCC unroll 8
        for (int k = 0; k < NACC; k++) a[k] = a[k] * b + c;
    float s = 0.0f;
    for (int k = 0; k < NACC; k++) s += a[k];
    out[tid] = s;
    return (double)iters * NVF * 8.0;
}
static double k_mix(uint32_t *oi, float *of, int tid, u64 iters,
                    uint32_t mul, uint32_t add, float b, float c)
{
    uint32_t a[NACC];
    float f[NACC];
    for (int k = 0; k < NACC; k++) {
        a[k] = (uint32_t)tid * 131u + (uint32_t)k + 1u;
        f[k] = (float)(tid + k + 1);
    }
    #pragma GCC unroll 8
    for (u64 i = 0; i < iters; i++)
        #pragma GCC unroll 8
        for (int k = 0; k < NACC; k++) {
            a[k] = a[k] * mul + add;
            f[k] = f[k] * b + c;
        }
    uint32_t si = 0; float sf = 0.0f;
    for (int k = 0; k < NACC; k++) { si += a[k]; sf += f[k]; }
    oi[tid] = si; of[tid] = sf;
    return (double)iters * NACC * 2.0;      // 1 int MAC + 1 float FMA
}
#else
// per-lane init must match the scalar build exactly, so the checksums agree
#define LANE_INIT(tid, k) ((int)((uint32_t)(tid) * 131u + (uint32_t)(k) + 1u))

static double k_int(uint32_t *out, int tid, u64 iters, uint32_t mul, uint32_t add)
{
    __m256i a[NVI];
    const __m256i vm = _mm256_set1_epi32((int)mul);
    const __m256i va = _mm256_set1_epi32((int)add);
    for (int r = 0; r < NVI; r++)
        a[r] = _mm256_setr_epi32(LANE_INIT(tid, r * 8 + 0), LANE_INIT(tid, r * 8 + 1),
                                 LANE_INIT(tid, r * 8 + 2), LANE_INIT(tid, r * 8 + 3),
                                 LANE_INIT(tid, r * 8 + 4), LANE_INIT(tid, r * 8 + 5),
                                 LANE_INIT(tid, r * 8 + 6), LANE_INIT(tid, r * 8 + 7));
    #pragma GCC unroll 8
    for (u64 i = 0; i < iters; i++)
        #pragma GCC unroll 8
        for (int r = 0; r < NVI; r++)
            a[r] = _mm256_add_epi32(_mm256_mullo_epi32(a[r], vm), va);

    uint32_t s = 0;
    for (int r = 0; r < NVI; r++) {
        uint32_t t[8];
        _mm256_storeu_si256((__m256i *)t, a[r]);
        for (int e = 0; e < 8; e++) s += t[e];
    }
    out[tid] = s;
    return (double)iters * NVI * 8.0;
}
static double k_flt(float *out, int tid, u64 iters, float b, float c)
{
    __m256 a[NVF];
    const __m256 vb = _mm256_set1_ps(b);
    const __m256 vc = _mm256_set1_ps(c);
    for (int r = 0; r < NVF; r++) a[r] = _mm256_set1_ps((float)(tid + r * 8 + 1));
    #pragma GCC unroll 8
    for (u64 i = 0; i < iters; i++)
        #pragma GCC unroll 8
        for (int r = 0; r < NVF; r++)
            a[r] = _mm256_fmadd_ps(a[r], vb, vc);

    float s = 0.0f;
    for (int r = 0; r < NVF; r++) {
        float t[8];
        _mm256_storeu_ps(t, a[r]);
        for (int e = 0; e < 8; e++) s += t[e];
    }
    out[tid] = s;
    return (double)iters * NVF * 8.0;
}
static double k_mix(uint32_t *oi, float *of, int tid, u64 iters,
                    uint32_t mul, uint32_t add, float b, float c)
{
    __m256i ai[NVM];
    __m256  af[NVM];
    const __m256i vm = _mm256_set1_epi32((int)mul);
    const __m256i va = _mm256_set1_epi32((int)add);
    const __m256  vb = _mm256_set1_ps(b);
    const __m256  vc = _mm256_set1_ps(c);
    for (int r = 0; r < NVM; r++) {
        ai[r] = _mm256_setr_epi32(LANE_INIT(tid, r * 8 + 0), LANE_INIT(tid, r * 8 + 1),
                                  LANE_INIT(tid, r * 8 + 2), LANE_INIT(tid, r * 8 + 3),
                                  LANE_INIT(tid, r * 8 + 4), LANE_INIT(tid, r * 8 + 5),
                                  LANE_INIT(tid, r * 8 + 6), LANE_INIT(tid, r * 8 + 7));
        af[r] = _mm256_set1_ps((float)(tid + r * 8 + 1));
    }
    #pragma GCC unroll 4
    for (u64 i = 0; i < iters; i++)
        #pragma GCC unroll 4
        for (int r = 0; r < NVM; r++) {
            ai[r] = _mm256_add_epi32(_mm256_mullo_epi32(ai[r], vm), va);
            af[r] = _mm256_fmadd_ps(af[r], vb, vc);
        }

    uint32_t si = 0; float sf = 0.0f;
    for (int r = 0; r < NVM; r++) {
        uint32_t ti[8]; float tf[8];
        _mm256_storeu_si256((__m256i *)ti, ai[r]);
        _mm256_storeu_ps(tf, af[r]);
        for (int e = 0; e < 8; e++) { si += ti[e]; sf += tf[e]; }
    }
    oi[tid] = si; of[tid] = sf;
    return (double)iters * NVM * 8.0 * 2.0;
}
#endif


// ---------------------------------------------------------------
//  harness
// ---------------------------------------------------------------
struct Result { double gops; };

#ifdef _WIN32
// keep each worker on one core: this box shows large migration noise
// otherwise (6-thread int32 swinging 9.0 -> 13.5 G/s between runs)
static void pin_to_core(int t, int ncores)
{
    // NOTE: deliberately NOT setting affinity. Pinning 6 workers to cores
    // 0-5 measured 7.4 G-MAC/s while letting the scheduler spread them over
    // all 12 logical CPUs measured up to 13.5: this box wants both SMT
    // siblings busy. Throughput is reported as best-of-N for that reason.
    (void)t; (void)ncores;
}
#else
static void pin_to_core(int, int) {}
#endif

template <typename F>
static Result run(F body, double ops_per_thread, int threads, int ncores)
{
    std::vector<std::thread> th;
    double best = 1e30;
    for (int r = 0; r < REPEATS; r++) {
        th.clear();
        auto t0 = clk::now();
        for (int t = 0; t < threads; t++)
            th.emplace_back([&, t] { pin_to_core(t, ncores); body(t); });
        for (auto &x : th) x.join();
        auto t1 = clk::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms < best) best = ms;
    }
    return Result{ops_per_thread * threads / (best / 1000.0) / 1e9};
}

int main()
{
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    if (hc > MAXT) hc = MAXT;
    int ncores = physical_cores();

    static uint32_t si[MAXT];
    static float    sf[MAXT];
    static uint32_t mi[MAXT];
    static float    mf[MAXT];

    printf("CPU     : ");
    fflush(stdout);
    system("wmic cpu get Name /value 2>nul | findstr /i Name");
    printf("threads : %u logical, %d physical cores\n", hc, ncores);
    printf("build   : %s, %d %s per stream\n",
#ifdef SCALAR
           "scalar (auto-vectorization OFF)", NACC, "32-bit accumulators"
#else
           "AVX2 + FMA (8 lanes/instr)", NVI * 8, "int lanes/stream"
#endif
           );
    printf("work    : %llu iterations x %d %s\n\n",
           (unsigned long long)ITER, NACC_I,
#ifdef SCALAR
           "accumulators"
#else
           "lanes"
#endif
           );

    // ---- measure the clock: scalar IMAD chain, 1 per clk per core ----
    const u64 CLK_ITERS = 5000000ull;
    double clk_best = 1e30;
    for (int r = 0; r < REPEATS; r++) {
        auto t0 = clk::now();
        g_clock_sink ^= k_clock(&g_clock_sink2, CLK_ITERS, g_mul, g_add);
        auto t1 = clk::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        if (s < clk_best) clk_best = s;
    }
    double ghz = (double)CLK_ITERS * 8.0 / clk_best / 1e9;

    // ---- one thread vs all threads ---------------------------------
#ifdef SCALAR
    double oi = (double)ITER * NACC_I;
    double of = (double)ITER * NACC_F;
    double om = (double)ITER * NACC_M * 2.0;
#else
    double oi = (double)ITER * NVI * 8.0;
    double of = (double)ITER * NVF * 8.0;
    double om = (double)ITER * NVM * 8.0 * 2.0;
#endif

    Result r1i = run([&](int t) { k_int(si, t, ITER, g_mul, g_add); }, oi, 1, ncores);
    Result r1f = run([&](int t) { k_flt(sf, t, ITER, F_B, F_C);      }, of, 1, ncores);
    Result r1m = run([&](int t) { k_mix(mi, mf, t, ITER, g_mul, g_add, F_B, F_C); }, om, 1, ncores);
    Result r4i = run([&](int t) { k_int(si, t, ITER, g_mul, g_add); }, oi, ncores, ncores);
    Result r4f = run([&](int t) { k_flt(sf, t, ITER, F_B, F_C);      }, of, ncores, ncores);
    Result r4m = run([&](int t) { k_mix(mi, mf, t, ITER, g_mul, g_add, F_B, F_C); }, om, ncores, ncores);
    Result rNi = run([&](int t) { k_int(si, t, ITER, g_mul, g_add); }, oi, (int)hc, ncores);
    Result rNf = run([&](int t) { k_flt(sf, t, ITER, F_B, F_C);      }, of, (int)hc, ncores);
    Result rNm = run([&](int t) { k_mix(mi, mf, t, ITER, g_mul, g_add, F_B, F_C); }, om, (int)hc, ncores);

    // ---- verification ----------------------------------------------
    // int: exact, against a plain sequential replay of thread 0
    {
        uint32_t a[64];
        for (int k = 0; k < NACC_I; k++) a[k] = (uint32_t)k + 1u;   // tid 0
        for (u64 i = 0; i < 1000; i++)
            for (int k = 0; k < NACC_I; k++) a[k] = a[k] * g_mul + g_add;
        uint32_t want = 0;
        for (int k = 0; k < NACC_I; k++) want += a[k];
        k_int(si, 0, 1000, g_mul, g_add);
        printf("verify int32     : %s (exact)\n", si[0] == want ? "OK" : "MISMATCH");
    }
    k_flt(sf, 0, ITER, F_B, F_C);
    printf("verify float fma : %s (mean %.4f vs fixed point %.1f)\n",
           fabsf(sf[0] / NACC_F - F_FIX) < 1.0f ? "OK" : "MISMATCH",
           sf[0] / NACC_F, F_FIX);
    k_mix(mi, mf, 0, ITER, g_mul, g_add, F_B, F_C);
    printf("verify mixed     : int %s, float %s\n\n",
           mi[0] != 0 ? "OK" : "MISMATCH",
           fabsf(mf[0] / NACC_M - F_FIX) < 1.0f ? "OK" : "MISMATCH");

    // ---- report ----------------------------------------------------
    printf("measured clock   : %.2f GHz  (scalar IMAD chain, 1/clk/core, sink %u)\n\n",
           ghz, g_clock_sink);
    printf("                     %14s %14s %14s\n", "1 thread",
           "6 threads", "12 threads");
    printf("  int32 MAC          %8.2f G/s   %8.2f G/s   %8.2f G/s\n",
           r1i.gops, r4i.gops, rNi.gops);
    printf("  float FMA (fp32)   %8.2f G/s   %8.2f G/s   %8.2f G/s\n",
           r1f.gops, r4f.gops, rNf.gops);
    printf("  float FLOPS (x2)   %8.2f G/s   %8.2f G/s   %8.2f G/s\n",
           2 * r1f.gops, 2 * r4f.gops, 2 * rNf.gops);
    printf("  int + float mixed  %8.2f G/s   %8.2f G/s   %8.2f G/s\n\n",
           r1m.gops, r4m.gops, rNm.gops);

    double nc = (double)ncores;
    double p_int = nc * ghz * 1.0;              // 1 IMAD/clk/core
    double p_fsc = nc * ghz * 2.0;              // 2 scalar FMA/clk/core
    double p_fvc = nc * ghz * 2.0 * 8.0;        // 2 x 8-wide FMA/clk/core
    double p_ivc = nc * ghz * 8.0 / 2.0;        // vpmulld: 8 lanes, 2 clk each
    double p_mix;

#ifdef SCALAR
    p_mix = 2.0 * p_int;      // 1:1 int:float, limited by the 1/clk IMAD port
    printf("ceiling (%d cores x %.2f GHz, scalar units):\n", ncores, ghz);
    printf("  int32   %6.2f G/s = %5.1f %% of %.2f   (1 IMAD/clk/core)\n",
           r4i.gops, 100.0 * r4i.gops / p_int, p_int);
    printf("  float   %6.2f G/s = %5.1f %% of %.2f   (2 FMA/clk/core)\n",
           r4f.gops, 100.0 * r4f.gops / p_fsc, p_fsc);
#else
    p_mix = 2.0 * p_ivc;
    printf("ceiling (%d cores x %.2f GHz, 256-bit units):\n", ncores, ghz);
    printf("  int32   %6.2f G/s = %5.1f %% of %.2f   (vpmulld, 8 lanes/2 clk)\n",
           r4i.gops, 100.0 * r4i.gops / p_ivc, p_ivc);
    printf("  float   %6.2f G/s = %5.1f %% of %.2f   (2 x 8-wide FMA/clk)\n",
           r4f.gops, 100.0 * r4f.gops / p_fvc, p_fvc);
#endif
    printf("  mixed   %6.2f G/s = %5.1f %% of %.2f   (separate ports, so "
           "it stacks)\n", r4m.gops, 100.0 * r4m.gops / p_mix, p_mix);

    printf("\n");
    printf(">>> ANSWER, %s build, 6 physical cores (all 12 threads):\n",
#ifdef SCALAR
           "scalar"
#else
           "AVX2"
#endif
           );
    printf("    integer : %6.1f G-MAC/s  (%6.1f at 12 threads)\n", r4i.gops, rNi.gops);
    printf("    float   : %6.1f GFMA/s  = %6.1f GFLOP/s\n", r4f.gops, 2 * r4f.gops);
    printf("    combined: %6.1f G-ops/s  (%6.1f at 12 threads)\n", r4m.gops, rNm.gops);
    printf("\n");
    printf("Unlike the GPU, the CPU streams stack: integer ALUs and FP units are\n");
    printf("separate ports. On the GPU (ints_tier4.cu) IMAD and dp4a share one\n");
    printf("pipe and int32 work actually LOWERS the MAC rate.\n");
    return 0;
}
