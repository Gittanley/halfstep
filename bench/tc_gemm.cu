// ---------------------------------------------------------------
//  tc_gemm.cu  --  the T4's INT8 tensor cores, measured at our shapes
//
//  The 1650 SUPER (TU116) has no tensor cores, so nothing here can run
//  locally: sm_75 compiles and emits IMMA, and the run happens on a T4.
//  That is why this file is a self-checking probe. It verifies a small
//  GEMM against a host reference, then reports the rate at the shapes the
//  model actually uses, so a Kaggle session answers the only question that
//  matters: is mma.sync worth replacing dp4a for.
//
//  Build (local, compile only):  nvcc -O3 -std=c++17 -arch=sm_75 -o bench/tc_gemm.exe bench/tc_gemm.cu
//  SASS check:                   cuobjdump -sass bench/tc_gemm.exe | grep -c IMMA
// ---------------------------------------------------------------

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK(call)                                                     \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            printf("CUDA error %s at line %d\n",                        \
                   cudaGetErrorString(err), __LINE__);                  \
            exit(1);                                                    \
        }                                                               \
    } while (0)

#define BM 64
#define BN 64
#define BK 32
#define WARPS 16
#define THREADS (WARPS * 32)
#define REPEATS 5

// INT8 tensor-core GEMM, hand-written because CUDA 13's wmma API has no s8 fragment.
// Every warp owns one 16x16 output tile (2x2 m8n8k16 fragments); the block covers 64x64.
__device__ __forceinline__ unsigned pack4(const signed char *p)
{
    return (unsigned)(unsigned char)p[0] | ((unsigned)(unsigned char)p[1] << 8) |
           ((unsigned)(unsigned char)p[2] << 16) | ((unsigned)(unsigned char)p[3] << 24);
}

__device__ __forceinline__ void mma_m8n8k16(int &d0, int &d1, unsigned a, unsigned b, int c0, int c1)
{
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};"
                 : "=r"(d0), "=r"(d1)
                 : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

// A: M x K row-major int8. B: K x N row-major int8. C: M x N int32.
__global__ void tc_gemm_kernel(const signed char * __restrict__ A,
                               const signed char * __restrict__ B,
                               int * __restrict__ C,
                               int M, int N, int K)
{
#if __CUDA_ARCH__ >= 720
    __shared__ signed char As[BM][BK];   // [row][k]: 4 consecutive k are one .b32 fragment word
    __shared__ signed char Bs[BN][BK];   // [col][k]: same, staged transposed from B

    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;           // 0..7: output row of the fragment / output column for B
    const int tg = lane & 3;             // 0..3: which 4 consecutive k this thread holds
    const int warp = threadIdx.x >> 5;
    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 16;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;

    int acc[2][2][2] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int t = threadIdx.x; t < BM * BK; t += THREADS) {
            int r = t / BK, c = t % BK;
            As[r][c] = A[(long)(row0 + r) * K + k0 + c];
            Bs[r][c] = B[(long)(k0 + c) * N + col0 + r];
        }
        __syncthreads();

        for (int kk = 0; kk < BK; kk += 16) {
            unsigned a[2], b[2];
            for (int i = 0; i < 2; i++) a[i] = pack4(&As[wm + i * 8 + gid][kk + 4 * tg]);
            for (int j = 0; j < 2; j++) b[j] = pack4(&Bs[wn + j * 8 + gid][kk + 4 * tg]);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    mma_m8n8k16(acc[i][j][0], acc[i][j][1], a[i], b[j], acc[i][j][0], acc[i][j][1]);
        }
        __syncthreads();
    }

    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            int row = row0 + wm + i * 8 + gid;
            int col = col0 + wn + j * 8 + 2 * tg;
            C[(long)row * N + col] = acc[i][j][0];
            C[(long)row * N + col + 1] = acc[i][j][1];
        }
#endif
}

__global__ void fill_kernel(signed char *a, signed char *b, long n, long nb,
                            unsigned seed, unsigned mul, unsigned add)
{
    unsigned x = seed + blockIdx.x * blockDim.x + threadIdx.x;
    for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < n + nb; i += gridDim.x * blockDim.x) {
        x = x * mul + add;
        long j = i;
        signed char v = (signed char)((x >> 24) & 0x7f) - 63;
        if (j < n) a[j] = v; else b[j - n] = v;
    }
}

static void host_ref(const signed char *A, const signed char *B, int *C, int M, int N, int K)
{
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            int s = 0;
            for (int k = 0; k < K; k++) s += (int)A[(long)m * K + k] * (int)B[(long)k * N + n];
            C[(long)m * N + n] = s;
        }
}

static float median5(float *v)
{
    for (int i = 0; i < REPEATS; i++)
        for (int j = i + 1; j < REPEATS; j++)
            if (v[j] < v[i]) { float t = v[i]; v[i] = v[j]; v[j] = t; }
    return v[REPEATS / 2];
}

int main(void)
{
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    int clock_khz = 0;
    CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    printf("device %s  sm %d.%d  SMs %d  core clock %.0f MHz\n",
           p.name, p.major, p.minor, p.multiProcessorCount, clock_khz / 1000.0);
    if (p.major * 10 + p.minor < 72) {
        printf("no INT8 tensor cores on this device: nothing to measure\n");
        return 0;
    }

    // 1) correctness: one small GEMM against a host int32 reference
    const int m0 = 64, n0 = 64, k0 = 64;
    signed char *da, *db;
    int *dc;
    CHECK(cudaMalloc(&da, (long)m0 * k0));
    CHECK(cudaMalloc(&db, (long)k0 * n0));
    CHECK(cudaMalloc(&dc, (long)m0 * n0 * sizeof(int)));
    fill_kernel<<<8, 128>>>(da, db, (long)m0 * k0, (long)k0 * n0, 12345u, 1664525u, 1013904223u);
    tc_gemm_kernel<<<dim3(n0 / BN, m0 / BM), THREADS>>>(da, db, dc, m0, n0, k0);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    signed char *ha = (signed char *)malloc((long)m0 * k0);
    signed char *hb = (signed char *)malloc((long)k0 * n0);
    int *hc = (int *)malloc((long)m0 * n0 * sizeof(int));
    int *href = (int *)malloc((long)m0 * n0 * sizeof(int));
    CHECK(cudaMemcpy(ha, da, (long)m0 * k0, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hb, db, (long)k0 * n0, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(hc, dc, (long)m0 * n0 * sizeof(int), cudaMemcpyDeviceToHost));
    host_ref(ha, hb, href, m0, n0, k0);
    long bad = 0;
    for (long i = 0; i < (long)m0 * n0; i++) if (hc[i] != href[i]) bad++;
    printf("verify %dx%dx%d: %ld of %d elements differ -> %s\n",
           m0, n0, k0, bad, m0 * n0, bad == 0 ? "PASS" : "FAIL");
    if (bad) return 1;
    cudaFree(da); cudaFree(db); cudaFree(dc);

    // 2) rate at the model's shapes: every projection of one token batch
    struct { int M, N, K; const char *name; } shapes[] = {
        {16384, 1536,  512, "qkv"},
        {16384,  512,  512, "proj"},
        {16384, 2048,  512, "w1"},
        {16384,  512, 2048, "w2"},
    };
    const int ns = (int)(sizeof(shapes) / sizeof(shapes[0]));
    double tot_mac = 0.0, tot_ms = 0.0;
    for (int s = 0; s < ns; s++) {
        int M = shapes[s].M, N = shapes[s].N, K = shapes[s].K;
        signed char *A, *B;
        int *C;
        CHECK(cudaMalloc(&A, (long)M * K));
        CHECK(cudaMalloc(&B, (long)K * N));
        CHECK(cudaMalloc(&C, (long)M * N * sizeof(int)));
        fill_kernel<<<512, 256>>>(A, B, (long)M * K, (long)K * N, 7u * (s + 1), 1664525u, 1013904223u);
        dim3 grid(N / BN, M / BM);
        // warmup, then REPEATS timed launches
        tc_gemm_kernel<<<grid, THREADS>>>(A, B, C, M, N, K);
        CHECK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        float ms[REPEATS];
        for (int r = 0; r < REPEATS; r++) {
            cudaEventRecord(e0);
            tc_gemm_kernel<<<grid, THREADS>>>(A, B, C, M, N, K);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms[r], e0, e1);
        }
        float med = median5(ms);
        double mac = (double)M * N * K;
        tot_mac += mac;
        tot_ms += med;
        printf("%-5s %5dx%5dx%5d  %7.3f ms  %6.2f T-MAC/s\n",
               shapes[s].name, M, N, K, med, mac / (med * 1e-3) / 1e12);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(A); cudaFree(B); cudaFree(C);
    }
    // 130 TOPS int8 on one T4 = 65 T-MAC/s
    double peak = 65.0;
    printf("total %7.3f ms  %6.2f T-MAC/s  = %.1f%% of the 65 T-MAC/s T4 int8 peak\n",
           tot_ms, tot_mac / (tot_ms * 1e-3) / 1e12, tot_mac / (tot_ms * 1e-3) / 1e12 / peak * 100.0);
    free(ha); free(hb); free(hc); free(href);
    return 0;
}
