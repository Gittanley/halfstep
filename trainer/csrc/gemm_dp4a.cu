// trainer/csrc/gemm_dp4a.cu -- TIER: ternary weights x int8 activations, __dp4a.
//
//   C[m,n] = sum_k x_q[m,k] * w_q[k,n]
//   x_q : (M, K)    int8, per-token scale  s_x[m]
//   w_q : (N, K/4)  uint8 ternary codes (4 values per byte), per-channel scale gamma[n]
//   C   : (M, N)    float32 = acc_int32 * s_x[m] * gamma[n]
//
// The kernel also writes the raw int32 accumulators so they can be compared
// bit-exactly against a CPU integer reference. Scaled output is compared
// separately. Both are deterministic: nothing here depends on wall clock.
//
// Layout note: 4 consecutive k values of an x row occupy one aligned uint32,
// and the matching 4 ternary values of column n occupy one code byte, so a
// single dp4a consumes exactly one uint32 from each side. The ternary decode
// is a byte -> 4-lane lookup (Q158_LUT), which issues on the shared-memory
// port and therefore does not compete with the INT pipe.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include "q1_58.cuh"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error %s at line %d\n", cudaGetErrorString(e), __LINE__); exit(1);} } while (0)

#ifndef BM
#define BM 64
#endif
#ifndef BN
#define BN 128
#endif
#ifndef BK
#define BK 128        // 32 words/row staged: a warp then reads 128 contiguous bytes
#endif
#define KW (BK / 4)
#ifndef TM
#define TM 4
#endif
#ifndef TN
#define TN 8                // 4x8 tile: 1.5 bytes of shared per 4 MACs, ~84 live registers
#endif
#define THREADS 256

// code -> weight value, independent of the generated LUT (reference path)
static inline int decode_code(int c) { return c == 0 ? -1 : (c == 2 ? 1 : 0); }

__global__ __launch_bounds__(THREADS, 2)
void dp4a_gemm_kernel(const signed char * __restrict__ x,
                      const unsigned char * __restrict__ codes,
                      const float * __restrict__ s_x,
                      const float * __restrict__ gamma,
                      int M, int N, int K,
                      int * __restrict__ acc_out,
                      float * __restrict__ out)
{
    __shared__ unsigned lut[256];
    __shared__ unsigned s_xw[BM][KW + 4];   // +4 pad: 16-byte-aligned rows (uint4 loads)
    __shared__ unsigned s_ww[BN][KW + 4];   // and a stride of 36 words breaks bank aliasing

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 256) lut[tid] = Q158_LUT[tid];   // all 256 entries, not just threadIdx.x < 16
    const int tx = threadIdx.x;             // 0..15 -> columns
    const int ty = threadIdx.y;             // 0..15 -> rows
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int KW_total = K / 4;

    // acc must be int: __dp4a(int,int,int) is dp4a.s32.s32, which reads the four lanes
    // as SIGNED chars. The unsigned overload is dp4a.u32.u32 and would turn every
    // -1 activation into 255 -- same instruction, different lane interpretation.
    int acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0;

    __syncthreads();                        // lut ready

    for (int kk0 = 0; kk0 < KW_total; kk0 += KW) {
        // stage activations: BM rows x KW words
        #pragma unroll
        for (int t = 0; t < (BM * KW) / THREADS; t++) {
            int idx = tid + t * THREADS;
            int r = idx / KW, c = idx % KW;
            int m = m0 + r;
            s_xw[r][c] = (m < M && kk0 + c < KW_total) ? reinterpret_cast<const unsigned *>(x)[(long)m * KW_total + kk0 + c] : 0u;
        }
        // decode ternary codes to int8 lanes ONCE per staged element (BN*KW lookups),
        // not once per dp4a (BN*KW*threads lookups)
        #pragma unroll
        for (int t = 0; t < (BN * KW) / THREADS; t++) {
            int idx = tid + t * THREADS;
            int r = idx / KW, c = idx % KW;
            int n = n0 + r;
            unsigned char b = (n < N && kk0 + c < KW_total) ? codes[(long)n * KW_total + kk0 + c] : (unsigned char)1;  // code 1 == value 0
            s_ww[r][c] = lut[b];
        }
        __syncthreads();

#ifndef NO_COMPUTE   // -DNO_COMPUTE measures the staging+epilogue floor alone
        // 128-bit shared loads: one LDS.128 feeds 4 consecutive kk, so 8 loads
        // cover 64 dp4a instead of 48 scalar loads.
        #pragma unroll
        for (int kq = 0; kq < KW / 4; kq++) {
            unsigned ax[TM][4];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&s_xw[ty + i * 16][kq * 4]);
                ax[i][0] = v.x; ax[i][1] = v.y; ax[i][2] = v.z; ax[i][3] = v.w;
            }
            unsigned bw[TN][4];
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&s_ww[tx + j * 16][kq * 4]);
                bw[j][0] = v.x; bw[j][1] = v.y; bw[j][2] = v.z; bw[j][3] = v.w;
            }
            #pragma unroll
            for (int q = 0; q < 4; q++)
                #pragma unroll
                for (int i = 0; i < TM; i++)
                    #pragma unroll
                    for (int j = 0; j < TN; j++)
                        acc[i][j] = __dp4a((int)ax[i][q], (int)bw[j][q], acc[i][j]);   // 4 MACs
        }
#endif
        __syncthreads();
    }

    // epilogue
    const int KW_out = N;
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int m = m0 + ty + i * 16;   // interleaved: consecutive threads -> consecutive rows
        if (m >= M) continue;
        float sx = s_x[m];
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int n = n0 + tx + j * 16;   // and consecutive columns: coalesced stores
            if (n >= N) continue;
            long idx = (long)m * KW_out + n;
            if (acc_out) acc_out[idx] = acc[i][j];
            if (out) out[idx] = (float)acc[i][j] * sx * gamma[n];
        }
    }
}

// int8 weights (the head/embedding codebook) reuse the same kernel body; only the code load
// differs from the ternary path above.
__global__ __launch_bounds__(THREADS, 2)
void dp4a_gemm8_kernel(const signed char * __restrict__ x,
                       const signed char * __restrict__ w8,
                      const float * __restrict__ s_x,
                      const float * __restrict__ gamma,
                      int M, int N, int K,
                      int * __restrict__ acc_out,
                      float * __restrict__ out)
{
    __shared__ unsigned s_xw[BM][KW + 4];   // +4 pad: 16-byte-aligned rows (uint4 loads)
    __shared__ unsigned s_ww[BN][KW + 4];   // and a stride of 36 words breaks bank aliasing

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int tx = threadIdx.x;             // 0..15 -> columns
    const int ty = threadIdx.y;             // 0..15 -> rows
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int KW_total = K / 4;

    // acc must be int: __dp4a(int,int,int) is dp4a.s32.s32, which reads the four lanes
    // as SIGNED chars. The unsigned overload is dp4a.u32.u32 and would turn every
    // -1 activation into 255 -- same instruction, different lane interpretation.
    int acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0;

    __syncthreads();                        // lut ready

    for (int kk0 = 0; kk0 < KW_total; kk0 += KW) {
        // stage activations: BM rows x KW words
        #pragma unroll
        for (int t = 0; t < (BM * KW) / THREADS; t++) {
            int idx = tid + t * THREADS;
            int r = idx / KW, c = idx % KW;
            int m = m0 + r;
            s_xw[r][c] = (m < M && kk0 + c < KW_total) ? reinterpret_cast<const unsigned *>(x)[(long)m * KW_total + kk0 + c] : 0u;
        }
        // int8 weights are already int8 lanes: same staging, no LUT
        #pragma unroll
        for (int t = 0; t < (BN * KW) / THREADS; t++) {
            int idx = tid + t * THREADS;
            int r = idx / KW, c = idx % KW;
            int n = n0 + r;
            s_ww[r][c] = (n < N && kk0 + c < KW_total)
                ? reinterpret_cast<const unsigned *>(w8)[(long)n * KW_total + kk0 + c] : 0u;
        }
        __syncthreads();

#ifndef NO_COMPUTE   // -DNO_COMPUTE measures the staging+epilogue floor alone
        // 128-bit shared loads: one LDS.128 feeds 4 consecutive kk, so 8 loads
        // cover 64 dp4a instead of 48 scalar loads.
        #pragma unroll
        for (int kq = 0; kq < KW / 4; kq++) {
            unsigned ax[TM][4];
            #pragma unroll
            for (int i = 0; i < TM; i++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&s_xw[ty + i * 16][kq * 4]);
                ax[i][0] = v.x; ax[i][1] = v.y; ax[i][2] = v.z; ax[i][3] = v.w;
            }
            unsigned bw[TN][4];
            #pragma unroll
            for (int j = 0; j < TN; j++) {
                uint4 v = *reinterpret_cast<const uint4 *>(&s_ww[tx + j * 16][kq * 4]);
                bw[j][0] = v.x; bw[j][1] = v.y; bw[j][2] = v.z; bw[j][3] = v.w;
            }
            #pragma unroll
            for (int q = 0; q < 4; q++)
                #pragma unroll
                for (int i = 0; i < TM; i++)
                    #pragma unroll
                    for (int j = 0; j < TN; j++)
                        acc[i][j] = __dp4a((int)ax[i][q], (int)bw[j][q], acc[i][j]);   // 4 MACs
        }
#endif
        __syncthreads();
    }

    // epilogue
    const int KW_out = N;
    #pragma unroll
    for (int i = 0; i < TM; i++) {
        int m = m0 + ty + i * 16;   // interleaved: consecutive threads -> consecutive rows
        if (m >= M) continue;
        float sx = s_x[m];
        #pragma unroll
        for (int j = 0; j < TN; j++) {
            int n = n0 + tx + j * 16;   // and consecutive columns: coalesced stores
            if (n >= N) continue;
            long idx = (long)m * KW_out + n;
            if (acc_out) acc_out[idx] = acc[i][j];
            if (out) out[idx] = (float)acc[i][j] * sx * gamma[n];
        }
    }
}


void launch_fwd8(const signed char *d_x, const signed char *d_w8,
                 const float *d_sx, const float *d_gamma,
                 int M, int N, int K, int *d_acc, float *d_out)
{
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_gemm8_kernel<<<grid, block>>>(d_x, d_w8, d_sx, d_gamma, M, N, K, d_acc, d_out);
}

// ---------------------------------------------------------------- host driver
void launch_fwd(const signed char *d_x, const unsigned char *d_codes,
                   const float *d_sx, const float *d_gamma,
                   int M, int N, int K, int *d_acc, float *d_out, cudaStream_t s = 0)
{
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    dp4a_gemm_kernel<<<grid, block, 0, s>>>(d_x, d_codes, d_sx, d_gamma, M, N, K, d_acc, d_out);
}

#ifndef INTGEMM_NO_MAIN
int main(int argc, char **argv)
{
    cudaDeviceProp prop; CHECK(cudaGetDeviceProperties(&prop, 0));

    // Shapes: the FFN expansion of the reference 29M model, plus one small odd shape.
    struct Shape { int M, N, K; const char *name; };
    Shape shapes[] = {
        {4096, 1536, 384, "FFN up   (4096x1536x384)"},
        {4096,  384, 1536, "FFN down (4096x384x1536)"},
        { 517,  386,  400, "odd/boundary (517x386x400)"},
    };
    const bool timing_shape_only = (argc > 1 && strcmp(argv[1], "--verify-only") == 0);

    int rc = 0;
    for (int si = 0; si < 3; si++) {
        int M = shapes[si].M, N = shapes[si].N, K = shapes[si].K;
        if (K % 4) { printf("K must be a multiple of 4\n"); return 1; }
        size_t nx = (size_t)M * K, nw = (size_t)N * (K / 4), no = (size_t)M * N;

        std::vector<signed char> hx(nx);
        std::vector<unsigned char> hc(nw);
        std::vector<float> hsx(M), hgam(N);
        srand(12345 + si);
        for (auto &v : hx) v = (signed char)((rand() % 255) - 127);
        for (auto &v : hc) v = (unsigned char)(rand() % 256);   // exercises code 3 too
        for (auto &v : hsx) v = 0.001f + 0.0005f * (rand() % 100) / 100.0f;
        for (auto &v : hgam) v = 0.01f + 0.001f * (rand() % 100) / 100.0f;

        signed char *d_x; unsigned char *d_c; float *d_sx, *d_g; int *d_acc; float *d_out;
        CHECK(cudaMalloc(&d_x, nx)); CHECK(cudaMalloc(&d_c, nw));
        CHECK(cudaMalloc(&d_sx, M * sizeof(float))); CHECK(cudaMalloc(&d_g, N * sizeof(float)));
        CHECK(cudaMalloc(&d_acc, no * sizeof(int))); CHECK(cudaMalloc(&d_out, no * sizeof(float)));
        CHECK(cudaMemcpy(d_x, hx.data(), nx, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_c, hc.data(), nw, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_sx, hsx.data(), M * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_g, hgam.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemset(d_acc, 0, no * sizeof(int)));

        launch_fwd(d_x, d_c, d_sx, d_g, M, N, K, d_acc, d_out);
        CHECK(cudaDeviceSynchronize());

        std::vector<int> hacc(no); std::vector<float> hout(no);
        CHECK(cudaMemcpy(hacc.data(), d_acc, no * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hout.data(), d_out, no * sizeof(float), cudaMemcpyDeviceToHost));

        // ---- reference: exact integer replay on the CPU, independent decode
        std::vector<signed char> wq((size_t)K * N);
        for (int n = 0; n < N; n++)
            for (int k = 0; k < K; k++) {
                unsigned char b = hc[(size_t)n * (K / 4) + k / 4];
                int code = (b >> (2 * (k % 4))) & 3;
                wq[(size_t)k * N + n] = (signed char)decode_code(code);
            }
        long bad_int = 0, bad_fp = 0;
        double max_rel = 0.0;
        for (int m = 0; m < M; m++)
            for (int n = 0; n < N; n++) {
                int ref = 0;
                for (int k = 0; k < K; k++) ref += (int)hx[(size_t)m * K + k] * (int)wq[(size_t)k * N + n];
                if (hacc[(size_t)m * N + n] != ref) bad_int++;
                double want = (double)ref * hsx[m] * hgam[n];
                double got = hout[(size_t)m * N + n];
                double rel = fabs(want - got) / std::max(1e-30, fabs(want));
                if (rel > 1e-6) { bad_fp++; max_rel = std::max(max_rel, rel); }
            }
        if (si == 0) {
            int r0 = 0, r1 = 0;
            for (int k = 0; k < K; k++) {
                r0 += (int)hx[k] * (int)wq[(size_t)k * N + 0];
                r1 += (int)hx[k] * (int)wq[(size_t)k * N + 1];
            }
            printf("  debug kernel hacc[0..3]: %d %d %d %d\n", hacc[0], hacc[1], hacc[2], hacc[3]);
            printf("  debug cpu    ref [0..1]: %d %d\n", r0, r1);
        }
        printf("%-28s int32 exact: %s (%ld/%zu mismatched) | scaled: %s (max rel %.2e)\n",
               shapes[si].name, bad_int ? "FAIL" : "OK", bad_int, no,
               bad_fp ? "FAIL" : "OK", max_rel);
        if (bad_int || bad_fp) rc = 1;

        // ---- throughput: median of 5, >= 8 ms of work per measurement
        if (si == 0 && !timing_shape_only) {
            double macs = (double)M * N * K;
            int reps = (int)std::max(8.0, ceil(8e-3 * 9.66e12 / macs));
            std::vector<float> samples;
            for (int run = 0; run < 5; run++) {
                cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
                cudaEventRecord(e0);
                for (int r = 0; r < reps; r++)
                    launch_fwd(d_x, d_c, d_sx, d_g, M, N, K, nullptr, d_out);  // production path
                cudaEventRecord(e1); CHECK(cudaEventSynchronize(e1));
                float ms; cudaEventElapsedTime(&ms, e0, e1);
                samples.push_back(ms);
                cudaEventDestroy(e0); cudaEventDestroy(e1);
            }
            std::sort(samples.begin(), samples.end());
            float med = samples[2];
            double tmac = macs * reps / (med * 1e-3) / 1e12;
            printf("throughput (median of 5): %.2f T-MAC/s = %.1f%% of the 9.66 dp4a ceiling "
                   "[min %.2f max %.2f ms, %d reps]\n",
                   tmac, 100.0 * tmac / 9.66, samples[0], samples[4], reps);
        }

        cudaFree(d_x); cudaFree(d_c); cudaFree(d_sx); cudaFree(d_g); cudaFree(d_acc); cudaFree(d_out);
    }

    printf("%s\n", rc ? "RESULT: FAIL" : "VERIFY OK");
    return rc;
}
#endif  // INTGEMM_NO_MAIN
